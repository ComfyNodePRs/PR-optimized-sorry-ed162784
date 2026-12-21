"""Anima's attention on the sm_120 FlashAttention build's fp16-input path, as anima_lora's
``networks/attention_dispatch.py`` runs it: every DiT attention call with head dim 128 and no
mask goes to ``flash_attn_f16in_func``, cross-attention included. ComfyUI's own flash path calls
``flash_attn_func``, whose fp16 forward skips calls under 1024 keys (Anima's 512-key
cross-attention) and takes QKᵀ's accumulation from ``FLASH_ATTN_FP16ACC_FWD`` for every call.

``s_acc`` per call follows ``S_ACC_FP32_SELF_BLOCKS`` in anima_lora: QKᵀ in two fp16
accumulators on every call of the 28-block base but block 25's self-attention, whose raw logits
reach 2,400. A depth outside the table, a wheel without ``s_acc`` or ``FLASH_ATTN_FP16ACC_FWD``
set leave the wheel's default (fp32 QKᵀ, fp16 PV). Self-attention is told from cross-attention
by its key count: a cross call with as many keys as queries takes the self table, which only
moves block 25's cross call to fp32.

The patch is an ``optimized_attention_override`` in the MODEL's transformer options, so it
works whatever attention ComfyUI was launched with; calls it does not take go to the override
it found or to that attention.

A copy of ComfyUI-Anima_lora-Adapter's ``fa2.py`` (3.17.0).
"""

import inspect
import logging
import os

logger = logging.getLogger(__name__)

try:
    from flash_attn import flash_attn_f16in_func, flash_attn_f16in_takes
except ImportError:
    flash_attn_f16in_func = flash_attn_f16in_takes = None

OVERRIDE_KEY = "optimized_attention_override"
# Self-attention blocks that keep QKᵀ on fp32 accumulation, by DiT depth (anima_lora's
# networks/attention_dispatch.py). A depth that is not a key has not been measured.
S_ACC_FP32_SELF_BLOCKS = {28: (25,)}


def per_call_s_acc():
    """Whether calls can pick their own QKᵀ accumulation: a wheel with ``s_acc`` and no
    ``FLASH_ATTN_FP16ACC_FWD`` in the environment (it then decides for every call)."""
    return (
        flash_attn_f16in_func is not None
        and "FLASH_ATTN_FP16ACC_FWD" not in os.environ
        and "s_acc" in inspect.signature(flash_attn_f16in_func).parameters
    )


def self_s_acc_table(num_blocks):
    """Per block, the self-attention's ``s_acc``; ``None`` for the wheel's default."""
    if not per_call_s_acc() or num_blocks not in S_ACC_FP32_SELF_BLOCKS:
        return None
    return [0 if i in S_ACC_FP32_SELF_BLOCKS[num_blocks] else 1 for i in range(num_blocks)]


def fa2_fp16_(model):
    """Installs the override on ``model``, a patcher already cloned for this node. Returns
    whether it did."""
    if flash_attn_f16in_func is None:
        logger.info("Anima FA2 fp16: no flash_attn_f16in_func (the sm_120 build), attention left as launched.")
        return False
    dit = model.get_model_object("diffusion_model")
    if not all(hasattr(dit, name) for name in ("blocks", "final_layer", "t_embedding_norm")):
        logger.warning("Anima FA2 fp16: not an Anima DiT, leaving this model as it is.")
        return False
    table = self_s_acc_table(len(dit.blocks))
    options = dict(model.model_options.get("transformer_options", {}))
    previous = options.get(OVERRIDE_KEY)

    def override(func, *args, **kwargs):
        # torch_attention_op: q, k, v as (B, H, S, D), heads, skip_reshape=True, out (B, S, H*D)
        if len(args) == 4 and kwargs.get("skip_reshape") and not kwargs.get("skip_output_reshape") and kwargs.get("mask") is None:
            block = (kwargs.get("transformer_options") or {}).get("block_index")
            q, k, v = (t.transpose(1, 2) for t in args[:3])
            if block is not None and flash_attn_f16in_takes(q, k, v):
                extra = {}
                if table is not None and block < len(table):
                    extra["s_acc"] = table[block] if q.shape[1] == k.shape[1] else 1
                out = flash_attn_f16in_func(q, k, v, softmax_scale=kwargs.get("scale"), **extra)
                return out.flatten(2).to(args[2].dtype)
        if previous is not None:
            return previous(func, *args, **kwargs)
        return func(*args, **kwargs)

    options[OVERRIDE_KEY] = override
    model.model_options["transformer_options"] = options
    if table is None:
        logger.info("Anima FA2 fp16: QKᵀ on the wheel's default accumulation (%d blocks).", len(dit.blocks))
    return True

