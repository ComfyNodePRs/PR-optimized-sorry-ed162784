"""Model Optimizer: per-block compile, the fp32 residual stream and the sm_120 FA2 fp16 path
in one place, for Anima and MOSS-Image, as a MODEL patch or as a diffusion-model loader.

The model is told by its DiT: ``blocks`` / ``final_layer`` / ``t_embedding_norm`` is Anima,
``layers`` / ``video_embedder`` / ``text_embedder`` is MOSS-Image. Another model gets the
per-block compile only.

The patches go on in one order: stream, then FA2 (both are wrappers, object patches and
transformer options, which ``clone`` copies), then compile, whose non-dynamic clone keeps
them. The stream keys are the Adapter's and the Toolkit's, so on a MODEL that already went
through those nodes the stream is replaced, not stacked; a second FA2 override takes the
calls first and hands the rest to the earlier one.
"""

from __future__ import annotations

import logging

import comfy.sd
import comfy.utils
import folder_paths
import torch

from . import anima_fa2, anima_stream, moss_fa2, moss_stream
from .block_compile import compile_blocks, compile_moss_layers, cpp_compiler_available

logger = logging.getLogger(__name__)

STREAMS = ("auto", "fp32", "bf16")
# What "auto" runs, per model: each node pack's own default (the Anima Adapter Loader's
# fp32, the MOSS-Image Loader's bf16).
AUTO_STREAM = {"anima": "fp32", "moss": "bf16"}
WEIGHT_DTYPES = ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2")


def model_kind(dit):
    if all(hasattr(dit, name) for name in ("blocks", "final_layer", "t_embedding_norm")):
        return "anima"
    if all(hasattr(dit, name) for name in ("layers", "video_embedder", "text_embedder")):
        return "moss"
    return None


def optimize(model, compile=True, stream="auto", fa2_fp16=True):
    """A clone of ``model`` with the chosen patches; ``model`` itself is not changed."""
    dit = model.get_model_object("diffusion_model")
    kind = model_kind(dit)
    if stream == "auto":
        stream = AUTO_STREAM.get(kind, "bf16")
    compile = compile and cpp_compiler_available()

    if kind == "anima":
        m = model.clone()
        if stream == "fp32":
            anima_stream.stream_fp32_(m)  # takes the INT8 kernels' fp32 input with it
        else:
            anima_stream.int8_kernel_fp32_(m)
        if fa2_fp16:
            anima_fa2.fa2_fp16_(m)
        if compile:
            m = compile_blocks(m)
    elif kind == "moss":
        if stream == "fp32":
            if not moss_stream.is_core_moss(dit):
                raise ValueError(
                    "Model Optimizer: the fp32 stream runs on ComfyUI's own MOSS-Image model, "
                    "not the moss-image node's DiT. Load the file with this node's loader, "
                    "MOSS-Image Loader or Load Diffusion Model, or set stream to bf16."
                )
            m = moss_stream.stream_fp32_core(model)
        else:
            m = model.clone()
        if fa2_fp16:
            moss_fa2.fa2_fp16_(m)
        if compile:
            m = compile_moss_layers(m)
    else:
        if stream == "fp32" or fa2_fp16:
            logger.info(
                "Model Optimizer: %s is neither Anima nor MOSS-Image; stream and fa2_fp16 "
                "leave it as it is.",
                type(dit).__name__,
            )
        m = compile_blocks(model) if compile else model
    logger.info(
        "Model Optimizer: %s, stream %s, fa2_fp16 %s, compile %s.",
        kind or type(dit).__name__,
        stream if kind else "as loaded",
        fa2_fp16 if kind else "off",
        compile,
    )
    return m


def _options(compile_default=True):
    return {
        "compile": ("BOOLEAN", {
            "default": compile_default,
            "tooltip": "torch.compile each DiT block (inductor). The first sample compiles "
            "(slow), later ones run faster. Without a C++ compiler the blocks stay eager.",
        }),
        "stream": (STREAMS, {
            "default": "auto",
            "tooltip": "DiT residual stream precision. fp32: the stream, modulation, norms, "
            "embedders and head run in fp32 around the block GEMMs (bf16, INT8 or fp8); "
            "a seed renders differently from bf16. auto: fp32 on Anima, bf16 on MOSS-Image.",
        }),
        "fa2_fp16": ("BOOLEAN", {
            "default": True,
            "tooltip": "RTX 50-series FlashAttention build (sm_120): the blocks' attention "
            "on its fp16-input path with anima_lora's per-block QKᵀ accumulation. Without "
            "that build it does nothing.",
        }),
    }


class DiTModelOptimizer:
    """The patches on a MODEL from any loader (LoRA and adapter loaders before it)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), **_options()}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "advanced/model"
    DESCRIPTION = (
        "Per-block torch.compile, the fp32 residual stream and the sm_120 FlashAttention "
        "fp16 path for Anima and MOSS-Image, applied in the right order. Place it after the "
        "loader and LoRA nodes, before the sampler. No weight is reloaded."
    )

    def patch(self, model, compile=True, stream="auto", fa2_fp16=True):
        return (optimize(model, compile, stream, fa2_fp16),)


def fuse_int8_qkv(state):
    """A MOSS-Image INT8 file's ``proj.q`` / ``k`` / ``v`` rows as one ``proj.qkv``, the
    fused layout ComfyUI detects (ComfyUI-MOSS-Toolkit's ``loader.py``). No other model
    has these keys."""
    heads = [k[: -len("q.comfy_quant")] for k in state if k.endswith(".proj.q.comfy_quant")]
    for head in heads:
        for suffix in ("weight", "weight_scale"):
            rows = [state.pop(f"{head}{p}.{suffix}") for p in "qkv"]
            state[f"{head}qkv.{suffix}"] = torch.cat(rows)
        state[f"{head}qkv.comfy_quant"] = state.pop(f"{head}q.comfy_quant")
        del state[f"{head}k.comfy_quant"], state[f"{head}v.comfy_quant"]
    return state


def dit_options(weight_dtype):
    """``model_options`` for ``weight_dtype``, as ``Load Diffusion Model``."""
    options = {}
    if weight_dtype in ("fp8_e4m3fn", "fp8_e4m3fn_fast"):
        options["dtype"] = torch.float8_e4m3fn
    elif weight_dtype == "fp8_e5m2":
        options["dtype"] = torch.float8_e5m2
    if weight_dtype == "fp8_e4m3fn_fast":
        options["fp8_optimizations"] = True
    return options


def load_file_dit(path, options, disable_dynamic=False):
    """A diffusion-model file, as ``Load Diffusion Model`` after :func:`fuse_int8_qkv`. It is
    the patcher's ``cached_patcher_init``, which compile's non-dynamic clone reloads through."""
    state, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    model = comfy.sd.load_diffusion_model_state_dict(
        fuse_int8_qkv(state), model_options=options, metadata=metadata, disable_dynamic=disable_dynamic
    )
    if model is None:
        raise RuntimeError(f"Model Optimizer Loader: could not detect the model type of {path}")
    model.cached_patcher_init = (load_file_dit, (path, options))
    return model


class DiTModelOptimizerLoader:
    """``Load Diffusion Model`` with the patches on what it loads."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("diffusion_models"),),
                "weight_dtype": (WEIGHT_DTYPES, {"advanced": True}),
                **_options(),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "loaders"
    DESCRIPTION = (
        "Loads a DiT from models/diffusion_models/ (Anima or MOSS-Image: bf16, fp8 or INT8) "
        "with per-block torch.compile, the fp32 residual stream and the sm_120 "
        "FlashAttention fp16 path. A merged CJK checkpoint goes through Anima Merged Loader "
        "and the Model Optimizer node instead."
    )

    def load(self, unet_name, weight_dtype="default", compile=True, stream="auto", fa2_fp16=True):
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model = load_file_dit(path, dit_options(weight_dtype))
        return (optimize(model, compile, stream, fa2_fp16),)


NODE_CLASS_MAPPINGS = {
    "DiTModelOptimizer": DiTModelOptimizer,
    "DiTModelOptimizerLoader": DiTModelOptimizerLoader,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DiTModelOptimizer": "Model Optimizer",
    "DiTModelOptimizerLoader": "Load Diffusion Model (Model Optimizer)",
}
