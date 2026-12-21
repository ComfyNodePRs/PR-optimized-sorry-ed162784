"""Optimized Sorry: per-block compile, the fp32 residual stream and the sm_120 FA2 fp16 path
in one place, for Anima and MOSS-Image, as a MODEL patch or as a diffusion-model loader.

The model is told by its DiT: ``blocks`` / ``final_layer`` / ``t_embedding_norm`` is Anima,
``layers`` / ``video_embedder`` / ``text_embedder`` is MOSS-Image. Another model gets the
per-block compile only. Anima and MOSS-Image always get the fp32 stream; a model already
in fp32 has nothing to widen and is left as it is.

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
from .kernels import fa2_loaded
from .block_compile import compile_blocks, compile_moss_layers, cpp_compiler_available

logger = logging.getLogger(__name__)

WEIGHT_DTYPES = ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2")
# default: the attention ComfyUI was launched with. optimized: the sm_120 FlashAttention build
# (github.com/sorryhyun/flash-attention-fp16), falling back to default where it is missing.
ATTENTIONS = ("default", "optimized")


def model_kind(dit):
    if all(hasattr(dit, name) for name in ("blocks", "final_layer", "t_embedding_norm")):
        return "anima"
    if all(hasattr(dit, name) for name in ("layers", "video_embedder", "text_embedder")):
        return "moss"
    return None


def optimize(model, compile=True, attention="optimized"):
    """A clone of ``model`` with the fp32 stream and the chosen patches; ``model`` itself is
    not changed."""
    dit = model.get_model_object("diffusion_model")
    kind = model_kind(dit)
    stream = False
    fa2 = False
    compile = compile and cpp_compiler_available()

    if kind == "anima":
        m = model.clone()
        # The stream gives the INT8 kernels their fp32 input; a model already in fp32 has no
        # stream to widen and gets that alone.
        stream = anima_stream.stream_fp32_(m)
        if not stream:
            anima_stream.int8_kernel_fp32_(m)
        if attention == "optimized":
            fa2 = anima_fa2.fa2_fp16_(m)
        if compile:
            m = compile_blocks(m)
    elif kind == "moss":
        stream = moss_stream.is_core_moss(dit) and model.model.get_dtype_inference() != torch.float32
        if stream:
            m = moss_stream.stream_fp32_core(model)
        else:
            if not moss_stream.is_core_moss(dit):
                logger.warning(
                    "Optimized Sorry: the fp32 stream runs on ComfyUI's own MOSS-Image model, not "
                    "the moss-image node's DiT, which keeps its own stream. Load the file with "
                    "this node's loader, MOSS-Image Loader or Load Diffusion Model for it."
                )
            m = model.clone()
        if attention == "optimized":
            fa2 = moss_fa2.fa2_fp16_(m)
        if compile:
            m = compile_moss_layers(m)
    else:
        logger.info(
            "Optimized Sorry: %s is neither Anima nor MOSS-Image; the stream and the optimized "
            "attention leave it as it is.",
            type(dit).__name__,
        )
        m = compile_blocks(model) if compile else model
    logger.info(
        "Optimized Sorry: %s, fp32 stream %s, optimized attention %s, compile %s.",
        kind or type(dit).__name__,
        stream,
        fa2,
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
        # optimized by default where the build is installed; INPUT_TYPES is read anew on
        # every page load, so a restart after installing it is enough.
        "attention": (ATTENTIONS, {
            "default": "optimized" if fa2_loaded() else "default",
            "tooltip": "optimized: the blocks' attention on the RTX 50-series FlashAttention "
            "build (sm_120, github.com/sorryhyun/flash-attention-fp16) with fp16 accumulation "
            "and anima_lora's per-block QKᵀ table. Picking it without the build opens its "
            "install guide; the node then runs ComfyUI's attention. default: ComfyUI's attention.",
        }),
    }


class DiTModelSorry:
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

    def patch(self, model, compile=True, attention="optimized"):
        return (optimize(model, compile, attention),)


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
        raise RuntimeError(f"Optimized Sorry Loader: could not detect the model type of {path}")
    model.cached_patcher_init = (load_file_dit, (path, options))
    return model


class DiTModelSorryLoader:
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
        "and the Optimized Sorry node instead."
    )

    def load(self, unet_name, weight_dtype="default", compile=True, attention="optimized"):
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model = load_file_dit(path, dit_options(weight_dtype))
        return (optimize(model, compile, attention),)


NODE_CLASS_MAPPINGS = {
    "DiTModelSorry": DiTModelSorry,
    "DiTModelSorryLoader": DiTModelSorryLoader,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DiTModelSorry": "Optimized Sorry",
    "DiTModelSorryLoader": "Load Diffusion Model (Optimized Sorry)",
}
