"""Per-block ``torch.compile`` of a DiT, applied at sample time through ComfyUI core's
``set_torch_compile_wrapper``: one small graph reused across the blocks compiles faster and
breaks less than the whole model.

Each model keeps the path it shipped with:

* Anima (and any model with a ``blocks`` / ``transformer_blocks`` / ``layers`` list):
  ComfyUI-Anima-BlockCompile 0.1.0. ``clone(disable_dynamic=True)``, inductor defaults, a
  guard filter that drops ``transformer_options``.
* MOSS-Image: ComfyUI-Spectrum-KSampler's ``moss.py`` (2.15.0). Dynamic shapes, since the
  joint image + text length differs per prompt and per branch, and a non-dynamic delegate
  kept per checkpoint so a re-run does not reload the DiT from disk.

The wrappers the stream and FA2 patches add are copied by ``clone``, so they are applied
before this and survive it.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

BLOCK_ATTR_CANDIDATES = ("blocks", "transformer_blocks", "layers")


def cpp_compiler_available() -> bool:
    """Inductor's own compiler probe (``cl`` on Windows, g++/clang on POSIX). Without a
    compiler inductor fails at the first sample, so the model is left eager instead."""
    try:
        from torch._inductor.cpp_builder import get_cpp_compiler

        get_cpp_compiler()
        return True
    except Exception as exc:  # noqa: BLE001 - any failure means compile won't work
        logger.warning(
            "Optimized Sorry: no working C++ compiler for the inductor backend (%s); "
            "the blocks run eager. Install MSVC Build Tools (cl.exe) on Windows to compile.",
            exc,
        )
        return False


def _skip_transformer_options_guards(guard_entries):
    """Drop ``transformer_options`` from dynamo's guards: ComfyUI passes a fresh dict on
    every ``apply_model`` call, and guarding on it recompiles each block every step. As
    comfy_extras/nodes_torch_compile.py."""
    return [("transformer_options" not in entry.name) for entry in guard_entries]


def compile_blocks(model):
    """A clone of ``model`` with each block compiled (Anima's path)."""
    from comfy_api.torch_helpers import set_torch_compile_wrapper

    # Without disable_dynamic the weights stay symbolic-shaped under dynamo and the
    # per-block matmuls fail the fake-tensor meta check.
    try:
        m = model.clone(disable_dynamic=True)
    except TypeError:
        logger.warning(
            "Optimized Sorry: this ComfyUI build can't disable dynamic VRAM loading via "
            "clone(); compile may fail under lazy weight loading."
        )
        m = model.clone()
    dit = m.get_model_object("diffusion_model")

    keys: list[str] = []
    for attr in BLOCK_ATTR_CANDIDATES:
        blocks = getattr(dit, attr, None)
        if blocks is not None and len(blocks) > 0:
            keys = [f"diffusion_model.{attr}.{i}" for i in range(len(blocks))]
            logger.info("Optimized Sorry: per-block compile of diffusion_model.%s (%d blocks)", attr, len(blocks))
            break
    if not keys:
        logger.warning(
            "Optimized Sorry: no block list on diffusion_model (tried %s); compiling the whole model.",
            ", ".join(BLOCK_ATTR_CANDIDATES),
        )
        keys = ["diffusion_model"]

    set_torch_compile_wrapper(
        model=m,
        keys=keys,
        backend="inductor",
        options={"guard_filter_fn": _skip_transformer_options_guards},
    )
    return m


# The non-dynamic delegate of the last compiled MOSS checkpoint, keyed by its
# cached_patcher_init. One entry: it holds the DiT in host RAM.
_STATIC_BASE: dict = {}


def _static_base(init):
    try:
        key = (init[0], tuple(init[1]), init[2] if len(init) > 2 else None)
        hash(key)
    except TypeError:
        key = None
    base = _STATIC_BASE.get(key) if key is not None else None
    if base is None:
        base = init[0](*init[1], disable_dynamic=True)
        if len(init) > 2:
            base = base[init[2]]
        if key is not None:
            _STATIC_BASE.clear()
            _STATIC_BASE[key] = base
    return base


def _moss_clone_for_compile(model):
    """A non-dynamic clone: under ComfyUI's dynamic VRAM loading the compiled blocks break
    once the DiT is re-staged (a new prompt loads the text encoder in between), failing
    with mismatched matmul shapes. The plain patcher shares one cached delegate model."""
    init = getattr(model, "cached_patcher_init", None)
    if init is not None and getattr(model, "is_dynamic", lambda: False)():
        base = _static_base(init)
        m = model.clone(disable_dynamic=True, model_override=base.get_clone_model_override())
        # Parent the clone on the patcher that owns its model, or each sample's
        # LoadedModel falls back to the dynamic parent and leaves a stale entry.
        m.parent = base
        return m
    try:
        return model.clone(disable_dynamic=True)
    except TypeError:
        logger.warning(
            "Optimized Sorry: this ComfyUI build can't disable dynamic VRAM loading via "
            "clone(); compile may fail under lazy weight loading."
        )
        return model.clone()


UNFUSED_KEY = "optimized_sorry_unfused_input_act"


def _unfused_input_act(executor, *args, **kwargs):
    """Runs the DiT with ``comfy_force_forward`` on its linears, so ``comfy.ops.linear_input_act``
    (MOSS-Image's ``ffn_down``) applies its activation eagerly and calls the linear instead of
    comfy_kitchen's fused INT8 ``linear_input_act``. That one calls the backend through dlpack,
    outside a torch custom op, and fails dynamo's fake-tensor pass; the plain INT8 linear is
    ``torch.ops.comfy_kitchen.int8_linear``. The flags are put back after the call, so an
    uncompiled patcher sharing these modules keeps the fused path."""
    dit = executor.class_obj
    saved = [(mod, mod.__dict__.get("comfy_force_forward")) for mod in dit.modules() if hasattr(mod, "comfy_force_forward")]
    for mod, _ in saved:
        mod.comfy_force_forward = True
    try:
        return executor(*args, **kwargs)
    finally:
        for mod, value in saved:
            if value is None:
                del mod.comfy_force_forward
            else:
                mod.comfy_force_forward = value


def compile_moss_layers(model):
    """A clone of a MOSS-Image ``model`` with each of ``diffusion_model.layers`` compiled,
    dynamic shapes on (as anima_lora's ``library/moss/loader.py::compile_blocks``)."""
    import comfy.patcher_extension
    from comfy_api.torch_helpers import set_torch_compile_wrapper

    m = _moss_clone_for_compile(model)
    num_layers = len(m.get_model_object("diffusion_model").layers)
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 16)
    set_torch_compile_wrapper(
        model=m,
        keys=[f"diffusion_model.layers.{i}" for i in range(num_layers)],
        backend="inductor",
        dynamic=True,
    )
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, UNFUSED_KEY, _unfused_input_act)
    logger.info("Optimized Sorry: per-block compile of diffusion_model.layers (%d blocks, dynamic)", num_layers)
    return m
