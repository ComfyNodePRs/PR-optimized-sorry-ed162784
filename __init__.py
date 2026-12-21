"""Optimized Sorry: per-block compile, the fp32 residual stream and the sm_120 FA2 fp16 path
for Anima and MOSS-Image, as a MODEL patch (``DiTModelSorry``) or a diffusion-model
loader (``DiTModelSorryLoader``). ``web/`` holds the attention knob's install guide."""

from .kernels import register_routes
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"
register_routes()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
