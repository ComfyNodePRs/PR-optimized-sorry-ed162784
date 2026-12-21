"""Model Optimizer: per-block compile, the fp32 residual stream and the sm_120 FA2 fp16 path
for Anima and MOSS-Image, as a MODEL patch (``DiTModelOptimizer``) or a diffusion-model
loader (``DiTModelOptimizerLoader``)."""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
