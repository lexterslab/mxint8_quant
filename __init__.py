"""MXINT8 for ComfyUI — fine-grained block quantization from the paper
"INT v.s. FP: A Comprehensive Study of Fine-Grained Low-bit Quantization
Formats" (arXiv:2510.25602).

Provides two nodes:
  - MXInt8Quantize : quantize a diffusion model to MXINT8 and save it.
  - MXInt8Loader   : load an MXINT8 model produced by MXInt8Quantize.
"""

import logging

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

try:
    from .mxint8_quantize import MXInt8Quantize
    from .mxint8_loader import MXInt8Loader

    NODE_CLASS_MAPPINGS.update({
        "MXInt8Quantize": MXInt8Quantize,
        "MXInt8Loader": MXInt8Loader,
    })
    NODE_DISPLAY_NAME_MAPPINGS.update({
        "MXInt8Quantize": "MXINT8 Quantize & Save",
        "MXInt8Loader": "MXINT8 Load Model",
    })
except ImportError as e:
    logging.error(f"MXINT8: Failed to import nodes: {e}")

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
