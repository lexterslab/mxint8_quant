"""MXINT8 loader node — loads a model quantized by MXInt8Quantize and runs it.

MXINT8 with block size 32 cannot be expressed as a single fused int8 GEMM
(torch._int_mm accumulates one int32 sum over the whole reduction dimension and
cannot apply per-32-block scales mid-accumulation). Following the paper
faithfully, each quantized Linear keeps INT8 weights with per-block UE8M0 scales
and, at forward time, reconstructs a BFloat16 weight (block dequantization)
before a standard F.linear.

The model is rebuilt with ComfyUI's own model loader using a custom operations
class, so it plugs into ComfyUI's VRAM management like any other diffusion model.
"""

import json
import logging

import torch
from torch import nn, Tensor
import torch.nn.functional as F

import folder_paths
import comfy.sd
import comfy.utils
import comfy.model_management

from .mxint8 import dequantize_mxint8, MXINT8_BLOCK_SIZE

try:
    from comfy.ops import manual_cast
    _COMFY_OPS_AVAILABLE = True
except ImportError:
    _COMFY_OPS_AVAILABLE = False


# Set by the loader node before model construction so the custom Linear can read
# the block size that was used at quantization time.
_ACTIVE_BLOCK_SIZE = MXINT8_BLOCK_SIZE


if _COMFY_OPS_AVAILABLE:

    class MXInt8Ops(manual_cast):
        """Custom operations that load MXINT8 Linear weights and dequantize on forward."""

        class Linear(manual_cast.Linear):
            def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
                super().__init__(in_features, out_features, bias, device, dtype)
                self.register_buffer("weight_scale", None)
                self._is_mxint8 = False
                self._mx_block_size = _ACTIVE_BLOCK_SIZE
                self._mx_in_features = in_features
                self.compute_dtype = torch.bfloat16

            def reset_parameters(self):
                return None

            def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs):
                weight_key = prefix + "weight"
                scale_key = prefix + "weight_scale"
                bias_key = prefix + "bias"

                weight = state_dict.pop(weight_key, None)
                scale = state_dict.pop(scale_key, None)
                bias = state_dict.pop(bias_key, None)

                if weight is not None and weight.dtype == torch.int8 and scale is not None:
                    # MXINT8 quantized layer.
                    self._is_mxint8 = True
                    self.weight = nn.Parameter(weight, requires_grad=False)
                    self.register_buffer("weight_scale", scale.float())
                elif weight is not None:
                    # Unquantized (bf16) layer kept as-is.
                    self._is_mxint8 = False
                    self.weight = nn.Parameter(weight, requires_grad=False)
                else:
                    missing_keys.append(weight_key)

                if bias is not None:
                    self.bias = nn.Parameter(bias, requires_grad=False)
                else:
                    self.bias = None

            def forward(self, x: Tensor) -> Tensor:
                if not self._is_mxint8:
                    # Non-quantized passthrough: align weight/bias to the input
                    # device, since ComfyUI may keep them on CPU until needed.
                    weight = self.weight.to(device=x.device, dtype=x.dtype)
                    bias = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
                    return F.linear(x, weight, bias)

                # Quantized path. ComfyUI's dynamic VRAM loader can leave the
                # int8 weight and scales on CPU; move both to the input device
                # so the block dequantization and F.linear run on the GPU.
                q_weight = self.weight.to(x.device, non_blocking=True)
                scale = self.weight_scale.to(x.device, non_blocking=True)

                w = dequantize_mxint8(
                    q_weight, scale,
                    in_features=self._mx_in_features,
                    block_size=self._mx_block_size,
                    dtype=x.dtype,
                )
                bias = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
                return F.linear(x, w, bias)


class MXInt8Loader:
    """Load an MXINT8 model saved by MXInt8Quantize."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("diffusion_models"),),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "loaders"
    DESCRIPTION = "Load an MXINT8 model produced by the MXINT8 Quantize node."

    def load(self, unet_name):
        global _ACTIVE_BLOCK_SIZE
        if not _COMFY_OPS_AVAILABLE:
            raise RuntimeError("MXInt8Loader requires comfy.ops (update ComfyUI).")

        path = folder_paths.get_full_path("diffusion_models", unet_name)
        sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)

        if not metadata or metadata.get("mxint8_format") != "1":
            raise RuntimeError(
                f"'{unet_name}' is not an MXINT8 model (missing mxint8_format metadata). "
                "Use the standard loader, or re-save with the MXINT8 Quantize node."
            )

        _ACTIVE_BLOCK_SIZE = int(metadata.get("block_size", MXINT8_BLOCK_SIZE))

        model_options = {"custom_operations": MXInt8Ops}
        model = comfy.sd.load_diffusion_model_state_dict(
            sd, model_options=model_options, metadata=metadata
        )
        if model is None:
            raise RuntimeError(f"Failed to build a model from '{unet_name}'.")

        # Tell each quantized Linear its true (unpadded) in_features so block
        # dequantization can strip the right padding. We read this from the saved
        # per-layer metadata rather than the padded weight shape.
        try:
            layer_meta = json.loads(metadata.get("layers", "{}"))
        except json.JSONDecodeError:
            layer_meta = {}

        n_set = 0
        for name, module in model.model.diffusion_model.named_modules():
            if isinstance(module, MXInt8Ops.Linear) and getattr(module, "_is_mxint8", False):
                info = layer_meta.get(name)
                if info and "in_features" in info:
                    module._mx_in_features = int(info["in_features"])
                module._mx_block_size = _ACTIVE_BLOCK_SIZE
                n_set += 1

        logging.info(f"MXINT8: loaded '{unet_name}' (block_size={_ACTIVE_BLOCK_SIZE}, {n_set} quantized layers)")
        print(f"MXINT8: loaded '{unet_name}' (block_size={_ACTIVE_BLOCK_SIZE}, {n_set} quantized layers)")
        return (model,)
