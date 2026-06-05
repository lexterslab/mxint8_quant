"""MXINT8 quantization node — quantizes a diffusion model's Linear layers to
the MXINT8 format from the paper (arXiv:2510.25602) and saves it to a
safetensors file that the companion MXInt8Loader node can load back.

This is a standalone path: it does NOT use the W8A8 / torch._int_mm machinery
elsewhere in this package. The math lives in mxint8.py.
"""

import os
import json
import logging

import torch
from torch import nn

import folder_paths
import comfy.model_management
from safetensors.torch import save_file

from .mxint8 import quantize_mxint8, MXINT8_BLOCK_SIZE, compute_qsnr


def _iter_named_linears(root: nn.Module):
    """Yield (name, module) for every nn.Linear in the module tree."""
    for name, module in root.named_modules():
        if isinstance(module, nn.Linear):
            yield name, module


def _should_quantize(name: str, in_features: int, out_features: int,
                     block_size: int, excluded: list[str]) -> bool:
    """A Linear layer is quantized only if it is safe and well-formed.

    Skip rules:
      - name matches an excluded substring (sensitive embedding/projection layers)
      - in_features smaller than one block (cannot form a block)
      - degenerate 1-wide layers
    """
    if any(ex and ex in name for ex in excluded):
        return False
    if in_features < block_size:
        return False
    if in_features <= 1 or out_features <= 1:
        return False
    return True


class MXInt8Quantize:
    """Quantize a MODEL to MXINT8 (block size 32, UE8M0 scale) and save it."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "filename_prefix": ("STRING", {"default": "mxint8/MXINT8_Model"}),
                "block_size": ("INT", {
                    "default": MXINT8_BLOCK_SIZE, "min": 16, "max": 256, "step": 16,
                    "tooltip": "Elements per block sharing one UE8M0 scale. Paper Table 1 uses 32 for MX formats.",
                }),
            },
            "optional": {
                "excluded_names": ("STRING", {
                    "default": "",
                    "tooltip": "Comma-separated substrings; matching Linear layers stay in BF16 (e.g. embedders, final projections).",
                }),
                "report_qsnr": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Print average QSNR (paper Eq. 10) across quantized layers. Slower; for verification.",
                }),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "quantize"
    OUTPUT_NODE = True
    CATEGORY = "loaders"
    DESCRIPTION = "Quantize a diffusion model to MXINT8 (paper arXiv:2510.25602) and save to safetensors."

    def quantize(self, model, filename_prefix, block_size=MXINT8_BLOCK_SIZE,
                 excluded_names="", report_qsnr=False):
        excluded = [e.strip() for e in excluded_names.split(",") if e.strip()]

        # Fully load the model so every weight is materialized and on a real device.
        comfy.model_management.load_models_gpu([model], force_full_load=True)
        diffusion_model = model.model.diffusion_model
        work_device = comfy.model_management.get_torch_device()

        # Step 1: decide which Linear layers get quantized, keyed by their
        # weight/bias parameter names so we can match them in the state dict.
        quant_linears: dict[str, dict] = {}   # weight_key -> {name, in, out, bias_key}
        for name, module in _iter_named_linears(diffusion_model):
            in_f = module.in_features
            out_f = module.out_features
            if not _should_quantize(name, in_f, out_f, block_size, excluded):
                continue
            quant_linears[name + ".weight"] = {
                "name": name,
                "in_features": in_f,
                "out_features": out_f,
                "bias_key": name + ".bias",
            }

        # Step 2: walk the FULL state dict so nothing is lost (RMSNorm weights,
        # embeddings, non-Linear params). Quantizable Linear weights are replaced
        # by their INT8 + UE8M0 scale; every other tensor passes through in bf16.
        sd = diffusion_model.state_dict()

        tensors: dict[str, torch.Tensor] = {}
        layer_meta: dict[str, dict] = {}
        n_quant = 0
        n_passthrough = 0
        qsnr_sum = 0.0
        qsnr_count = 0

        for key, tensor in sd.items():
            info = quant_linears.get(key)
            if info is not None:
                # Quantize this Linear weight to MXINT8.
                w = tensor.detach().to(work_device).float()
                q_int8, scales, pad = quantize_mxint8(w, block_size=block_size)

                if report_qsnr:
                    from .mxint8 import dequantize_mxint8
                    w_dq = dequantize_mxint8(q_int8, scales, info["in_features"], block_size, dtype=torch.float32)
                    qsnr_sum += compute_qsnr(w, w_dq)
                    qsnr_count += 1

                tensors[key] = q_int8.cpu()
                tensors[key.rsplit(".", 1)[0] + ".weight_scale"] = scales.cpu()
                layer_meta[info["name"]] = {
                    "quantized": True,
                    "in_features": info["in_features"],
                    "out_features": info["out_features"],
                    "pad": pad,
                }
                n_quant += 1
                del w, q_int8, scales
            else:
                # Pass through unchanged (in bf16): RMSNorm, embeddings, biases,
                # and any Linear layer we chose not to quantize.
                tensors[key] = tensor.detach().to(torch.bfloat16).cpu()
                n_passthrough += 1

        # Header metadata. safetensors metadata values must be strings.
        header = {
            "mxint8_format": "1",
            "block_size": str(block_size),
            "layers": json.dumps(layer_meta),
        }

        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        out_path = os.path.join(full_output_folder, f"{filename}_{counter:05}_.safetensors")
        os.makedirs(full_output_folder, exist_ok=True)
        save_file(tensors, out_path, metadata=header)

        msg = (f"MXINT8: saved {n_quant} quantized + {n_passthrough} passthrough tensors "
               f"(block_size={block_size}) -> {out_path}")
        logging.info(msg)
        print(msg)
        if report_qsnr and qsnr_count:
            print(f"MXINT8: average QSNR over {qsnr_count} layers = {qsnr_sum / qsnr_count:.2f} dB")

        return {}
