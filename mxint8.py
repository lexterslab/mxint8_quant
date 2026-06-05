"""MXINT8 block-wise quantization — a 1:1 implementation of the MXINT8 format
described in "INT v.s. FP: A Comprehensive Study of Fine-Grained Low-bit
Quantization Formats" (arXiv:2510.25602).

MXINT8 (paper Table 1):
    - Block size        : 32 elements share one scale
    - Element range     : symmetric signed INT8, [-127, 127]   (paper Sec. 3.2)
    - Scale format      : UE8M0 — an 8-bit unsigned exponent, i.e. the scale is
                          a pure power of two 2^e  (paper footnote 1)

Scale computation (paper Sec. 3.2):
    s   = AbsMax(block) / Qmax            with Qmax = 127           (Eq. 7)
    s'  = 2^clip(ceil(log2(s)), -127, 127)                          (Eq. 9)

The paper rounds the UE8M0 exponent *up* (ceil), unlike the original OCP spec
which rounds down (Eq. 8). Rounding up guarantees the block maximum is never
clipped, which the paper shows avoids the extra clipping error of Eq. 8.

This module is self-contained: it does not depend on the W8A8 / torch._int_mm
inference path used by the rest of this package. Dequantization reconstructs a
BFloat16/FP32 weight that can be consumed by an ordinary nn.Linear forward.
"""

import torch
from torch import Tensor

# Paper Table 1: MXINT8 uses a fixed block size of 32 and Qmax = 127.
MXINT8_BLOCK_SIZE = 32
MXINT8_QMAX = 127


def _ue8m0_scale_from_absmax(abs_max: Tensor, qmax: int = MXINT8_QMAX) -> Tensor:
    """Compute the UE8M0 (power-of-two) scale for each block.

    Implements paper Eq. (7) followed by Eq. (9) with ceil rounding:
        s  = AbsMax / Qmax
        s' = 2 ^ clip(ceil(log2(s)), -127, 127)

    Args:
        abs_max: Per-block absolute maximum, shape (..., num_blocks, 1).
        qmax:    Maximum representable INT magnitude (127 for MXINT8).

    Returns:
        Power-of-two scales s', same shape as abs_max, as float32.
    """
    abs_max = abs_max.float()
    # s = AbsMax / Qmax  (Eq. 7). Guard zero blocks so log2 stays finite.
    s = (abs_max / qmax).clamp(min=1e-30)
    # UE8M0 exponent, rounded UP (Eq. 9). Clip exponent to the 8-bit range.
    exp = torch.ceil(torch.log2(s)).clamp(-127.0, 127.0)
    return torch.exp2(exp)


def quantize_mxint8(weight: Tensor, block_size: int = MXINT8_BLOCK_SIZE):
    """Quantize a 2D weight to MXINT8 along the last (input) dimension.

    The last dimension is partitioned into contiguous blocks of `block_size`.
    Each block gets one UE8M0 scale and is quantized to the symmetric INT8
    range [-127, 127] (paper Sec. 3.2, Table 1).

    The returned INT8 weight keeps the *original* [out_features, in_features]
    shape (any right-padding used to form whole blocks is stripped before
    returning) so it stays compatible with the model architecture. The trailing
    partial block, if any, is scaled using only its real elements.

    Args:
        weight:     2D tensor [out_features, in_features].
        block_size: Elements per block (default 32, paper Table 1).

    Returns:
        q_int8:     INT8 tensor [out_features, in_features] (original shape).
        scales:     UE8M0 scales [out_features, num_blocks], float32, where
                    num_blocks = ceil(in_features / block_size).
        pad:        Number of virtual columns the last block was short by
                    (0 if in_features is a multiple of block_size).
    """
    if weight.ndim != 2:
        raise ValueError(f"quantize_mxint8 expects a 2D weight, got shape {tuple(weight.shape)}")

    out_f, in_f = weight.shape
    pad = (block_size - (in_f % block_size)) % block_size
    w = weight.float()
    if pad:
        # Pad with zeros on the right so we can reshape into whole blocks; the
        # padded zeros do not affect a block's AbsMax and quantize to 0.
        w = torch.nn.functional.pad(w, (0, pad))

    padded_in = in_f + pad
    num_blocks = padded_in // block_size

    # (out, padded_in) -> (out, num_blocks, block_size)
    w_blocked = w.reshape(out_f, num_blocks, block_size)

    abs_max = w_blocked.abs().amax(dim=-1, keepdim=True)          # (out, nb, 1)
    scales = _ue8m0_scale_from_absmax(abs_max, MXINT8_QMAX)        # (out, nb, 1)

    # Quantize: round(x / s') then symmetric clip to [-127, 127] (Sec. 3.2).
    q = torch.round(w_blocked / scales).clamp_(-MXINT8_QMAX, MXINT8_QMAX)
    q_int8 = q.reshape(out_f, padded_in).to(torch.int8)

    # Strip the padding so the stored weight matches the architecture shape.
    if pad:
        q_int8 = q_int8[:, :in_f].contiguous()

    return q_int8, scales.reshape(out_f, num_blocks).contiguous(), pad


def dequantize_mxint8(
    q_int8: Tensor,
    scales: Tensor,
    in_features: int,
    block_size: int = MXINT8_BLOCK_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Reconstruct a float weight from MXINT8 data.

    Args:
        q_int8:      INT8 weight [out_features, in_features] (original shape).
        scales:      UE8M0 scales [out_features, num_blocks].
        in_features: Original input dimension (equals q_int8.shape[1]).
        block_size:  Elements per block (default 32).
        dtype:       Output dtype (default bfloat16).

    Returns:
        Float weight [out_features, in_features] in `dtype`.
    """
    out_f, real_in = q_int8.shape
    pad = (block_size - (real_in % block_size)) % block_size
    padded_in = real_in + pad
    num_blocks = padded_in // block_size

    q = q_int8
    if pad:
        # Re-pad with zeros to reshape into whole blocks; padding contributes 0.
        q = torch.nn.functional.pad(q.float(), (0, pad))
    else:
        q = q.float()

    q_blocked = q.reshape(out_f, num_blocks, block_size)
    s = scales.reshape(out_f, num_blocks, 1).float()
    w = (q_blocked * s).reshape(out_f, padded_in)

    if pad:
        w = w[:, :real_in]
    return w.to(dtype)


def compute_qsnr(x: Tensor, x_dequant: Tensor) -> float:
    """Quantization Signal-to-Noise Ratio in dB (paper Eq. 10).

    QSNR = -10 * log10( ||x - x_q||^2 / ||x||^2 ). Higher is better. Useful for
    sanity-checking a quantized layer; not used in the hot path.
    """
    x = x.float()
    noise = (x - x_dequant.float()).pow(2).sum()
    signal = x.pow(2).sum().clamp(min=1e-30)
    if noise == 0:
        return float("inf")
    return float(-10.0 * torch.log10(noise / signal))
