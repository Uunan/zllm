"""
zllm — Zero-Loss LLM Engine Configuration.
"""

from dataclasses import dataclass, field
from typing import Literal, Optional


CodecType = Literal["bf16", "lut4", "huffman"]


@dataclass
class ZLLMConfig:
    """Global configuration for zllm lossless compression and Metal execution."""

    codec: CodecType = "lut4"
    """Lossless weight codec: 'lut4' (-25% VRAM, ~93% speed), 'huffman' (-32% VRAM), or 'bf16' (uncompressed)."""

    tile_size: int = 128
    """Weights per independent parallel tile for Huffman decoding (must divide K)."""

    max_huffman_bits: int = 10
    """Maximum canonical Huffman code length (<= 10 fits 2 KB direct LUT in Metal threadgroup memory)."""

    simds_per_threadgroup: int = 4
    """Number of 32-thread SIMD-groups per Metal threadgroup for GEMV kernels."""

    verify_bit_exact: bool = False
    """If True, verify bit-for-bit weight reconstruction on GPU/CPU during model load."""

    skip_layer_patterns: tuple = ("visual", "vision", "lm_head")
    """Module name substrings to skip when replacing nn.Linear layers."""

    def __post_init__(self):
        if self.codec not in ("bf16", "lut4", "huffman"):
            raise ValueError(f"Unsupported codec: {self.codec}. Choose from 'bf16', 'lut4', 'huffman'.")
        if self.max_huffman_bits > 10:
            raise ValueError("max_huffman_bits must be <= 10 to fit in 1024-entry threadgroup LUT.")
        if self.tile_size % 4 != 0:
            raise ValueError("tile_size must be a multiple of 4 for vectorized Metal loads.")
