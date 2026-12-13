"""
zllm — Zero-Loss LLM Engine.
Lossless VRAM weight compression with on-the-fly Apple Silicon Metal GPU kernel decompression.
"""

from zllm.config import ZLLMConfig
from zllm.codecs import (
    LUT4Tensor,
    HuffmanTensor,
    analyze_entropy,
    encode_lut4,
    decode_lut4_cpu,
    encode_huffman,
)
from zllm.metal_runtime import MetalRuntime
from zllm.loader import SafetensorsMmapLoader, GPUWeightTensor

__version__ = "0.1.0"
__all__ = [
    "ZLLMConfig",
    "LUT4Tensor",
    "HuffmanTensor",
    "analyze_entropy",
    "encode_lut4",
    "decode_lut4_cpu",
    "encode_huffman",
    "MetalRuntime",
    "SafetensorsMmapLoader",
    "GPUWeightTensor",
]
