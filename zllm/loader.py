"""
zllm.loader — Zero-Conversion Direct `.safetensors` mmap Loader.

Reads raw HuggingFace `.safetensors` files directly via OS `mmap` (zero GGUF conversion,
zero PyTorch dependency, zero full-file RAM duplication), and streams BF16 weight
matrices through a lossless codec straight into Metal GPU VRAM (`MTLBuffer`).
"""

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Tuple
import numpy as np

from zllm.codecs import encode_lut4, encode_huffman, decode_lut4_cpu
from zllm.config import ZLLMConfig
from zllm.metal_runtime import MetalRuntime


@dataclass
class GPUWeightTensor:
    """Handle to a weight matrix resident in Metal GPU VRAM (compressed or uncompressed)."""

    name: str
    shape: Tuple[int, int]
    codec: str
    buffers: tuple
    original_bytes: int
    vram_bytes: int
    tile_size: int = 128
    max_bits: int = 10

    @property
    def bits_per_weight(self) -> float:
        return (self.vram_bytes * 8.0) / (self.shape[0] * self.shape[1])

    @property
    def vram_savings_pct(self) -> float:
        return (1.0 - self.vram_bytes / max(self.original_bytes, 1)) * 100.0


class SafetensorsMmapLoader:
    """Zero-copy mmap reader for one or more `.safetensors` files in a model directory."""

    def __init__(self, model_dir: str):
        self.model_dir = Path(model_dir)
        if self.model_dir.is_file() and self.model_dir.suffix == ".safetensors":
            self.files = [self.model_dir]
        else:
            self.files = sorted(self.model_dir.glob("*.safetensors"))
        if not self.files:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

        self._fhs = []
        self._mmaps = []
        self.index: Dict[str, Tuple[int, int, dict]] = {}  # name -> (file_idx, data_base, meta)

        for f_idx, fpath in enumerate(self.files):
            fh = open(fpath, "rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            header_len = struct.unpack("<Q", mm[:8])[0]
            header = json.loads(mm[8 : 8 + header_len].decode("utf-8"))
            data_base = 8 + header_len
            for k, v in header.items():
                if k == "__metadata__":
                    continue
                self.index[k] = (f_idx, data_base, v)
            self._fhs.append(fh)
            self._mmaps.append(mm)

    def close(self):
        for mm in self._mmaps:
            mm.close()
        for fh in self._fhs:
            fh.close()
        self._mmaps.clear()
        self._fhs.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def list_bf16_2d_tensors(self) -> List[Tuple[str, Tuple[int, int]]]:
        out = []
        for name, (_, _, meta) in self.index.items():
            if meta["dtype"] == "BF16" and len(meta["shape"]) == 2:
                out.append((name, (int(meta["shape"][0]), int(meta["shape"][1]))))
        return out

    def read_bf16_view(self, name: str) -> np.ndarray:
        """Return a zero-copy uint16 numpy view directly over the mmap'd safetensors file."""
        f_idx, data_base, meta = self.index[name]
        assert meta["dtype"] == "BF16", f"Tensor {name} is {meta['dtype']}, expected BF16"
        start, end = meta["data_offsets"]
        mm = self._mmaps[f_idx]
        arr = np.frombuffer(mm, dtype=np.uint16, count=(end - start) // 2, offset=data_base + start)
        return arr.reshape(meta["shape"])

    def load_to_vram(
        self, name: str, runtime: MetalRuntime, cfg: ZLLMConfig
    ) -> GPUWeightTensor:
        """Stream a single BF16 2D tensor from mmap -> lossless codec -> Metal GPU VRAM."""
        w_u16 = self.read_bf16_view(name)
        M, K = w_u16.shape
        orig_bytes = M * K * 2

        if cfg.codec == "bf16":
            buf = runtime.make_buffer(w_u16)
            return GPUWeightTensor(
                name=name, shape=(M, K), codec="bf16", buffers=(buf,), original_bytes=orig_bytes, vram_bytes=orig_bytes
            )

        if cfg.codec == "lut4":
            t = encode_lut4(w_u16)
            if cfg.verify_bit_exact:
                assert np.array_equal(w_u16, decode_lut4_cpu(t)), f"LUT4 bit-exact check failed on {name}"
            bufs = runtime.upload_lut4(t)
            return GPUWeightTensor(
                name=name,
                shape=(M, K),
                codec="lut4",
                buffers=bufs,
                original_bytes=orig_bytes,
                vram_bytes=t.compressed_bytes,
            )

        if cfg.codec == "huffman":
            t = encode_huffman(w_u16, tile_size=cfg.tile_size, max_bits=cfg.max_huffman_bits)
            if cfg.verify_bit_exact:
                dec = runtime.decompress_huffman_gpu(t)
                assert np.array_equal(w_u16, dec), f"Huffman GPU bit-exact check failed on {name}"
            bufs = runtime.upload_huffman(t)
            return GPUWeightTensor(
                name=name,
                shape=(M, K),
                codec="huffman",
                buffers=bufs,
                original_bytes=orig_bytes,
                vram_bytes=t.compressed_bytes,
                tile_size=t.tile_size,
                max_bits=t.max_bits,
            )

        raise ValueError(f"Unsupported codec: {cfg.codec}")
