"""
zllm.metal_runtime — Native Apple Silicon Metal GPU Runtime.

Compiles zllm/kernels/zllm.metal at startup using macOS's built-in Metal compiler
and provides low-level buffer allocation, GEMV dispatch, fused transformer ops,
and hardware GPU timestamp profiling.
"""

import ctypes
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np
import Metal

from zllm.codecs import LUT4Tensor, HuffmanTensor


KERNEL_PATH = Path(__file__).parent / "kernels" / "zllm.metal"


class MetalRuntime:
    """Low-level Apple Silicon Metal GPU runtime for zllm."""

    def __init__(self):
        self.device = Metal.MTLCreateSystemDefaultDevice()
        if self.device is None:
            raise RuntimeError("No Metal GPU device available on this system.")
        self.queue = self.device.newCommandQueue()

        source = KERNEL_PATH.read_text(encoding="utf-8")
        lib, err = self.device.newLibraryWithSource_options_error_(source, None, None)
        if err is not None:
            raise RuntimeError(f"Metal shader compilation failed:\n{err}")
        self.lib = lib

        self.psos: Dict[str, object] = {}
        for name in (
            "gemv_bf16",
            "gemv_lut4",
            "gemv_huffman",
            "decompress_huffman",
            "rmsnorm",
            "silu_mul",
            "vec_add",
        ):
            fn = lib.newFunctionWithName_(name)
            pso, err = self.device.newComputePipelineStateWithFunction_error_(fn, None)
            if err is not None:
                raise RuntimeError(f"Failed to create pipeline for '{name}': {err}")
            self.psos[name] = pso

    @property
    def device_name(self) -> str:
        return str(self.device.name())

    @property
    def max_vram_gb(self) -> float:
        return self.device.recommendedMaxWorkingSetSize() / (1024 ** 3)

    def make_buffer(self, arr: np.ndarray):
        arr = np.ascontiguousarray(arr)
        if arr.nbytes == 0:
            return self.device.newBufferWithLength_options_(4, Metal.MTLResourceStorageModeShared)
        return self.device.newBufferWithBytes_length_options_(
            arr.tobytes(), arr.nbytes, Metal.MTLResourceStorageModeShared
        )

    def make_empty_buffer(self, nbytes: int):
        return self.device.newBufferWithLength_options_(max(nbytes, 4), Metal.MTLResourceStorageModeShared)

    @staticmethod
    def write_buffer(buf, arr: np.ndarray):
        arr = np.ascontiguousarray(arr)
        dst = np.frombuffer(buf.contents().as_buffer(arr.nbytes), dtype=arr.dtype)
        np.copyto(dst, arr.ravel())

    @staticmethod
    def read_buffer(buf, shape: Sequence[int], dtype) -> np.ndarray:
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        return np.frombuffer(buf.contents().as_buffer(nbytes), dtype=dtype).reshape(shape).copy()

    def upload_lut4(self, t: LUT4Tensor):
        return (
            self.make_buffer(t.sm),
            self.make_buffer(t.exp_packed),
            self.make_buffer(t.lut),
            self.make_buffer(t.row_outlier_offsets),
            self.make_buffer(t.outlier_cols),
            self.make_buffer(t.outlier_exps),
        )

    def upload_huffman(self, t: HuffmanTensor):
        return (
            self.make_buffer(t.sm),
            self.make_buffer(t.bitstream),
            self.make_buffer(t.tile_bit_offsets),
            self.make_buffer(t.lut_sym),
            self.make_buffer(t.lut_len),
        )

    def _dispatch_gemv(
        self, pso_name: str, buffers: Sequence, constants: Sequence[int], M: int, simds_per_tg: int = 4
    ) -> float:
        pso = self.psos[pso_name]
        cb = self.queue.commandBuffer()
        enc = cb.computeCommandEncoder()
        enc.setComputePipelineState_(pso)
        for i, b in enumerate(buffers):
            enc.setBuffer_offset_atIndex_(b, 0, i)
        for j, c in enumerate(constants):
            enc.setBytes_length_atIndex_(bytes(ctypes.c_uint32(c)), 4, len(buffers) + j)

        threads_per_tg = simds_per_tg * 32
        num_tgs = (M + simds_per_tg - 1) // simds_per_tg
        enc.dispatchThreadgroups_threadsPerThreadgroup_(
            Metal.MTLSizeMake(num_tgs, 1, 1),
            Metal.MTLSizeMake(threads_per_tg, 1, 1),
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return (cb.GPUEndTime() - cb.GPUStartTime()) * 1000.0

    def gemv_bf16(self, buf_w, buf_x, buf_y, M: int, K: int, simds_per_tg: int = 4) -> float:
        return self._dispatch_gemv("gemv_bf16", (buf_w, buf_x, buf_y), (M, K), M, simds_per_tg)

    def gemv_lut4(self, bufs, buf_x, buf_y, M: int, K: int, simds_per_tg: int = 4) -> float:
        return self._dispatch_gemv("gemv_lut4", (*bufs, buf_x, buf_y), (M, K), M, simds_per_tg)

    def gemv_huffman(
        self, bufs, buf_x, buf_y, M: int, K: int, tile_size: int, max_bits: int, simds_per_tg: int = 4
    ) -> float:
        return self._dispatch_gemv(
            "gemv_huffman", (*bufs, buf_x, buf_y), (M, K, tile_size, max_bits), M, simds_per_tg
        )

    def bench_batched_gemv(
        self, pso_name: str, buffers: Sequence, constants: Sequence[int], M: int, iters: int = 50, simds_per_tg: int = 4
    ) -> float:
        """Run `iters` back-to-back GEMVs in a single MTLCommandBuffer and return pure GPU ms/iter."""
        pso = self.psos[pso_name]
        cb = self.queue.commandBuffer()
        enc = cb.computeCommandEncoder()
        enc.setComputePipelineState_(pso)
        for i, b in enumerate(buffers):
            enc.setBuffer_offset_atIndex_(b, 0, i)
        for j, c in enumerate(constants):
            enc.setBytes_length_atIndex_(bytes(ctypes.c_uint32(c)), 4, len(buffers) + j)

        threads_per_tg = simds_per_tg * 32
        num_tgs = (M + simds_per_tg - 1) // simds_per_tg
        for _ in range(iters):
            enc.dispatchThreadgroups_threadsPerThreadgroup_(
                Metal.MTLSizeMake(num_tgs, 1, 1),
                Metal.MTLSizeMake(threads_per_tg, 1, 1),
            )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return (cb.GPUEndTime() - cb.GPUStartTime()) * 1000.0 / iters

    def decompress_huffman_gpu(self, t: HuffmanTensor) -> np.ndarray:
        bufs = self.upload_huffman(t)
        M, K = t.shape
        out_buf = self.make_empty_buffer(M * K * 2)
        num_tiles = len(t.tile_bit_offsets)
        cb = self.queue.commandBuffer()
        enc = cb.computeCommandEncoder()
        enc.setComputePipelineState_(self.psos["decompress_huffman"])
        for i, b in enumerate(bufs):
            enc.setBuffer_offset_atIndex_(b, 0, i)
        enc.setBuffer_offset_atIndex_(out_buf, 0, 5)
        for j, val in enumerate((num_tiles, t.tile_size, t.max_bits)):
            enc.setBytes_length_atIndex_(bytes(ctypes.c_uint32(val)), 4, 6 + j)
        tg = 64
        grid = ((num_tiles + tg - 1) // tg) * tg
        enc.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSizeMake(grid, 1, 1),
            Metal.MTLSizeMake(tg, 1, 1),
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return self.read_buffer(out_buf, (M, K), np.uint16)

    def rmsnorm(self, buf_x, buf_w, buf_y, N: int, eps: float = 1e-6):
        cb = self.queue.commandBuffer()
        enc = cb.computeCommandEncoder()
        enc.setComputePipelineState_(self.psos["rmsnorm"])
        enc.setBuffer_offset_atIndex_(buf_x, 0, 0)
        enc.setBuffer_offset_atIndex_(buf_w, 0, 1)
        enc.setBuffer_offset_atIndex_(buf_y, 0, 2)
        enc.setBytes_length_atIndex_(bytes(ctypes.c_uint32(N)), 4, 3)
        enc.setBytes_length_atIndex_(bytes(ctypes.c_float(eps)), 4, 4)
        enc.dispatchThreadgroups_threadsPerThreadgroup_(
            Metal.MTLSizeMake(1, 1, 1),
            Metal.MTLSizeMake(256, 1, 1),
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

    def silu_mul(self, buf_gate, buf_up, buf_out, N: int):
        cb = self.queue.commandBuffer()
        enc = cb.computeCommandEncoder()
        enc.setComputePipelineState_(self.psos["silu_mul"])
        enc.setBuffer_offset_atIndex_(buf_gate, 0, 0)
        enc.setBuffer_offset_atIndex_(buf_up, 0, 1)
        enc.setBuffer_offset_atIndex_(buf_out, 0, 2)
        enc.setBytes_length_atIndex_(bytes(ctypes.c_uint32(N)), 4, 3)
        tg = 256
        grid = ((N + tg - 1) // tg) * tg
        enc.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSizeMake(grid, 1, 1),
            Metal.MTLSizeMake(tg, 1, 1),
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

    def vec_add(self, buf_a, buf_b, buf_out, N: int):
        cb = self.queue.commandBuffer()
        enc = cb.computeCommandEncoder()
        enc.setComputePipelineState_(self.psos["vec_add"])
        enc.setBuffer_offset_atIndex_(buf_a, 0, 0)
        enc.setBuffer_offset_atIndex_(buf_b, 0, 1)
        enc.setBuffer_offset_atIndex_(buf_out, 0, 2)
        enc.setBytes_length_atIndex_(bytes(ctypes.c_uint32(N)), 4, 3)
        tg = 256
        grid = ((N + tg - 1) // tg) * tg
        enc.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSizeMake(grid, 1, 1),
            Metal.MTLSizeMake(tg, 1, 1),
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
