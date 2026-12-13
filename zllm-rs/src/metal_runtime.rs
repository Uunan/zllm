//! Native Apple Silicon Metal GPU runtime for zllm (Rust).

use std::ffi::c_void;
use metal::{
    Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions,
    MTLSize,
};

use crate::codecs::{HuffmanTensor, LUT4Tensor};

const MSL_SOURCE: &str = include_str!("../../zllm/kernels/zllm.metal");

pub struct MetalRuntime {
    pub device: Device,
    pub queue: CommandQueue,
    pub pso_bf16: ComputePipelineState,
    pub pso_lut4: ComputePipelineState,
    pub pso_huffman: ComputePipelineState,
    pub pso_decomp_huff: ComputePipelineState,
}

impl MetalRuntime {
    pub fn new() -> Result<Self, String> {
        let device = Device::system_default().ok_or("No Metal GPU device found")?;
        let queue = device.new_command_queue();
        let opts = CompileOptions::new();
        let lib = device
            .new_library_with_source(MSL_SOURCE, &opts)
            .map_err(|e| format!("Metal shader compile error: {e}"))?;

        let make_pso = |name: &str| -> Result<ComputePipelineState, String> {
            let f = lib
                .get_function(name, None)
                .map_err(|e| format!("Missing Metal function '{name}': {e}"))?;
            device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("Pipeline error for '{name}': {e}"))
        };

        Ok(Self {
            pso_bf16: make_pso("gemv_bf16")?,
            pso_lut4: make_pso("gemv_lut4")?,
            pso_huffman: make_pso("gemv_huffman")?,
            pso_decomp_huff: make_pso("decompress_huffman")?,
            device,
            queue,
        })
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    pub fn max_vram_gb(&self) -> f64 {
        self.device.recommended_max_working_set_size() as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn make_buffer<T>(&self, data: &[T]) -> Buffer {
        let byte_len = std::mem::size_of_val(data);
        if byte_len == 0 {
            return self
                .device
                .new_buffer(4, MTLResourceOptions::StorageModeShared);
        }
        self.device.new_buffer_with_data(
            data.as_ptr() as *const c_void,
            byte_len as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    pub fn make_empty_buffer(&self, byte_len: usize) -> Buffer {
        self.device.new_buffer(
            byte_len.max(4) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    pub fn upload_lut4(&self, t: &LUT4Tensor) -> Vec<Buffer> {
        vec![
            self.make_buffer(&t.sm),
            self.make_buffer(&t.exp_packed),
            self.make_buffer(&t.lut),
            self.make_buffer(&t.row_outlier_offsets),
            self.make_buffer(&t.outlier_cols),
            self.make_buffer(&t.outlier_exps),
            self.make_buffer(&t.outlier_sms),
        ]
    }

    pub fn upload_huffman(&self, t: &HuffmanTensor) -> Vec<Buffer> {
        vec![
            self.make_buffer(&t.sm),
            self.make_buffer(&t.bitstream),
            self.make_buffer(&t.tile_bit_offsets),
            self.make_buffer(&t.lut_sym),
            self.make_buffer(&t.lut_len),
        ]
    }

    pub fn bench_batched_gemv(
        &self,
        pso: &ComputePipelineState,
        buffers: &[&Buffer],
        constants: &[u32],
        m: usize,
        iters: usize,
    ) -> f64 {
        let cb = self.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pso);
        for (i, b) in buffers.iter().enumerate() {
            enc.set_buffer(i as u64, Some(*b), 0);
        }
        for (j, c) in constants.iter().enumerate() {
            enc.set_bytes(
                (buffers.len() + j) as u64,
                4,
                c as *const u32 as *const c_void,
            );
        }
        let simds_per_tg = 4u64;
        let threads_per_tg = simds_per_tg * 32;
        let num_tgs = ((m as u64) + simds_per_tg - 1) / simds_per_tg;
        let grid = MTLSize::new(num_tgs, 1, 1);
        let tg = MTLSize::new(threads_per_tg, 1, 1);
        for _ in 0..iters {
            enc.dispatch_thread_groups(grid, tg);
        }
        enc.end_encoding();
        let t0 = std::time::Instant::now();
        cb.commit();
        cb.wait_until_completed();
        t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64)
    }

    pub fn decompress_huffman_gpu(&self, t: &HuffmanTensor) -> Vec<u16> {
        let bufs = self.upload_huffman(t);
        let out_buf = self.make_empty_buffer(t.m * t.k * 2);
        let num_tiles = t.tile_bit_offsets.len() as u32;
        let ts = t.tile_size as u32;
        let mb = t.max_bits as u32;

        let cb = self.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.pso_decomp_huff);
        for (i, b) in bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        enc.set_buffer(5, Some(&out_buf), 0);
        enc.set_bytes(6, 4, &num_tiles as *const u32 as *const c_void);
        enc.set_bytes(7, 4, &ts as *const u32 as *const c_void);
        enc.set_bytes(8, 4, &mb as *const u32 as *const c_void);

        let tg = 64u64;
        let grid = ((num_tiles as u64 + tg - 1) / tg) * tg;
        enc.dispatch_threads(MTLSize::new(grid, 1, 1), MTLSize::new(tg, 1, 1));
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let ptr = out_buf.contents() as *const u16;
        unsafe { std::slice::from_raw_parts(ptr, t.m * t.k).to_vec() }
    }
}
