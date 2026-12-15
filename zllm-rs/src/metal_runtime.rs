//! Native Apple Silicon Metal GPU runtime for zllm v1.0.0.
//! Supports single-command-buffer batched inference for zero CPU-GPU sync overhead.

use std::ffi::c_void;
use metal::{
    Buffer, CommandQueue, CompileOptions, ComputeCommandEncoderRef, ComputePipelineState, Device,
    MTLResourceOptions, MTLSize,
};

use crate::codecs::{HuffmanTensor, LUT4Tensor};

const MSL_SOURCE: &str = include_str!("../kernels/zllm.metal");

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Codec {
    Bf16,
    Lut4,
    Huffman,
}

pub struct GpuWeight {
    pub m: usize,
    pub k: usize,
    pub codec: Codec,
    pub bufs: Vec<(Buffer, u64)>,
    pub orig_bytes: usize,
    pub vram_bytes: usize,
}

pub struct MetalRuntime {
    pub device: Device,
    pub queue: CommandQueue,
    pub pso_bf16: ComputePipelineState,
    pub pso_lut4: ComputePipelineState,
    pub pso_huffman: ComputePipelineState,
    pub pso_decomp_huff: ComputePipelineState,
    pub pso_embed_bf16: ComputePipelineState,
    pub pso_embed_lut4: ComputePipelineState,
    pub pso_embed_huff: ComputePipelineState,
    pub pso_rmsnorm_qwen: ComputePipelineState,
    pub pso_rmsnorm: ComputePipelineState,
    pub pso_silu_mul: ComputePipelineState,
    pub pso_vec_add: ComputePipelineState,
    pub pso_vec_add_inplace: ComputePipelineState,
    pub pso_conv1d: ComputePipelineState,
    pub pso_gated_delta: ComputePipelineState,
    pub pso_attn_prep: ComputePipelineState,
    pub pso_attn_decode: ComputePipelineState,
    pub pso_rmsnorm_heads: ComputePipelineState,
    pub pso_rope_kv: ComputePipelineState,
    pub pso_gqa_attn: ComputePipelineState,
    pub pso_argmax: ComputePipelineState,
}

impl MetalRuntime {
    pub fn new() -> Result<Self, String> {
        let device = Device::system_default().ok_or("No Metal GPU device found")?;
        let queue = device.new_command_queue();
        let opts = CompileOptions::new();
        let lib = device
            .new_library_with_source(MSL_SOURCE, &opts)
            .map_err(|e| format!("Metal shader compile error: {e}"))?;

        let pso = |name: &str| -> Result<ComputePipelineState, String> {
            let f = lib
                .get_function(name, None)
                .map_err(|e| format!("Missing Metal function '{name}': {e}"))?;
            device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("Pipeline error for '{name}': {e}"))
        };

        Ok(Self {
            pso_bf16: pso("gemv_bf16")?,
            pso_lut4: pso("gemv_lut4")?,
            pso_huffman: pso("gemv_huffman")?,
            pso_decomp_huff: pso("decompress_huffman")?,
            pso_embed_bf16: pso("embed_bf16")?,
            pso_embed_lut4: pso("embed_lut4")?,
            pso_embed_huff: pso("embed_huffman")?,
            pso_rmsnorm_qwen: pso("rmsnorm_qwen")?,
            pso_rmsnorm: pso("rmsnorm")?,
            pso_silu_mul: pso("silu_mul")?,
            pso_vec_add: pso("vec_add")?,
            pso_vec_add_inplace: pso("vec_add_inplace")?,
            pso_conv1d: pso("causal_conv1d_silu")?,
            pso_gated_delta: pso("gated_delta_step")?,
            pso_attn_prep: pso("qwen_attn_prep")?,
            pso_attn_decode: pso("qwen_attn_decode")?,
            pso_rmsnorm_heads: pso("rmsnorm_heads_inplace")?,
            pso_rope_kv: pso("rope_and_kv_store")?,
            pso_gqa_attn: pso("gqa_attn_decode")?,
            pso_argmax: pso("argmax_f32")?,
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
            return self.device.new_buffer(4, MTLResourceOptions::StorageModeShared);
        }
        self.device.new_buffer_with_data(
            data.as_ptr() as *const c_void,
            byte_len as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    /// True zero-copy Metal buffer directly wrapping a 16KB-page-aligned mmap region!
    pub fn make_no_copy_buffer(&self, ptr: *mut c_void, byte_len: usize) -> Buffer {
        self.device.new_buffer_with_bytes_no_copy(
            ptr,
            byte_len as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        )
    }

    pub fn make_empty_buffer(&self, byte_len: usize) -> Buffer {
        let buf = self.device.new_buffer(byte_len.max(4) as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::write_bytes(buf.contents() as *mut u8, 0, byte_len.max(4));
        }
        buf
    }

    pub fn upload_lut4(&self, t: &LUT4Tensor) -> Vec<(Buffer, u64)> {
        vec![
            (self.make_buffer(&t.sm), 0),
            (self.make_buffer(&t.exp_packed), 0),
            (self.make_buffer(&t.lut), 0),
            (self.make_buffer(&t.row_outlier_offsets), 0),
            (self.make_buffer(&t.outlier_cols), 0),
            (self.make_buffer(&t.outlier_exps), 0),
            (self.make_buffer(&t.outlier_sms), 0),
        ]
    }

    pub fn upload_huffman(&self, t: &HuffmanTensor) -> Vec<(Buffer, u64)> {
        vec![
            (self.make_buffer(&t.sm), 0),
            (self.make_buffer(&t.bitstream), 0),
            (self.make_buffer(&t.row_word_base), 0),
            (self.make_buffer(&t.lane_rel_offsets), 0),
            (self.make_buffer(&t.lut_packed), 0),
        ]
    }

    /// Encode a compressed or uncompressed GEMV (`y = W @ x`) into an existing Metal compute encoder!
    pub fn encode_gemv(&self, enc: &ComputeCommandEncoderRef, w: &GpuWeight, x: &Buffer, y: &Buffer) {
        let pso = match w.codec {
            Codec::Bf16 => &self.pso_bf16,
            Codec::Lut4 => &self.pso_lut4,
            Codec::Huffman => &self.pso_huffman,
        };
        enc.set_compute_pipeline_state(pso);
        for (i, (b, off)) in w.bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), *off);
        }
        let n = w.bufs.len() as u64;
        enc.set_buffer(n, Some(x), 0);
        enc.set_buffer(n + 1, Some(y), 0);
        let m_u32 = w.m as u32;
        let k_u32 = w.k as u32;
        enc.set_bytes(n + 2, 4, &m_u32 as *const u32 as *const c_void);
        enc.set_bytes(n + 3, 4, &k_u32 as *const u32 as *const c_void);

        let simds = 4u64;
        let num_tgs = (w.m as u64 + simds - 1) / simds;
        enc.dispatch_thread_groups(MTLSize::new(num_tgs, 1, 1), MTLSize::new(simds * 32, 1, 1));
    }

    /// Encode embedding lookup from compressed or uncompressed `embed_tokens` directly into `out`.
    pub fn encode_embed(&self, enc: &ComputeCommandEncoderRef, w: &GpuWeight, token_id: u32, out: &Buffer) {
        let k_u32 = w.k as u32;
        match w.codec {
            Codec::Bf16 => {
                enc.set_compute_pipeline_state(&self.pso_embed_bf16);
                enc.set_buffer(0, Some(&w.bufs[0].0), w.bufs[0].1);
                enc.set_buffer(1, Some(out), 0);
                enc.set_bytes(2, 4, &token_id as *const u32 as *const c_void);
                enc.set_bytes(3, 4, &k_u32 as *const u32 as *const c_void);
                let tg = 256u64;
                let grid = ((w.k as u64 + tg - 1) / tg) * tg;
                enc.dispatch_threads(MTLSize::new(grid, 1, 1), MTLSize::new(tg, 1, 1));
            }
            Codec::Lut4 => {
                enc.set_compute_pipeline_state(&self.pso_embed_lut4);
                for (i, (b, off)) in w.bufs.iter().enumerate() {
                    enc.set_buffer(i as u64, Some(b), *off);
                }
                enc.set_buffer(7, Some(out), 0);
                enc.set_bytes(8, 4, &token_id as *const u32 as *const c_void);
                enc.set_bytes(9, 4, &k_u32 as *const u32 as *const c_void);
                enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
            }
            Codec::Huffman => {
                enc.set_compute_pipeline_state(&self.pso_embed_huff);
                for (i, (b, off)) in w.bufs.iter().enumerate() {
                    enc.set_buffer(i as u64, Some(b), *off);
                }
                enc.set_buffer(5, Some(out), 0);
                enc.set_bytes(6, 4, &token_id as *const u32 as *const c_void);
                enc.set_bytes(7, 4, &k_u32 as *const u32 as *const c_void);
                enc.dispatch_threads(MTLSize::new(32, 1, 1), MTLSize::new(32, 1, 1));
            }
        }
    }

    pub fn encode_rmsnorm_qwen(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        n: u32,
        eps: f32,
    ) {
        enc.set_compute_pipeline_state(&self.pso_rmsnorm_qwen);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(w), 0);
        enc.set_buffer(2, Some(y), 0);
        enc.set_bytes(3, 4, &n as *const u32 as *const c_void);
        enc.set_bytes(4, 4, &eps as *const f32 as *const c_void);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    }

    pub fn encode_silu_mul(&self, enc: &ComputeCommandEncoderRef, gate: &Buffer, up: &Buffer, out: &Buffer, n: u32) {
        enc.set_compute_pipeline_state(&self.pso_silu_mul);
        enc.set_buffer(0, Some(gate), 0);
        enc.set_buffer(1, Some(up), 0);
        enc.set_buffer(2, Some(out), 0);
        enc.set_bytes(3, 4, &n as *const u32 as *const c_void);
        let tg = 256u64;
        let grid = ((n as u64 + tg - 1) / tg) * tg;
        enc.dispatch_threads(MTLSize::new(grid, 1, 1), MTLSize::new(tg, 1, 1));
    }

    pub fn encode_vec_add(&self, enc: &ComputeCommandEncoderRef, a: &Buffer, b: &Buffer, out: &Buffer, n: u32) {
        enc.set_compute_pipeline_state(&self.pso_vec_add);
        enc.set_buffer(0, Some(a), 0);
        enc.set_buffer(1, Some(b), 0);
        enc.set_buffer(2, Some(out), 0);
        enc.set_bytes(3, 4, &n as *const u32 as *const c_void);
        let tg = 256u64;
        let grid = ((n as u64 + tg - 1) / tg) * tg;
        enc.dispatch_threads(MTLSize::new(grid, 1, 1), MTLSize::new(tg, 1, 1));
    }

    pub fn encode_conv1d_silu(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        state: &Buffer,
        conv_w: &Buffer,
        out: &Buffer,
        c: u32,
    ) {
        enc.set_compute_pipeline_state(&self.pso_conv1d);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(state), 0);
        enc.set_buffer(2, Some(conv_w), 0);
        enc.set_buffer(3, Some(out), 0);
        enc.set_bytes(4, 4, &c as *const u32 as *const c_void);
        let tg = 256u64;
        let grid = ((c as u64 + tg - 1) / tg) * tg;
        enc.dispatch_threads(MTLSize::new(grid, 1, 1), MTLSize::new(tg, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gated_delta(
        &self,
        enc: &ComputeCommandEncoderRef,
        qkv: &Buffer,
        z: &Buffer,
        a_proj: &Buffer,
        b_proj: &Buffer,
        a_log: &Buffer,
        dt_bias: &Buffer,
        norm_w: &Buffer,
        state: &Buffer,
        out: &Buffer,
        eps: f32,
    ) {
        enc.set_compute_pipeline_state(&self.pso_gated_delta);
        enc.set_buffer(0, Some(qkv), 0);
        enc.set_buffer(1, Some(z), 0);
        enc.set_buffer(2, Some(a_proj), 0);
        enc.set_buffer(3, Some(b_proj), 0);
        enc.set_buffer(4, Some(a_log), 0);
        enc.set_buffer(5, Some(dt_bias), 0);
        enc.set_buffer(6, Some(norm_w), 0);
        enc.set_buffer(7, Some(state), 0);
        enc.set_buffer(8, Some(out), 0);
        enc.set_bytes(9, 4, &eps as *const f32 as *const c_void);
        enc.dispatch_thread_groups(MTLSize::new(16, 1, 1), MTLSize::new(128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_attn_prep(
        &self,
        enc: &ComputeCommandEncoderRef,
        q_and_gate: &Buffer,
        k_in: &Buffer,
        v_in: &Buffer,
        q_norm_w: &Buffer,
        k_norm_w: &Buffer,
        q_out: &Buffer,
        gate_out: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        pos: u32,
        max_seq: u32,
        eps: f32,
    ) {
        enc.set_compute_pipeline_state(&self.pso_attn_prep);
        enc.set_buffer(0, Some(q_and_gate), 0);
        enc.set_buffer(1, Some(k_in), 0);
        enc.set_buffer(2, Some(v_in), 0);
        enc.set_buffer(3, Some(q_norm_w), 0);
        enc.set_buffer(4, Some(k_norm_w), 0);
        enc.set_buffer(5, Some(q_out), 0);
        enc.set_buffer(6, Some(gate_out), 0);
        enc.set_buffer(7, Some(k_cache), 0);
        enc.set_buffer(8, Some(v_cache), 0);
        enc.set_bytes(9, 4, &pos as *const u32 as *const c_void);
        enc.set_bytes(10, 4, &max_seq as *const u32 as *const c_void);
        enc.set_bytes(11, 4, &eps as *const f32 as *const c_void);
        enc.dispatch_thread_groups(MTLSize::new(10, 1, 1), MTLSize::new(256, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_attn_decode(
        &self,
        enc: &ComputeCommandEncoderRef,
        q: &Buffer,
        gate: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        out: &Buffer,
        seq_len: u32,
        max_seq: u32,
    ) {
        enc.set_compute_pipeline_state(&self.pso_attn_decode);
        enc.set_buffer(0, Some(q), 0);
        enc.set_buffer(1, Some(gate), 0);
        enc.set_buffer(2, Some(k_cache), 0);
        enc.set_buffer(3, Some(v_cache), 0);
        enc.set_buffer(4, Some(out), 0);
        enc.set_bytes(5, 4, &seq_len as *const u32 as *const c_void);
        enc.set_bytes(6, 4, &max_seq as *const u32 as *const c_void);
        enc.dispatch_thread_groups(MTLSize::new(8, 1, 1), MTLSize::new(256, 1, 1));
    }

    pub fn encode_argmax(&self, enc: &ComputeCommandEncoderRef, logits: &Buffer, out_idx: &Buffer, n: u32) {
        enc.set_compute_pipeline_state(&self.pso_argmax);
        enc.set_buffer(0, Some(logits), 0);
        enc.set_buffer(1, Some(out_idx), 0);
        enc.set_bytes(2, 4, &n as *const u32 as *const c_void);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    }

    pub fn encode_rmsnorm(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        n: u32,
        eps: f32,
        add_one: bool,
    ) {
        if add_one {
            self.encode_rmsnorm_qwen(enc, x, w, y, n, eps);
            return;
        }
        enc.set_compute_pipeline_state(&self.pso_rmsnorm);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(w), 0);
        enc.set_buffer(2, Some(y), 0);
        enc.set_bytes(3, 4, &n as *const u32 as *const c_void);
        enc.set_bytes(4, 4, &eps as *const f32 as *const c_void);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    }

    pub fn encode_vec_add_inplace(&self, enc: &ComputeCommandEncoderRef, y: &Buffer, bias: &Buffer, n: u32) {
        enc.set_compute_pipeline_state(&self.pso_vec_add_inplace);
        enc.set_buffer(0, Some(y), 0);
        enc.set_buffer(1, Some(bias), 0);
        enc.set_bytes(2, 4, &n as *const u32 as *const c_void);
        let tg = 256u64;
        let grid = ((n as u64 + tg - 1) / tg) * tg;
        enc.dispatch_threads(MTLSize::new(grid, 1, 1), MTLSize::new(tg, 1, 1));
    }

    pub fn encode_rmsnorm_heads_inplace(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        w: &Buffer,
        num_heads: u32,
        head_dim: u32,
        eps: f32,
        add_one: bool,
    ) {
        let add_u32: u32 = if add_one { 1 } else { 0 };
        let tg = (((head_dim + 31) / 32) * 32).max(32) as u64;
        enc.set_compute_pipeline_state(&self.pso_rmsnorm_heads);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(w), 0);
        enc.set_bytes(2, 4, &head_dim as *const u32 as *const c_void);
        enc.set_bytes(3, 4, &eps as *const f32 as *const c_void);
        enc.set_bytes(4, 4, &add_u32 as *const u32 as *const c_void);
        enc.dispatch_thread_groups(MTLSize::new(num_heads as u64, 1, 1), MTLSize::new(tg, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_rope_and_kv_store(
        &self,
        enc: &ComputeCommandEncoderRef,
        q: &Buffer,
        k_in: &Buffer,
        v_in: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        pos: u32,
        max_seq: u32,
        rope_theta: f32,
    ) {
        let tg = (((head_dim + 31) / 32) * 32).max(32) as u64;
        enc.set_compute_pipeline_state(&self.pso_rope_kv);
        enc.set_buffer(0, Some(q), 0);
        enc.set_buffer(1, Some(k_in), 0);
        enc.set_buffer(2, Some(v_in), 0);
        enc.set_buffer(3, Some(k_cache), 0);
        enc.set_buffer(4, Some(v_cache), 0);
        enc.set_bytes(5, 4, &num_q_heads as *const u32 as *const c_void);
        enc.set_bytes(6, 4, &head_dim as *const u32 as *const c_void);
        enc.set_bytes(7, 4, &rotary_dim as *const u32 as *const c_void);
        enc.set_bytes(8, 4, &pos as *const u32 as *const c_void);
        enc.set_bytes(9, 4, &max_seq as *const u32 as *const c_void);
        enc.set_bytes(10, 4, &rope_theta as *const f32 as *const c_void);
        enc.dispatch_thread_groups(
            MTLSize::new((num_q_heads + num_kv_heads) as u64, 1, 1),
            MTLSize::new(tg, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gqa_attn_decode(
        &self,
        enc: &ComputeCommandEncoderRef,
        q: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        out: &Buffer,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        seq_len: u32,
        max_seq: u32,
    ) {
        let tg = (((head_dim + 31) / 32) * 32).max(32) as u64;
        enc.set_compute_pipeline_state(&self.pso_gqa_attn);
        enc.set_buffer(0, Some(q), 0);
        enc.set_buffer(1, Some(k_cache), 0);
        enc.set_buffer(2, Some(v_cache), 0);
        enc.set_buffer(3, Some(out), 0);
        enc.set_bytes(4, 4, &num_q_heads as *const u32 as *const c_void);
        enc.set_bytes(5, 4, &num_kv_heads as *const u32 as *const c_void);
        enc.set_bytes(6, 4, &head_dim as *const u32 as *const c_void);
        enc.set_bytes(7, 4, &seq_len as *const u32 as *const c_void);
        enc.set_bytes(8, 4, &max_seq as *const u32 as *const c_void);
        enc.dispatch_thread_groups(MTLSize::new(num_q_heads as u64, 1, 1), MTLSize::new(tg, 1, 1));
    }

    pub fn bench_batched_gemv(&self, w: &GpuWeight, buf_x: &Buffer, buf_y: &Buffer, iters: usize) -> f64 {
        // Warmup
        {
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for _ in 0..5 {
                self.encode_gemv(enc, w, buf_x, buf_y);
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        }
        let cb = self.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        for _ in 0..iters {
            self.encode_gemv(enc, w, buf_x, buf_y);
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
        let m_u32 = t.m as u32;
        let k_u32 = t.k as u32;

        let cb = self.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.pso_decomp_huff);
        for (i, (b, off)) in bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), *off);
        }
        enc.set_buffer(5, Some(&out_buf), 0);
        enc.set_bytes(6, 4, &m_u32 as *const u32 as *const c_void);
        enc.set_bytes(7, 4, &k_u32 as *const u32 as *const c_void);

        let simds = 4u64;
        let num_tgs = (t.m as u64 + simds - 1) / simds;
        enc.dispatch_thread_groups(MTLSize::new(num_tgs, 1, 1), MTLSize::new(simds * 32, 1, 1));
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let ptr = out_buf.contents() as *const u16;
        unsafe { std::slice::from_raw_parts(ptr, t.m * t.k).to_vec() }
    }
}
