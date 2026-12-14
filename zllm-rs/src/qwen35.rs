//! Track 4A: Complete Zero-Python Native Rust + Metal Qwen3.5-2B Inference Engine!
//!
//! Runs ALL 24 hybrid layers (18 Gated DeltaNet + 6 Full GQA Attention) + tied `embed_tokens`/`lm_head`
//! inside a SINGLE Apple Silicon Metal Command Buffer per token, with weights stored losslessly
//! compressed (`lut4` -25% VRAM or `huffman` -32% VRAM) or uncompressed (`bf16`) directly in VRAM!

use std::path::Path;
use std::time::Instant;
use metal::Buffer;

use crate::cache::ZllmCacheReader;
use crate::codecs::{decode_lut4_cpu, encode_huffman, encode_lut4};
use crate::loader::SafetensorsLoader;
use crate::metal_runtime::{Codec, GpuWeight, MetalRuntime};

const NUM_LAYERS: usize = 24;
const HIDDEN: usize = 2048;
const INTERMEDIATE: usize = 6144;
const VOCAB_SIZE: usize = 248320;
const EPS: f32 = 1e-6;

enum LayerMixer {
    LinearAttn {
        in_proj_qkv: GpuWeight,
        in_proj_z: GpuWeight,
        in_proj_a: GpuWeight,
        in_proj_b: GpuWeight,
        out_proj: GpuWeight,
        conv1d_w: Buffer,  // [6144 * 4] f32
        a_log: Buffer,     // [16] f32
        dt_bias: Buffer,   // [16] f32
        norm_w: Buffer,    // [128] f32
        conv_state: Buffer,  // [6144 * 4] f32
        delta_state: Buffer, // [16 * 128 * 128] f32
    },
    FullAttn {
        q_proj: GpuWeight,
        k_proj: GpuWeight,
        v_proj: GpuWeight,
        o_proj: GpuWeight,
        q_norm_w: Buffer, // [256] f32
        k_norm_w: Buffer, // [256] f32
        k_cache: Buffer,  // [2 * max_seq * 256] f32
        v_cache: Buffer,  // [2 * max_seq * 256] f32
    },
}

struct Qwen35Layer {
    input_norm: Buffer,
    post_norm: Buffer,
    mixer: LayerMixer,
    gate_proj: GpuWeight,
    up_proj: GpuWeight,
    down_proj: GpuWeight,
}

pub struct Qwen35Engine {
    pub rt: MetalRuntime,
    #[allow(dead_code)]
    pub codec: Codec,
    pub max_seq: usize,
    pub total_orig_bytes: usize,
    pub total_vram_bytes: usize,
    pub load_time_s: f64,
    #[allow(dead_code)]
    _cache_guard: Option<ZllmCacheReader>,
    embed_tokens: GpuWeight,
    final_norm: Buffer,
    layers: Vec<Qwen35Layer>,
    // Reusable scratch buffers in Metal VRAM (zero allocation per token!)
    b_h: Buffer,
    b_h_norm: Buffer,
    b_qkv: Buffer,      // [6144]
    b_qkv_conv: Buffer, // [6144]
    b_z: Buffer,        // [2048]
    b_a: Buffer,        // [16]
    b_b: Buffer,        // [16]
    b_attn_out: Buffer, // [2048]
    b_q_and_g: Buffer,  // [4096]
    b_q: Buffer,        // [2048]
    b_gate_a: Buffer,   // [2048]
    b_k: Buffer,        // [512]
    b_v: Buffer,        // [512]
    b_proj_out: Buffer, // [2048]
    b_mlp_gate: Buffer, // [6144]
    b_mlp_up: Buffer,   // [6144]
    b_mlp_mid: Buffer,  // [6144]
    b_logits: Buffer,   // [248320]
    b_argmax: Buffer,   // [1] u32
}

fn load_weight(
    rt: &MetalRuntime,
    loader: Option<&SafetensorsLoader>,
    cache: Option<(&ZllmCacheReader, &Buffer)>,
    name: &str,
    codec: Codec,
    verify: bool,
) -> GpuWeight {
    // TRUE ZERO-COPY fast path: sub-slice offsets into ONE page-aligned no_copy Metal buffer!
    if let Some((c, shared_buf)) = cache {
        if let Some(meta) = c.header.tensors.get(name) {
            let bufs: Vec<(Buffer, u64)> = meta
                .slices
                .iter()
                .map(|s| (shared_buf.clone(), s.offset as u64))
                .collect();
            let c_enum = match meta.codec.as_str() {
                "lut4" => Codec::Lut4,
                "huffman" => Codec::Huffman,
                _ => Codec::Bf16,
            };
            return GpuWeight {
                m: meta.m,
                k: meta.k,
                codec: c_enum,
                bufs,
                orig_bytes: meta.original_bytes,
                vram_bytes: meta.compressed_bytes,
            };
        }
    }

    let ldr = loader.expect("Missing tensor in .zllm cache and no .safetensors directory provided");
    let (_, _, meta) = &ldr.index[name];
    let (m, k) = (meta.shape[0], meta.shape[1]);
    let w = ldr.read_bf16_slice(name);
    let orig_bytes = m * k * 2;

    match codec {
        Codec::Bf16 => GpuWeight {
            m,
            k,
            codec: Codec::Bf16,
            bufs: vec![(rt.make_buffer(w), 0)],
            orig_bytes,
            vram_bytes: orig_bytes,
        },
        Codec::Lut4 => {
            let t = encode_lut4(w, m, k);
            if verify {
                assert_eq!(w, decode_lut4_cpu(&t).as_slice(), "LUT4 verify failed on {name}");
            }
            let vram_bytes = t.compressed_bytes();
            let bufs = rt.upload_lut4(&t);
            GpuWeight {
                m,
                k,
                codec: Codec::Lut4,
                bufs,
                orig_bytes,
                vram_bytes,
            }
        }
        Codec::Huffman => {
            let t = encode_huffman(w, m, k);
            if verify {
                assert_eq!(w, rt.decompress_huffman_gpu(&t).as_slice(), "Huffman verify failed on {name}");
            }
            let vram_bytes = t.compressed_bytes();
            let bufs = rt.upload_huffman(&t);
            GpuWeight {
                m,
                k,
                codec: Codec::Huffman,
                bufs,
                orig_bytes,
                vram_bytes,
            }
        }
    }
}

impl Qwen35Engine {
    pub fn load<P: AsRef<Path>>(
        model_path: P,
        cache_path: Option<&Path>,
        codec: Codec,
        max_seq: usize,
        verify: bool,
    ) -> Result<(Self, Option<Vec<u8>>), String> {
        let t0 = Instant::now();
        let rt = MetalRuntime::new()?;

        // Auto-detect if user passed a standalone .zllm file directly!
        let p = model_path.as_ref();
        let is_standalone_zllm = p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("zllm");
        let effective_cache_path = if is_standalone_zllm { Some(p) } else { cache_path };

        let loader = if is_standalone_zllm {
            None
        } else {
            Some(SafetensorsLoader::open(p)?)
        };

        let cache = match effective_cache_path {
            Some(cp) => {
                let reader = ZllmCacheReader::open(cp)?;
                let (ptr, len) = reader.payload_ptr_and_len();
                let shared_buf = rt.make_no_copy_buffer(ptr, len);
                Some((reader, shared_buf))
            }
            None => None,
        };

        // Auto-detect codec from .zllm header if present
        let effective_codec = if let Some((ref r, _)) = cache {
            match r.header.codec.as_str() {
                "lut4" => Codec::Lut4,
                "huffman" => Codec::Huffman,
                _ => codec,
            }
        } else {
            codec
        };

        let embedded_tok_bytes = cache.as_ref().and_then(|(r, _)| {
            r.header.tokenizer_slice.as_ref().map(|s| r.slice_bytes(s).to_vec())
        });

        let mut total_orig = 0usize;
        let mut total_vram = 0usize;
        let cache_ref = cache.as_ref().map(|(r, b)| (r, b));
        let mut load_w = |name: &str| -> GpuWeight {
            let gw = load_weight(&rt, loader.as_ref(), cache_ref, name, effective_codec, verify);
            total_orig += gw.orig_bytes;
            total_vram += gw.vram_bytes;
            gw
        };
        let load_f32 = |name: &str| -> Buffer {
            if let Some((c, _)) = cache_ref {
                if c.header.f32_tensors.contains_key(name) {
                    return rt.make_buffer(&c.read_f32_vec(name));
                }
            }
            rt.make_buffer(&loader.as_ref().unwrap().read_f32_vec(name))
        };

        let embed_tokens = load_w("model.language_model.embed_tokens.weight");
        let final_norm = load_f32("model.language_model.norm.weight");

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            let pfx = format!("model.language_model.layers.{i}");
            let input_norm = load_f32(&format!("{pfx}.input_layernorm.weight"));
            let post_norm = load_f32(&format!("{pfx}.post_attention_layernorm.weight"));

            let mixer = if (i + 1) % 4 == 0 {
                LayerMixer::FullAttn {
                    q_proj: load_w(&format!("{pfx}.self_attn.q_proj.weight")),
                    k_proj: load_w(&format!("{pfx}.self_attn.k_proj.weight")),
                    v_proj: load_w(&format!("{pfx}.self_attn.v_proj.weight")),
                    o_proj: load_w(&format!("{pfx}.self_attn.o_proj.weight")),
                    q_norm_w: load_f32(&format!("{pfx}.self_attn.q_norm.weight")),
                    k_norm_w: load_f32(&format!("{pfx}.self_attn.k_norm.weight")),
                    k_cache: rt.make_empty_buffer(2 * max_seq * 256 * 4),
                    v_cache: rt.make_empty_buffer(2 * max_seq * 256 * 4),
                }
            } else {
                LayerMixer::LinearAttn {
                    in_proj_qkv: load_w(&format!("{pfx}.linear_attn.in_proj_qkv.weight")),
                    in_proj_z: load_w(&format!("{pfx}.linear_attn.in_proj_z.weight")),
                    in_proj_a: load_w(&format!("{pfx}.linear_attn.in_proj_a.weight")),
                    in_proj_b: load_w(&format!("{pfx}.linear_attn.in_proj_b.weight")),
                    out_proj: load_w(&format!("{pfx}.linear_attn.out_proj.weight")),
                    conv1d_w: load_f32(&format!("{pfx}.linear_attn.conv1d.weight")),
                    a_log: load_f32(&format!("{pfx}.linear_attn.A_log")),
                    dt_bias: load_f32(&format!("{pfx}.linear_attn.dt_bias")),
                    norm_w: load_f32(&format!("{pfx}.linear_attn.norm.weight")),
                    conv_state: rt.make_empty_buffer(INTERMEDIATE * 4 * 4),
                    delta_state: rt.make_empty_buffer(16 * 128 * 128 * 4),
                }
            };

            let gate_proj = load_w(&format!("{pfx}.mlp.gate_proj.weight"));
            let up_proj = load_w(&format!("{pfx}.mlp.up_proj.weight"));
            let down_proj = load_w(&format!("{pfx}.mlp.down_proj.weight"));

            layers.push(Qwen35Layer {
                input_norm,
                post_norm,
                mixer,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        let load_time_s = t0.elapsed().as_secs_f64();
        let b_h = rt.make_empty_buffer(HIDDEN * 4);
        let b_h_norm = rt.make_empty_buffer(HIDDEN * 4);
        let b_qkv = rt.make_empty_buffer(INTERMEDIATE * 4);
        let b_qkv_conv = rt.make_empty_buffer(INTERMEDIATE * 4);
        let b_z = rt.make_empty_buffer(HIDDEN * 4);
        let b_a = rt.make_empty_buffer(16 * 4);
        let b_b = rt.make_empty_buffer(16 * 4);
        let b_attn_out = rt.make_empty_buffer(HIDDEN * 4);
        let b_q_and_g = rt.make_empty_buffer(4096 * 4);
        let b_q = rt.make_empty_buffer(HIDDEN * 4);
        let b_gate_a = rt.make_empty_buffer(HIDDEN * 4);
        let b_k = rt.make_empty_buffer(512 * 4);
        let b_v = rt.make_empty_buffer(512 * 4);
        let b_proj_out = rt.make_empty_buffer(HIDDEN * 4);
        let b_mlp_gate = rt.make_empty_buffer(INTERMEDIATE * 4);
        let b_mlp_up = rt.make_empty_buffer(INTERMEDIATE * 4);
        let b_mlp_mid = rt.make_empty_buffer(INTERMEDIATE * 4);
        let b_logits = rt.make_empty_buffer(VOCAB_SIZE * 4);
        let b_argmax = rt.make_empty_buffer(4);

        Ok((
            Self {
                rt,
                codec: effective_codec,
                max_seq,
                total_orig_bytes: total_orig,
                total_vram_bytes: total_vram,
                load_time_s,
                _cache_guard: cache.map(|(r, _)| r),
                embed_tokens,
                final_norm,
                layers,
                b_h,
                b_h_norm,
                b_qkv,
                b_qkv_conv,
                b_z,
                b_a,
                b_b,
                b_attn_out,
                b_q_and_g,
                b_q,
                b_gate_a,
                b_k,
                b_v,
                b_proj_out,
                b_mlp_gate,
                b_mlp_up,
                b_mlp_mid,
                b_logits,
                b_argmax,
            },
            embedded_tok_bytes,
        ))
    }

    /// Execute ONE full token forward pass across all 24 layers inside a SINGLE Metal Command Buffer!
    /// All 24 hybrid layers (18 Gated DeltaNet + 6 Full GQA Attention) + tied lm_head + argmax run on GPU.
    pub fn step(&self, token_id: u32, pos: usize, compute_logits: bool) -> u32 {
        let cb = self.rt.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();

        // 1. Embedding lookup (directly from compressed VRAM!)
        self.rt.encode_embed(enc, &self.embed_tokens, token_id, &self.b_h);

        // 2. All 24 Decoder Layers on GPU
        for layer in &self.layers {
            self.rt.encode_rmsnorm_qwen(enc, &self.b_h, &layer.input_norm, &self.b_h_norm, HIDDEN as u32, EPS);

            match &layer.mixer {
                LayerMixer::LinearAttn {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_a,
                    in_proj_b,
                    out_proj,
                    conv1d_w,
                    a_log,
                    dt_bias,
                    norm_w,
                    conv_state,
                    delta_state,
                } => {
                    self.rt.encode_gemv(enc, in_proj_qkv, &self.b_h_norm, &self.b_qkv);
                    self.rt.encode_gemv(enc, in_proj_z, &self.b_h_norm, &self.b_z);
                    self.rt.encode_gemv(enc, in_proj_a, &self.b_h_norm, &self.b_a);
                    self.rt.encode_gemv(enc, in_proj_b, &self.b_h_norm, &self.b_b);
                    self.rt.encode_conv1d_silu(enc, &self.b_qkv, conv_state, conv1d_w, &self.b_qkv_conv, INTERMEDIATE as u32);
                    self.rt.encode_gated_delta(
                        enc,
                        &self.b_qkv_conv,
                        &self.b_z,
                        &self.b_a,
                        &self.b_b,
                        a_log,
                        dt_bias,
                        norm_w,
                        delta_state,
                        &self.b_attn_out,
                        EPS,
                    );
                    self.rt.encode_gemv(enc, out_proj, &self.b_attn_out, &self.b_proj_out);
                }
                LayerMixer::FullAttn {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm_w,
                    k_norm_w,
                    k_cache,
                    v_cache,
                } => {
                    self.rt.encode_gemv(enc, q_proj, &self.b_h_norm, &self.b_q_and_g);
                    self.rt.encode_gemv(enc, k_proj, &self.b_h_norm, &self.b_k);
                    self.rt.encode_gemv(enc, v_proj, &self.b_h_norm, &self.b_v);
                    self.rt.encode_attn_prep(
                        enc,
                        &self.b_q_and_g,
                        &self.b_k,
                        &self.b_v,
                        q_norm_w,
                        k_norm_w,
                        &self.b_q,
                        &self.b_gate_a,
                        k_cache,
                        v_cache,
                        pos as u32,
                        self.max_seq as u32,
                        EPS,
                    );
                    self.rt.encode_attn_decode(
                        enc,
                        &self.b_q,
                        &self.b_gate_a,
                        k_cache,
                        v_cache,
                        &self.b_attn_out,
                        (pos + 1) as u32,
                        self.max_seq as u32,
                    );
                    self.rt.encode_gemv(enc, o_proj, &self.b_attn_out, &self.b_proj_out);
                }
            }

            // Residual 1: h = h + mixer_out
            self.rt.encode_vec_add(enc, &self.b_h, &self.b_proj_out, &self.b_h, HIDDEN as u32);

            // MLP (SwiGLU)
            self.rt.encode_rmsnorm_qwen(enc, &self.b_h, &layer.post_norm, &self.b_h_norm, HIDDEN as u32, EPS);
            self.rt.encode_gemv(enc, &layer.gate_proj, &self.b_h_norm, &self.b_mlp_gate);
            self.rt.encode_gemv(enc, &layer.up_proj, &self.b_h_norm, &self.b_mlp_up);
            self.rt.encode_silu_mul(enc, &self.b_mlp_gate, &self.b_mlp_up, &self.b_mlp_mid, INTERMEDIATE as u32);
            self.rt.encode_gemv(enc, &layer.down_proj, &self.b_mlp_mid, &self.b_proj_out);

            // Residual 2: h = h + mlp_out
            self.rt.encode_vec_add(enc, &self.b_h, &self.b_proj_out, &self.b_h, HIDDEN as u32);
        }

        if compute_logits {
            self.rt.encode_rmsnorm_qwen(enc, &self.b_h, &self.final_norm, &self.b_h_norm, HIDDEN as u32, EPS);
            self.rt.encode_gemv(enc, &self.embed_tokens, &self.b_h_norm, &self.b_logits);
            self.rt.encode_argmax(enc, &self.b_logits, &self.b_argmax, VOCAB_SIZE as u32);
        }

        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        if compute_logits {
            unsafe { *(self.b_argmax.contents() as *const u32) }
        } else {
            0
        }
    }

    pub fn last_logits(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.b_logits.contents() as *const f32, VOCAB_SIZE) }
    }
}
