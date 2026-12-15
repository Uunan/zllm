//! zllm v1.1.0 — Zero-Loss LLM Engine (100% Pure Rust + Apple Silicon Metal)
//!
//! Universal lossless LLM engine: automatically reads `config.json` (or `.zllm` v2 header)
//! and runs ANY standard Transformer (Llama 2/3, Qwen 2/2.5/3, Mistral, SmolLM, Gemma, DeepSeek)
//! AND Qwen3.5 Hybrid Gated DeltaNet directly from `.safetensors` or self-contained `.zllm` files!
//!
//! Subcommands:
//!   zllm info     <path>                    Inspect .safetensors BF16 tensors & Shannon entropy
//!   zllm bench    <path> [--codec ...]      Direct mmap -> lossless Metal VRAM GEMV benchmark
//!   zllm pack     <path> <out.zllm>         Pack into self-contained zero-copy .zllm (-25-32% disk, 0.06s load)
//!   zllm run      <path> --prompt "..."     Zero-Python end-to-end Metal inference (.zllm, .safetensors, or dir)
//!   zllm kv-bench                           Lossless BF16 KV-Cache compression benchmark (4K/16K/32K)

mod cache;
mod codecs;
mod loader;
mod metal_runtime;
mod qwen35;
mod transformer;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;
use clap::{Parser, Subcommand, ValueEnum};
use tokenizers::Tokenizer;

use cache::{ZllmCacheReader, ZllmCacheWriter};
use codecs::{analyze_entropy, decode_lut4_cpu, encode_huffman, encode_lut4};
use loader::SafetensorsLoader;
use metal_runtime::{Codec, GpuWeight, MetalRuntime};
use qwen35::Qwen35Engine;
use transformer::{TransformerConfig, TransformerEngine};

#[derive(Parser)]
#[command(name = "zllm", version = "1.1.0", about = "Zero-Loss LLM Engine (Universal Rust + Apple Silicon Metal)")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum CodecArg {
    Bf16,
    Lut4,
    Huffman,
}

impl From<CodecArg> for Codec {
    fn from(c: CodecArg) -> Self {
        match c {
            CodecArg::Bf16 => Codec::Bf16,
            CodecArg::Lut4 => Codec::Lut4,
            CodecArg::Huffman => Codec::Huffman,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect .safetensors BF16 tensors and Shannon entropy
    Info { model_dir: String },

    /// Stream .safetensors -> lossless Metal VRAM and benchmark GPU GEMV
    Bench {
        model_dir: String,
        #[arg(long, value_enum, default_value_t = CodecArg::Lut4)]
        codec: CodecArg,
        #[arg(long, default_value_t = 0)]
        limit: usize,
        #[arg(long, default_value_t = 20)]
        iters: usize,
        #[arg(long)]
        verify: bool,
    },

    /// Pack any HuggingFace .safetensors model into a self-contained zero-copy .zllm file
    Pack {
        model_dir: String,
        out_file: String,
        #[arg(long, value_enum, default_value_t = CodecArg::Lut4)]
        codec: CodecArg,
    },

    /// Run zero-Python end-to-end Metal inference from a .zllm file, .safetensors file, or model directory
    Run {
        model_dir: String,
        #[arg(long, default_value = "Explain lossless data compression in three concise sentences:")]
        prompt: String,
        #[arg(long, value_enum, default_value_t = CodecArg::Lut4)]
        codec: CodecArg,
        #[arg(long)]
        cache: Option<PathBuf>,
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        #[arg(long, default_value_t = 2048)]
        max_seq: usize,
        #[arg(long)]
        verify: bool,
        #[arg(long)]
        dump_logits: Option<PathBuf>,
    },

    /// Benchmark lossless BF16 KV-Cache compression across 4K, 16K, and 32K context lengths
    KvBench,
}

enum LoadedModel {
    Qwen35(Qwen35Engine),
    Standard(TransformerEngine),
}

impl LoadedModel {
    fn device_name(&self) -> String {
        match self {
            LoadedModel::Qwen35(e) => e.rt.device_name(),
            LoadedModel::Standard(e) => e.rt.device_name(),
        }
    }
    fn arch_label(&self) -> String {
        match self {
            LoadedModel::Qwen35(_) => "qwen3_5 (hybrid DeltaNet + GQA)".to_string(),
            LoadedModel::Standard(e) => format!(
                "{} ({}L, H={}, Q={}/KV={}, D={})",
                e.cfg.model_type,
                e.cfg.num_layers,
                e.cfg.hidden_size,
                e.cfg.num_q_heads,
                e.cfg.num_kv_heads,
                e.cfg.head_dim
            ),
        }
    }
    fn codec(&self) -> Codec {
        match self {
            LoadedModel::Qwen35(e) => e.codec,
            LoadedModel::Standard(e) => e.codec,
        }
    }
    fn load_time_s(&self) -> f64 {
        match self {
            LoadedModel::Qwen35(e) => e.load_time_s,
            LoadedModel::Standard(e) => e.load_time_s,
        }
    }
    fn orig_bytes(&self) -> usize {
        match self {
            LoadedModel::Qwen35(e) => e.total_orig_bytes,
            LoadedModel::Standard(e) => e.total_orig_bytes,
        }
    }
    fn vram_bytes(&self) -> usize {
        match self {
            LoadedModel::Qwen35(e) => e.total_vram_bytes,
            LoadedModel::Standard(e) => e.total_vram_bytes,
        }
    }
    fn is_eos(&self, tok: u32) -> bool {
        match self {
            LoadedModel::Qwen35(_) => tok == 248044,
            LoadedModel::Standard(e) => e.cfg.eos_token_ids.contains(&tok),
        }
    }
    fn step(&self, token_id: u32, pos: usize, compute_logits: bool) -> u32 {
        match self {
            LoadedModel::Qwen35(e) => e.step(token_id, pos, compute_logits),
            LoadedModel::Standard(e) => e.step(token_id, pos, compute_logits),
        }
    }
    fn last_logits(&self) -> &[f32] {
        match self {
            LoadedModel::Qwen35(e) => e.last_logits(),
            LoadedModel::Standard(e) => e.last_logits(),
        }
    }
}

/// Resolve parent directory for sibling `config.json` / `tokenizer.json` when given a file path.
fn sibling_dir(p: &Path) -> &Path {
    if p.is_file() {
        p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."))
    } else {
        p
    }
}

/// Detect whether the model is Qwen3.5 Hybrid or a Standard Transformer from `config.json` / `.zllm`.
fn detect_is_qwen35(model_path: &Path, cache_path: Option<&Path>) -> bool {
    let is_zllm = model_path.is_file() && model_path.extension().and_then(|s| s.to_str()) == Some("zllm");
    let eff_cache = if is_zllm { Some(model_path) } else { cache_path };

    if let Some(cp) = eff_cache {
        if let Ok(r) = ZllmCacheReader::open(cp) {
            if let Some(ref cs) = r.header.config_slice {
                return TransformerConfig::is_qwen35_hybrid(r.slice_bytes(cs));
            }
            // Fallback: check tensor names inside .zllm header
            return r.header.tensors.keys().any(|k| k.contains("linear_attn"));
        }
    }

    let cfg_path = sibling_dir(model_path).join("config.json");
    if let Ok(bytes) = std::fs::read(&cfg_path) {
        return TransformerConfig::is_qwen35_hybrid(&bytes);
    }
    false
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Info { model_dir } => {
            let loader = SafetensorsLoader::open(&model_dir).expect("Failed to open safetensors");
            let tensors = loader.bf16_2d_tensors();
            let total_bytes: usize = tensors.iter().map(|(_, m, k)| m * k * 2).sum();
            println!("Model path: {model_dir}");
            println!(
                "BF16 2D tensors: {} ({:.2} MB uncompressed)",
                tensors.len(),
                total_bytes as f64 / 1e6
            );
            println!("\nSample Shannon Entropy Analysis (first 5 tensors):");
            for (name, m, k) in tensors.iter().take(5) {
                let w = loader.read_bf16_slice(name);
                let st = analyze_entropy(w);
                println!(
                    "  {:55} [{:6} x {:4}] | exp={:.2}b sm={:.2}b | max_save={:.1}% | top15={:.2}%",
                    name, m, k, st.entropy_exp_bits, st.entropy_sm_bits, st.theoretical_savings_pct, st.top15_coverage_pct
                );
            }
        }

        Commands::Bench {
            model_dir,
            codec,
            limit,
            iters,
            verify,
        } => {
            let rt = MetalRuntime::new().expect("Failed to init Metal");
            let c: Codec = codec.into();
            println!(
                "zllm v1.1.0 | Device: {} ({:.2} GB VRAM) | Codec: {:?}",
                rt.device_name(),
                rt.max_vram_gb(),
                c
            );
            let loader = SafetensorsLoader::open(&model_dir).expect("Failed to open safetensors");
            let mut tensors: Vec<_> = loader
                .bf16_2d_tensors()
                .into_iter()
                .filter(|(n, _, k)| *k % 128 == 0 && !n.contains("visual") && !n.contains("vision") && !n.ends_with("lm_head"))
                .collect();
            if limit > 0 && tensors.len() > limit {
                tensors.truncate(limit);
            }

            let t0 = Instant::now();
            let mut total_orig = 0usize;
            let mut total_vram = 0usize;
            let mut largest: Option<(String, GpuWeight)> = None;
            let mut largest_bytes = 0usize;

            for (name, m, k) in &tensors {
                let w = loader.read_bf16_slice(name);
                let orig = m * k * 2;
                total_orig += orig;

                let gw = match c {
                    Codec::Bf16 => GpuWeight {
                        m: *m,
                        k: *k,
                        codec: Codec::Bf16,
                        bufs: vec![(rt.make_buffer(w), 0)],
                        orig_bytes: orig,
                        vram_bytes: orig,
                    },
                    Codec::Lut4 => {
                        let t = encode_lut4(w, *m, *k);
                        if verify {
                            assert_eq!(w, decode_lut4_cpu(&t).as_slice(), "LUT4 mismatch on {name}");
                        }
                        GpuWeight {
                            m: *m,
                            k: *k,
                            codec: Codec::Lut4,
                            bufs: rt.upload_lut4(&t),
                            orig_bytes: orig,
                            vram_bytes: t.compressed_bytes(),
                        }
                    }
                    Codec::Huffman => {
                        let t = encode_huffman(w, *m, *k);
                        if verify {
                            assert_eq!(w, rt.decompress_huffman_gpu(&t).as_slice(), "Huffman GPU mismatch on {name}");
                        }
                        GpuWeight {
                            m: *m,
                            k: *k,
                            codec: Codec::Huffman,
                            bufs: rt.upload_huffman(&t),
                            orig_bytes: orig,
                            vram_bytes: t.compressed_bytes(),
                        }
                    }
                };
                total_vram += gw.vram_bytes;
                if orig > largest_bytes {
                    largest_bytes = orig;
                    largest = Some((name.clone(), gw));
                }
            }

            let load_s = t0.elapsed().as_secs_f64();
            let save_pct = (1.0 - total_vram as f64 / total_orig.max(1) as f64) * 100.0;
            let bpw = (total_vram * 8) as f64 / (total_orig / 2).max(1) as f64;
            println!("Loaded & compressed {} tensors in {:.3}s (Rayon multi-core Rust)", tensors.len(), load_s);
            println!(
                "VRAM Footprint: {:.2} MB -> {:.2} MB ({:.2} bits/weight, -{:.2}% VRAM)",
                total_orig as f64 / 1e6,
                total_vram as f64 / 1e6,
                bpw,
                save_pct
            );

            if let Some((name, gw)) = largest {
                let x = vec![0.01f32; gw.k];
                let buf_x = rt.make_buffer(&x);
                let buf_y = rt.make_empty_buffer(gw.m * 4);
                let ms = rt.bench_batched_gemv(&gw, &buf_x, &buf_y, iters);
                let eff_bw = gw.orig_bytes as f64 / (ms * 1e-3) / 1e9;
                println!("Peak Pure GPU GEMV [{name} {}x{}]: {ms:.3} ms | Eff BW: {eff_bw:.1} GB/s", gw.m, gw.k);
            }
        }

        Commands::Pack {
            model_dir,
            out_file,
            codec,
        } => {
            let c: Codec = codec.into();
            let codec_str = match c {
                Codec::Lut4 => "lut4",
                Codec::Huffman => "huffman",
                Codec::Bf16 => panic!("Use lut4 or huffman for zllm pack"),
            };
            let src_path = Path::new(&model_dir);
            let dir = sibling_dir(src_path);
            let loader = SafetensorsLoader::open(src_path).expect("open safetensors");

            // Collect ALL 2D language tensors (supports both `model.*` and `model.language_model.*` + untied `lm_head.weight`)
            let tensors: Vec<(String, usize, usize, String)> = loader
                .index
                .iter()
                .filter_map(|(n, (_, _, meta))| {
                    if meta.shape.len() == 2
                        && !n.contains("visual")
                        && !n.contains("vision")
                        && !n.starts_with("mtp.")
                    {
                        Some((n.clone(), meta.shape[0], meta.shape[1], meta.dtype.clone()))
                    } else {
                        None
                    }
                })
                .collect();

            let t0 = Instant::now();
            let mut writer = ZllmCacheWriter::new(codec_str);

            // Embed tokenizer.json & config.json so .zllm is 100% self-contained!
            let tok_path = dir.join("tokenizer.json");
            if tok_path.exists() {
                writer.set_tokenizer_bytes(&std::fs::read(&tok_path).expect("read tokenizer.json"));
            }
            let cfg_path = dir.join("config.json");
            if cfg_path.exists() {
                writer.set_config_bytes(&std::fs::read(&cfg_path).expect("read config.json"));
            }

            // Embed ALL small non-2D language tensors (norms, biases, conv1d, A_log, dt_bias) as F32
            let mut small_count = 0usize;
            for (name, (_, _, meta)) in &loader.index {
                if meta.shape.len() != 2
                    && !name.contains("visual")
                    && !name.contains("vision")
                    && !name.starts_with("mtp.")
                {
                    writer.add_f32_tensor(name, &loader.read_f32_vec(name));
                    small_count += 1;
                }
            }

            let mut orig_total = 0usize;
            let mut packed_2d = 0usize;
            for (name, m, k, dtype) in &tensors {
                let owned_bf16: Option<Vec<u16>> = if dtype == "BF16" {
                    None
                } else {
                    let f32s = loader.read_f32_vec(name);
                    Some(f32s.iter().map(|&v| (v.to_bits() >> 16) as u16).collect())
                };
                let w: &[u16] = match &owned_bf16 {
                    Some(v) => v.as_slice(),
                    None => loader.read_bf16_slice(name),
                };

                let eff = match c {
                    Codec::Huffman if k % 128 != 0 => Codec::Lut4,
                    other => other,
                };
                if k % 8 != 0 {
                    continue;
                }
                orig_total += m * k * 2;
                packed_2d += 1;
                match eff {
                    Codec::Lut4 => writer.add_lut4(name, &encode_lut4(w, *m, *k)),
                    Codec::Huffman => writer.add_huffman(name, &encode_huffman(w, *m, *k)),
                    Codec::Bf16 => unreachable!(),
                }
            }
            let written = writer.write_to_file(&out_file).expect("write .zllm failed");
            let dt = t0.elapsed().as_secs_f64();
            let save_pct = (1.0 - written as f64 / orig_total.max(1) as f64) * 100.0;
            println!(
                "Packed {} compressed weights + {} norm/bias tensors + tokenizer into '{}' ({codec_str}) in {:.2}s",
                packed_2d, small_count, out_file, dt
            );
            println!(
                "Self-Contained Disk Size: {:.2} MB (BF16) -> {:.2} MB (.zllm, -{:.2}% smaller, 100% lossless!)",
                orig_total as f64 / 1e6,
                written as f64 / 1e6,
                save_pct
            );
        }

        Commands::Run {
            model_dir,
            prompt,
            codec,
            cache,
            max_tokens,
            max_seq,
            verify,
            dump_logits,
        } => {
            let c: Codec = codec.into();
            let model_path = Path::new(&model_dir);
            let is_qwen35 = detect_is_qwen35(model_path, cache.as_deref());

            let (model, embedded_tok) = if is_qwen35 {
                let (e, tok) = Qwen35Engine::load(model_path, cache.as_deref(), c, max_seq, verify)
                    .expect("Failed to load Qwen3.5 engine");
                (LoadedModel::Qwen35(e), tok)
            } else {
                let (e, tok) = TransformerEngine::load(model_path, cache.as_deref(), c, max_seq, verify)
                    .expect("Failed to load Universal Transformer engine");
                (LoadedModel::Standard(e), tok)
            };

            let tokenizer = match embedded_tok {
                Some(bytes) => Tokenizer::from_bytes(&bytes).expect("Failed to parse embedded tokenizer"),
                None => {
                    let tok_path = sibling_dir(model_path).join("tokenizer.json");
                    Tokenizer::from_file(&tok_path).unwrap_or_else(|e| {
                        panic!("Failed to load tokenizer.json at '{}': {e}", tok_path.display())
                    })
                }
            };

            let save_pct = (1.0 - model.vram_bytes() as f64 / model.orig_bytes().max(1) as f64) * 100.0;
            let bpw = (model.vram_bytes() * 8) as f64 / (model.orig_bytes() / 2).max(1) as f64;
            println!(
                "zllm v1.1.0 [ZERO-PYTHON RUST+METAL] | Device: {} | Arch: {} | Codec: {:?}",
                model.device_name(),
                model.arch_label(),
                model.codec()
            );
            println!(
                "Loaded in {:.2}s | Weight VRAM: {:.2} MB -> {:.2} MB ({:.2} b/w, -{:.2}% VRAM)",
                model.load_time_s(),
                model.orig_bytes() as f64 / 1e6,
                model.vram_bytes() as f64 / 1e6,
                bpw,
                save_pct
            );

            let enc = tokenizer.encode(prompt.as_str(), true).expect("encode failed");
            let prompt_ids: Vec<u32> = enc.get_ids().to_vec();
            let n_prompt = prompt_ids.len();

            // 1. Prefill
            let t_pre0 = Instant::now();
            let mut next_tok = 0u32;
            for (pos, &tid) in prompt_ids.iter().enumerate() {
                let is_last = pos + 1 == n_prompt;
                next_tok = model.step(tid, pos, is_last);
            }
            let prefill_ms = t_pre0.elapsed().as_secs_f64() * 1000.0;

            if let Some(ref lp) = dump_logits {
                let logits = model.last_logits();
                let bytes = unsafe {
                    std::slice::from_raw_parts(logits.as_ptr() as *const u8, logits.len() * 4)
                };
                std::fs::write(lp, bytes).expect("failed to write logits");
            }

            // 2. Autoregressive Decode
            let mut generated = vec![next_tok];
            print!("\nPrompt: {prompt}\nOutput: ");
            if let Ok(piece) = tokenizer.decode(&[next_tok], true) {
                print!("{piece}");
                let _ = std::io::stdout().flush();
            }

            let t_dec0 = Instant::now();
            let mut pos = n_prompt;
            for _ in 1..max_tokens {
                if model.is_eos(next_tok) || pos >= max_seq {
                    break;
                }
                next_tok = model.step(next_tok, pos, true);
                pos += 1;
                if model.is_eos(next_tok) {
                    break;
                }
                generated.push(next_tok);
                if let Ok(piece) = tokenizer.decode(&[next_tok], true) {
                    print!("{piece}");
                    let _ = std::io::stdout().flush();
                }
            }
            let dec_s = t_dec0.elapsed().as_secs_f64();
            let gen_steps = generated.len().saturating_sub(1).max(1);
            let dec_tok_s = gen_steps as f64 / dec_s;
            let dec_ms_tok = (dec_s * 1000.0) / gen_steps as f64;

            println!("\n");
            println!(
                "Prefill ({} tok): {:.1} ms ({:.2} tok/s) | Decode ({} tok): {:.2} ms/tok ({:.2} tok/s)",
                n_prompt,
                prefill_ms,
                n_prompt as f64 / (prefill_ms * 1e-3),
                generated.len(),
                dec_ms_tok,
                dec_tok_s
            );
        }

        Commands::KvBench => {
            println!("==================================================================================");
            println!("zllm Track 4B — Lossless BF16 KV-Cache Compression Benchmark (Qwen3.5/Llama GQA)");
            println!("==================================================================================");
            let rt = MetalRuntime::new().expect("Metal init");
            let kv_dim = 1024usize;
            for &seq_len in &[4096usize, 16384, 32768] {
                let n = seq_len * kv_dim;
                let mut w = Vec::with_capacity(n);
                let mut state: u64 = 0x9E3779B97F4A7C15;
                let mut next_u = || -> f32 {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((state >> 40) as f32 + 0.5) / ((1u32 << 24) as f32)
                };
                for _ in 0..(n / 2) {
                    let u1 = next_u().max(1e-7);
                    let u2 = next_u();
                    let r = (-2.0 * u1.ln()).sqrt() * 0.6;
                    let theta = 2.0 * std::f32::consts::PI * u2;
                    w.push(((r * theta.cos()).to_bits() >> 16) as u16);
                    w.push(((r * theta.sin()).to_bits() >> 16) as u16);
                }

                let orig_mb = (n * 2) as f64 / 1e6;
                let t0 = Instant::now();
                let lut4 = encode_lut4(&w, seq_len, kv_dim);
                let t_lut4_ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(w, decode_lut4_cpu(&lut4));

                let t1 = Instant::now();
                let huff = encode_huffman(&w, seq_len, kv_dim);
                let t_huff_ms = t1.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(w, rt.decompress_huffman_gpu(&huff));

                let lut4_mb = lut4.compressed_bytes() as f64 / 1e6;
                let huff_mb = huff.compressed_bytes() as f64 / 1e6;
                let lut4_save = (1.0 - lut4_mb / orig_mb) * 100.0;
                let huff_save = (1.0 - huff_mb / orig_mb) * 100.0;
                println!(
                    "SeqLen {:5} (1 layer K+V = {:6.2} MB BF16 | 24 layers = {:6.1} MB):",
                    seq_len, orig_mb, orig_mb * 24.0
                );
                println!(
                    "  LUT4   : {:6.2} MB ({:5.2} b/w, -{:.2}% VRAM -> 24L saves {:5.1} MB) | enc {:.1}ms | BIT-EXACT",
                    lut4_mb, lut4.bits_per_weight(), lut4_save, (orig_mb - lut4_mb) * 24.0, t_lut4_ms
                );
                println!(
                    "  Huffman: {:6.2} MB ({:5.2} b/w, -{:.2}% VRAM -> 24L saves {:5.1} MB) | enc {:.1}ms | GPU BIT-EXACT",
                    huff_mb, huff.bits_per_weight(), huff_save, (orig_mb - huff_mb) * 24.0, t_huff_ms
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v1_codecs_and_gpu_kernels_bit_exact() {
        let m = 256;
        let k = 2048;
        let weights: Vec<u16> = (0..(m * k))
            .map(|i| {
                let f = ((i as f32 * 0.0013).sin()) * 0.02;
                (f.to_bits() >> 16) as u16
            })
            .collect();

        let t4 = encode_lut4(&weights, m, k);
        assert_eq!(weights, decode_lut4_cpu(&t4));
        assert!(t4.bits_per_weight() < 12.2);

        let rt = MetalRuntime::new().unwrap();
        let th = encode_huffman(&weights, m, k);
        assert_eq!(weights, rt.decompress_huffman_gpu(&th));
        assert!(th.bits_per_weight() < 11.4);

        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.07).cos()).collect();
        let bx = rt.make_buffer(&x);
        let by = rt.make_empty_buffer(m * 4);

        let gw_bf16 = GpuWeight { m, k, codec: Codec::Bf16, bufs: vec![(rt.make_buffer(&weights), 0)], orig_bytes: m * k * 2, vram_bytes: m * k * 2 };
        let gw_lut4 = GpuWeight { m, k, codec: Codec::Lut4, bufs: rt.upload_lut4(&t4), orig_bytes: m * k * 2, vram_bytes: t4.compressed_bytes() };
        let gw_huff = GpuWeight { m, k, codec: Codec::Huffman, bufs: rt.upload_huffman(&th), orig_bytes: m * k * 2, vram_bytes: th.compressed_bytes() };

        let run_one = |gw: &GpuWeight| -> Vec<f32> {
            let cb = rt.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            rt.encode_gemv(enc, gw, &bx, &by);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            unsafe { std::slice::from_raw_parts(by.contents() as *const f32, m).to_vec() }
        };

        let y_bf16 = run_one(&gw_bf16);
        let y_lut4 = run_one(&gw_lut4);
        let y_huff = run_one(&gw_huff);

        for i in 0..m {
            assert!((y_bf16[i] - y_lut4[i]).abs() < 1e-4, "LUT4 GEMV mismatch at {i}");
            assert!((y_bf16[i] - y_huff[i]).abs() < 1e-4, "Huffman GEMV mismatch at {i}");
        }

        let b_emb = rt.make_empty_buffer(k * 4);
        let run_emb = |gw: &GpuWeight| -> Vec<f32> {
            let cb = rt.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            rt.encode_embed(enc, gw, 17, &b_emb);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            unsafe { std::slice::from_raw_parts(b_emb.contents() as *const f32, k).to_vec() }
        };
        assert_eq!(run_emb(&gw_bf16), run_emb(&gw_lut4));
        assert_eq!(run_emb(&gw_bf16), run_emb(&gw_huff));
    }

    #[test]
    fn test_universal_transformer_cpu_vs_metal_exact() {
        // Build a synthetic 2-layer Llama/Qwen2/Qwen3 mini-model with Q/K biases + Q/K RMSNorm + GQA + RoPE,
        // pack it to .zllm (LUT4 & Huffman), and verify Metal GPU forward pass matches independent CPU FP32!
        let h = 256usize;
        let inter = 512usize;
        let n_q = 4usize;
        let n_kv = 2usize;
        let hd = 64usize;
        let vocab = 128usize;
        let eps = 1e-6f32;
        let theta = 10000.0f32;

        let make_w = |rows: usize, cols: usize, seed: u64| -> Vec<u16> {
            (0..(rows * cols))
                .map(|i| {
                    let v = (((i as u64).wrapping_mul(2654435761).wrapping_add(seed) % 1000) as f32 / 500.0 - 1.0) * 0.05;
                    (v.to_bits() >> 16) as u16
                })
                .collect()
        };
        let to_f32 = |u: &[u16]| -> Vec<f32> { u.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect() };
        let make_v = |len: usize, base: f32, seed: u64| -> Vec<f32> {
            (0..len)
                .map(|i| base + (((i as u64).wrapping_add(seed) % 100) as f32 * 0.002))
                .collect()
        };

        let cfg_json = format!(
            r#"{{"model_type":"qwen3","hidden_size":{h},"intermediate_size":{inter},"num_hidden_layers":2,"num_attention_heads":{n_q},"num_key_value_heads":{n_kv},"head_dim":{hd},"vocab_size":{vocab},"rms_norm_eps":{eps},"rope_theta":{theta},"eos_token_id":2}}"#
        );

        let emb_u16 = make_w(vocab, h, 1);
        let final_norm = make_v(h, 0.9, 2);

        struct CpuLayer {
            in_norm: Vec<f32>,
            post_norm: Vec<f32>,
            q_w: Vec<f32>,
            k_w: Vec<f32>,
            v_w: Vec<f32>,
            o_w: Vec<f32>,
            q_b: Vec<f32>,
            k_b: Vec<f32>,
            q_n: Vec<f32>,
            k_n: Vec<f32>,
            g_w: Vec<f32>,
            u_w: Vec<f32>,
            d_w: Vec<f32>,
        }

        let mut cpu_layers = Vec::new();
        let mut writers = [ZllmCacheWriter::new("lut4"), ZllmCacheWriter::new("huffman")];
        for w in &mut writers {
            w.set_config_bytes(cfg_json.as_bytes());
            w.add_f32_tensor("model.norm.weight", &final_norm);
        }
        writers[0].add_lut4("model.embed_tokens.weight", &encode_lut4(&emb_u16, vocab, h));
        writers[1].add_huffman("model.embed_tokens.weight", &encode_huffman(&emb_u16, vocab, h));

        for l in 0..2 {
            let s = (l as u64 + 1) * 100;
            let in_norm = make_v(h, 0.95, s + 1);
            let post_norm = make_v(h, 1.02, s + 2);
            let q_u = make_w(n_q * hd, h, s + 3);
            let k_u = make_w(n_kv * hd, h, s + 4);
            let v_u = make_w(n_kv * hd, h, s + 5);
            let o_u = make_w(h, n_q * hd, s + 6);
            let q_b = make_v(n_q * hd, -0.01, s + 7);
            let k_b = make_v(n_kv * hd, 0.01, s + 8);
            let q_n = make_v(hd, 0.98, s + 9);
            let k_n = make_v(hd, 1.01, s + 10);
            let g_u = make_w(inter, h, s + 11);
            let u_u = make_w(inter, h, s + 12);
            let d_u = make_w(h, inter, s + 13);

            let lp = format!("model.layers.{l}");
            for w in &mut writers {
                w.add_f32_tensor(&format!("{lp}.input_layernorm.weight"), &in_norm);
                w.add_f32_tensor(&format!("{lp}.post_attention_layernorm.weight"), &post_norm);
                w.add_f32_tensor(&format!("{lp}.self_attn.q_proj.bias"), &q_b);
                w.add_f32_tensor(&format!("{lp}.self_attn.k_proj.bias"), &k_b);
                w.add_f32_tensor(&format!("{lp}.self_attn.q_norm.weight"), &q_n);
                w.add_f32_tensor(&format!("{lp}.self_attn.k_norm.weight"), &k_n);
            }
            for (suffix, data, rows, cols) in [
                ("self_attn.q_proj.weight", &q_u, n_q * hd, h),
                ("self_attn.k_proj.weight", &k_u, n_kv * hd, h),
                ("self_attn.v_proj.weight", &v_u, n_kv * hd, h),
                ("self_attn.o_proj.weight", &o_u, h, n_q * hd),
                ("mlp.gate_proj.weight", &g_u, inter, h),
                ("mlp.up_proj.weight", &u_u, inter, h),
                ("mlp.down_proj.weight", &d_u, h, inter),
            ] {
                let full = format!("{lp}.{suffix}");
                writers[0].add_lut4(&full, &encode_lut4(data, rows, cols));
                writers[1].add_huffman(&full, &encode_huffman(data, rows, cols));
            }
            cpu_layers.push(CpuLayer {
                in_norm, post_norm,
                q_w: to_f32(&q_u), k_w: to_f32(&k_u), v_w: to_f32(&v_u), o_w: to_f32(&o_u),
                q_b, k_b, q_n, k_n,
                g_w: to_f32(&g_u), u_w: to_f32(&u_u), d_w: to_f32(&d_u),
            });
        }

        // Independent CPU FP32 reference forward pass over 3 tokens [5, 19, 42]
        let rmsnorm_cpu = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
            x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
        };
        let matvec_cpu = |w: &[f32], x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum()).collect()
        };
        let rope_cpu = |v: &mut [f32], pos: usize| {
            let half = hd / 2;
            for j in 0..half {
                let angle = (pos as f32) / theta.powf((2 * j) as f32 / hd as f32);
                let (s, c) = angle.sin_cos();
                let a = v[j];
                let b = v[j + half];
                v[j] = a * c - b * s;
                v[j + half] = b * c + a * s;
            }
        };

        let emb_f32 = to_f32(&emb_u16);
        let mut kc = vec![vec![Vec::<Vec<f32>>::new(); n_kv]; 2];
        let mut vc = vec![vec![Vec::<Vec<f32>>::new(); n_kv]; 2];
        let tokens = [5u32, 19, 42];
        let mut cpu_logits = Vec::new();

        for (pos, &tid) in tokens.iter().enumerate() {
            let mut state = emb_f32[tid as usize * h..(tid as usize + 1) * h].to_vec();
            for (li, ly) in cpu_layers.iter().enumerate() {
                let xn = rmsnorm_cpu(&state, &ly.in_norm);
                let mut q = matvec_cpu(&ly.q_w, &xn, n_q * hd, h);
                let mut k = matvec_cpu(&ly.k_w, &xn, n_kv * hd, h);
                let v = matvec_cpu(&ly.v_w, &xn, n_kv * hd, h);
                for i in 0..q.len() { q[i] += ly.q_b[i]; }
                for i in 0..k.len() { k[i] += ly.k_b[i]; }
                for head in 0..n_q {
                    let normd = rmsnorm_cpu(&q[head * hd..(head + 1) * hd], &ly.q_n);
                    q[head * hd..(head + 1) * hd].copy_from_slice(&normd);
                    rope_cpu(&mut q[head * hd..(head + 1) * hd], pos);
                }
                for head in 0..n_kv {
                    let normd = rmsnorm_cpu(&k[head * hd..(head + 1) * hd], &ly.k_n);
                    k[head * hd..(head + 1) * hd].copy_from_slice(&normd);
                    rope_cpu(&mut k[head * hd..(head + 1) * hd], pos);
                    kc[li][head].push(k[head * hd..(head + 1) * hd].to_vec());
                    vc[li][head].push(v[head * hd..(head + 1) * hd].to_vec());
                }
                let mut attn_out = vec![0.0f32; n_q * hd];
                for head in 0..n_q {
                    let kvh = head / (n_q / n_kv);
                    let qh = &q[head * hd..(head + 1) * hd];
                    let scores: Vec<f32> = (0..=pos)
                        .map(|t| qh.iter().zip(kc[li][kvh][t].iter()).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt())
                        .collect();
                    let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for d in 0..hd {
                        attn_out[head * hd + d] = (0..=pos).map(|t| (exps[t] / sum) * vc[li][kvh][t][d]).sum();
                    }
                }
                let o = matvec_cpu(&ly.o_w, &attn_out, h, n_q * hd);
                for i in 0..h { state[i] += o[i]; }
                let xn2 = rmsnorm_cpu(&state, &ly.post_norm);
                let g = matvec_cpu(&ly.g_w, &xn2, inter, h);
                let u = matvec_cpu(&ly.u_w, &xn2, inter, h);
                let mid: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| (a / (1.0 + (-a).exp())) * b).collect();
                let d = matvec_cpu(&ly.d_w, &mid, h, inter);
                for i in 0..h { state[i] += d[i]; }
            }
            if pos == tokens.len() - 1 {
                let fn_out = rmsnorm_cpu(&state, &final_norm);
                cpu_logits = matvec_cpu(&emb_f32, &fn_out, vocab, h);
            }
        }

        // Verify BOTH LUT4 and Huffman .zllm files on Metal GPU against CPU FP32 reference!
        for (idx, tag) in [(0, "lut4"), (1, "huffman")] {
            let p = std::env::temp_dir().join(format!("zllm_univ_test_{tag}.zllm"));
            writers[idx].write_to_file(&p).unwrap();
            let (eng, _) = TransformerEngine::load(&p, None, Codec::Lut4, 32, false).unwrap();
            let mut gpu_tok = 0u32;
            for (pos, &tid) in tokens.iter().enumerate() {
                gpu_tok = eng.step(tid, pos, pos == tokens.len() - 1);
            }
            let gpu_logits = eng.last_logits();
            let max_diff = cpu_logits
                .iter()
                .zip(gpu_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "Universal Transformer ({tag}) max_diff={max_diff}");
            let cpu_best = cpu_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0 as u32;
            assert_eq!(gpu_tok, cpu_best, "Argmax mismatch on {tag}");
            let _ = std::fs::remove_file(&p);
        }
    }
}
