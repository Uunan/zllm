//! zllm v1.0.0 — Zero-Loss LLM Engine (100% Pure Rust + Apple Silicon Metal)
//!
//! Subcommands:
//!   zllm info     <model_dir>                     Inspect .safetensors BF16 tensors & Shannon entropy
//!   zllm bench    <model_dir> [--codec ...]       Direct mmap -> lossless Metal VRAM GEMV benchmark
//!   zllm pack     <model_dir> <out.zllm>          Pack into zero-copy .zllm cache (-25-33% disk, <1s load)
//!   zllm run      <model_dir> --prompt "..."      Zero-Python end-to-end native Rust + Metal LLM inference!
//!   zllm kv-bench                                 Lossless BF16 KV-Cache compression benchmark (4K/16K/32K)

mod cache;
mod codecs;
mod loader;
mod metal_runtime;
mod qwen35;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;
use clap::{Parser, Subcommand, ValueEnum};
use tokenizers::Tokenizer;

use cache::ZllmCacheWriter;
use codecs::{analyze_entropy, decode_lut4_cpu, encode_huffman, encode_lut4};
use loader::SafetensorsLoader;
use metal_runtime::{Codec, GpuWeight, MetalRuntime};
use qwen35::Qwen35Engine;

#[derive(Parser)]
#[command(name = "zllm", version = "1.0.0", about = "Zero-Loss LLM Engine (Native Rust + Apple Silicon Metal)")]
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

    /// Pack a HuggingFace .safetensors model into a zero-copy .zllm compressed cache file
    Pack {
        model_dir: String,
        out_file: String,
        #[arg(long, value_enum, default_value_t = CodecArg::Lut4)]
        codec: CodecArg,
    },

    /// Run end-to-end zero-Python Qwen3.5-2B text generation on Apple Silicon Metal GPU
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

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Info { model_dir } => {
            let loader = SafetensorsLoader::open(&model_dir).expect("Failed to open safetensors");
            let tensors = loader.bf16_2d_tensors();
            let total_bytes: usize = tensors.iter().map(|(_, m, k)| m * k * 2).sum();
            println!("Model directory: {model_dir}");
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
                "zllm v1.0.0 | Device: {} ({:.2} GB VRAM) | Codec: {:?}",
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
            let loader = SafetensorsLoader::open(&model_dir).expect("open safetensors");
            let tensors: Vec<_> = loader
                .bf16_2d_tensors()
                .into_iter()
                .filter(|(n, _, k)| *k % 128 == 0 && !n.contains("visual") && !n.contains("vision") && !n.starts_with("mtp."))
                .collect();

            let t0 = Instant::now();
            let mut writer = ZllmCacheWriter::new(codec_str);

            // Embed tokenizer.json & config.json so the .zllm file is 100% self-contained!
            let tok_path = Path::new(&model_dir).join("tokenizer.json");
            if tok_path.exists() {
                let tok_bytes = std::fs::read(&tok_path).expect("read tokenizer.json");
                writer.set_tokenizer_bytes(&tok_bytes);
            }
            let cfg_path = Path::new(&model_dir).join("config.json");
            if cfg_path.exists() {
                let cfg_bytes = std::fs::read(&cfg_path).expect("read config.json");
                writer.set_config_bytes(&cfg_bytes);
            }

            // Embed all small non-2D language tensors (norms, conv1d, A_log, dt_bias) as F32
            let mut small_count = 0usize;
            for (name, (_, _, meta)) in &loader.index {
                if name.starts_with("model.language_model.") && meta.shape.len() != 2 {
                    writer.add_f32_tensor(name, &loader.read_f32_vec(name));
                    small_count += 1;
                }
            }

            let mut orig_total = 0usize;
            for (name, m, k) in &tensors {
                let w = loader.read_bf16_slice(name);
                orig_total += m * k * 2;
                match c {
                    Codec::Lut4 => writer.add_lut4(name, &encode_lut4(w, *m, *k)),
                    Codec::Huffman => writer.add_huffman(name, &encode_huffman(w, *m, *k)),
                    Codec::Bf16 => unreachable!(),
                }
            }
            let written = writer.write_to_file(&out_file).expect("write .zllm failed");
            let dt = t0.elapsed().as_secs_f64();
            let save_pct = (1.0 - written as f64 / orig_total.max(1) as f64) * 100.0;
            println!(
                "Packed {} compressed weights + {} norm/conv tensors + tokenizer into '{}' ({codec_str}) in {:.2}s",
                tensors.len(),
                small_count,
                out_file,
                dt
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
            let (engine, embedded_tok) = Qwen35Engine::load(&model_dir, cache.as_deref(), c, max_seq, verify)
                .expect("Failed to load Qwen3.5 engine");

            let tokenizer = match embedded_tok {
                Some(bytes) => Tokenizer::from_bytes(&bytes).expect("Failed to parse embedded tokenizer"),
                None => {
                    let tok_path = Path::new(&model_dir).join("tokenizer.json");
                    Tokenizer::from_file(&tok_path).expect("Failed to load tokenizer.json")
                }
            };

            let save_pct = (1.0 - engine.total_vram_bytes as f64 / engine.total_orig_bytes as f64) * 100.0;
            let bpw = (engine.total_vram_bytes * 8) as f64 / (engine.total_orig_bytes / 2) as f64;
            println!(
                "zllm v1.0.0 [ZERO-PYTHON RUST+METAL] | Device: {} | Codec: {:?}",
                engine.rt.device_name(),
                engine.codec
            );
            println!(
                "Loaded in {:.2}s | Weight VRAM: {:.2} MB -> {:.2} MB ({:.2} b/w, -{:.2}% VRAM)",
                engine.load_time_s,
                engine.total_orig_bytes as f64 / 1e6,
                engine.total_vram_bytes as f64 / 1e6,
                bpw,
                save_pct
            );

            let enc = tokenizer.encode(prompt.as_str(), false).expect("encode failed");
            let prompt_ids: Vec<u32> = enc.get_ids().to_vec();
            let n_prompt = prompt_ids.len();

            // 1. Prefill (single command buffer per token; only last token computes 248K lm_head!)
            let t_pre0 = Instant::now();
            let mut next_tok = 0u32;
            for (pos, &tid) in prompt_ids.iter().enumerate() {
                let is_last = pos + 1 == n_prompt;
                next_tok = engine.step(tid, pos, is_last);
            }
            let prefill_ms = t_pre0.elapsed().as_secs_f64() * 1000.0;

            if let Some(ref lp) = dump_logits {
                let logits = engine.last_logits();
                let bytes = unsafe {
                    std::slice::from_raw_parts(logits.as_ptr() as *const u8, logits.len() * 4)
                };
                std::fs::write(lp, bytes).expect("failed to write logits");
            }

            // 2. Autoregressive Decode
            let eos_id = 248044u32;
            let mut generated = vec![next_tok];
            print!("\nPrompt: {prompt}\nOutput: ");
            if let Ok(piece) = tokenizer.decode(&[next_tok], true) {
                print!("{piece}");
                let _ = std::io::stdout().flush();
            }

            let t_dec0 = Instant::now();
            let mut pos = n_prompt;
            for _ in 1..max_tokens {
                if next_tok == eos_id || pos >= max_seq {
                    break;
                }
                next_tok = engine.step(next_tok, pos, true);
                pos += 1;
                if next_tok == eos_id {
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
            println!("Generated IDs: {:?}", generated);
        }

        Commands::KvBench => {
            println!("==================================================================================");
            println!("zllm Track 4B — Lossless BF16 KV-Cache Compression Benchmark (Qwen3.5/Llama GQA)");
            println!("==================================================================================");
            // Realistic BF16 KV-cache activations (mean=0, std=0.6 typical post-RMSNorm/RoPE K/V)
            // Config: 24 layers x 2 KV heads x 256 head_dim (or 8 KV heads x 128 head_dim = 1024 dim/layer)
            let rt = MetalRuntime::new().expect("Metal init");
            let kv_dim = 1024usize; // 2 (K+V) * 2 heads * 256 dim
            for &seq_len in &[4096usize, 16384, 32768] {
                let n = seq_len * kv_dim;
                // Deterministic Gaussian-like BF16 distribution via Box-Muller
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
                    let a = r * theta.cos();
                    let b = r * theta.sin();
                    w.push((a.to_bits() >> 16) as u16);
                    w.push((b.to_bits() >> 16) as u16);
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

        // 1. LUT4 CPU bit-exact
        let t4 = encode_lut4(&weights, m, k);
        assert_eq!(weights, decode_lut4_cpu(&t4));
        assert!(t4.bits_per_weight() < 12.2);

        // 2. Warp-8Bit Huffman GPU bit-exact
        let rt = MetalRuntime::new().unwrap();
        let th = encode_huffman(&weights, m, k);
        assert_eq!(weights, rt.decompress_huffman_gpu(&th));
        assert!(th.bits_per_weight() < 11.4);

        // 3. GEMV equivalence (BF16 vs LUT4 vs Huffman)
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.07).cos()).collect();
        let bx = rt.make_buffer(&x);
        let by = rt.make_empty_buffer(m * 4);

        let gw_bf16 = GpuWeight { m, k, codec: Codec::Bf16, bufs: vec![(rt.make_buffer(&weights), 0)], orig_bytes: m*k*2, vram_bytes: m*k*2 };
        let gw_lut4 = GpuWeight { m, k, codec: Codec::Lut4, bufs: rt.upload_lut4(&t4), orig_bytes: m*k*2, vram_bytes: t4.compressed_bytes() };
        let gw_huff = GpuWeight { m, k, codec: Codec::Huffman, bufs: rt.upload_huffman(&th), orig_bytes: m*k*2, vram_bytes: th.compressed_bytes() };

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

        // 4. Compressed embedding lookup exactness (row 17)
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
        let e_bf16 = run_emb(&gw_bf16);
        let e_lut4 = run_emb(&gw_lut4);
        let e_huff = run_emb(&gw_huff);
        assert_eq!(e_bf16, e_lut4, "embed_lut4 must be bit-identical to embed_bf16");
        assert_eq!(e_bf16, e_huff, "embed_huffman must be bit-identical to embed_bf16");

        // 5. .zllm cache write + mmap roundtrip
        let tmp = std::env::temp_dir().join("zllm_test_cache.zllm");
        let mut cw = ZllmCacheWriter::new("lut4");
        cw.add_lut4("w", &t4);
        cw.write_to_file(&tmp).unwrap();
        let cr = cache::ZllmCacheReader::open(&tmp).unwrap();
        assert_eq!(cr.header.codec, "lut4");
        assert_eq!(cr.slice_bytes(&cr.header.tensors["w"].slices[0]), t4.sm.as_slice());
        let _ = std::fs::remove_file(&tmp);
    }
}
