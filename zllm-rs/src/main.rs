//! zllm — Zero-Loss LLM Engine (Native Rust + Apple Silicon Metal CLI)

mod codecs;
mod loader;
mod metal_runtime;

use std::time::Instant;
use clap::{Parser, Subcommand, ValueEnum};

use codecs::{analyze_entropy, decode_lut4_cpu, encode_huffman, encode_lut4};
use loader::SafetensorsLoader;
use metal_runtime::MetalRuntime;

#[derive(Parser)]
#[command(name = "zllm", version = "0.1.0", about = "Zero-Loss LLM Engine (Rust + Metal)")]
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

#[derive(Subcommand)]
enum Commands {
    /// Inspect .safetensors BF16 tensors and Shannon entropy
    Info {
        model_dir: String,
    },
    /// Stream .safetensors -> lossless Metal VRAM and benchmark GPU GEMV
    Bench {
        model_dir: String,
        #[arg(long, value_enum, default_value_t = CodecArg::Lut4)]
        codec: CodecArg,
        #[arg(long, default_value_t = 128)]
        tile_size: usize,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long, default_value_t = 50)]
        iters: usize,
        #[arg(long)]
        verify: bool,
    },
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
            tile_size,
            limit,
            iters,
            verify,
        } => {
            let rt = MetalRuntime::new().expect("Failed to init Metal");
            println!(
                "zllm-rs v0.1.0 | Device: {} ({:.2} GB VRAM)",
                rt.device_name(),
                rt.max_vram_gb()
            );
            let loader = SafetensorsLoader::open(&model_dir).expect("Failed to open safetensors");
            let mut tensors: Vec<_> = loader
                .bf16_2d_tensors()
                .into_iter()
                .filter(|(n, _, k)| {
                    *k % tile_size.max(8) == 0 && !n.contains("visual") && !n.contains("vision") && !n.ends_with("lm_head")
                })
                .collect();
            if limit > 0 && tensors.len() > limit {
                tensors.truncate(limit);
            }

            let t0 = Instant::now();
            let mut total_orig = 0usize;
            let mut total_vram = 0usize;
            let mut largest: Option<(String, usize, usize, Vec<metal::Buffer>)> = None;
            let mut largest_bytes = 0usize;

            for (name, m, k) in &tensors {
                let w = loader.read_bf16_slice(name);
                let orig = m * k * 2;
                total_orig += orig;

                let (vram, bufs) = match codec {
                    CodecArg::Bf16 => (orig, vec![rt.make_buffer(w)]),
                    CodecArg::Lut4 => {
                        let t = encode_lut4(w, *m, *k);
                        if verify {
                            assert_eq!(w, decode_lut4_cpu(&t).as_slice(), "LUT4 mismatch on {name}");
                        }
                        (t.compressed_bytes(), rt.upload_lut4(&t))
                    }
                    CodecArg::Huffman => {
                        let t = encode_huffman(w, *m, *k, tile_size, 10);
                        if verify {
                            assert_eq!(w, rt.decompress_huffman_gpu(&t).as_slice(), "Huffman GPU mismatch on {name}");
                        }
                        (t.compressed_bytes(), rt.upload_huffman(&t))
                    }
                };
                total_vram += vram;
                if orig > largest_bytes {
                    largest_bytes = orig;
                    largest = Some((name.clone(), *m, *k, bufs));
                }
            }

            let load_s = t0.elapsed().as_secs_f64();
            let save_pct = (1.0 - total_vram as f64 / total_orig.max(1) as f64) * 100.0;
            let bpw = (total_vram * 8) as f64 / (total_orig / 2).max(1) as f64;
            println!(
                "Loaded & compressed {} tensors in {:.3}s (Rayon multi-core Rust!)",
                tensors.len(),
                load_s
            );
            println!(
                "VRAM Footprint: {:.2} MB -> {:.2} MB ({:.2} bits/weight, -{:.2}% VRAM)",
                total_orig as f64 / 1e6,
                total_vram as f64 / 1e6,
                bpw,
                save_pct
            );

            if let Some((name, m, k, bufs)) = largest {
                let x = vec![0.01f32; k];
                let buf_x = rt.make_buffer(&x);
                let buf_y = rt.make_empty_buffer(m * 4);
                let mut refs: Vec<&metal::Buffer> = bufs.iter().collect();
                refs.push(&buf_x);
                refs.push(&buf_y);

                let ms = match codec {
                    CodecArg::Bf16 => rt.bench_batched_gemv(&rt.pso_bf16, &refs, &[m as u32, k as u32], m, iters),
                    CodecArg::Lut4 => rt.bench_batched_gemv(&rt.pso_lut4, &refs, &[m as u32, k as u32], m, iters),
                    CodecArg::Huffman => rt.bench_batched_gemv(
                        &rt.pso_huffman,
                        &refs,
                        &[m as u32, k as u32, tile_size as u32, 10u32],
                        m,
                        iters,
                    ),
                };
                let eff_bw = (m * k * 2) as f64 / (ms * 1e-3) / 1e9;
                println!("Peak Pure GPU GEMV [{name} {m}x{k}]: {ms:.3} ms | Eff BW: {eff_bw:.1} GB/s");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rust_lut4_and_huffman_bit_exact() {
        let m = 256;
        let k = 256;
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
        let th = encode_huffman(&weights, m, k, 128, 10);
        assert_eq!(weights, rt.decompress_huffman_gpu(&th));
        assert!(th.bits_per_weight() < 11.5);
    }
}
