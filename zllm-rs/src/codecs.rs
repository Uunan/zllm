//! Lossless BF16 weight codecs (LUT4 + Escape and Tile-Parallel Canonical Huffman)
//! accelerated with Rayon multi-core parallelism.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use rayon::prelude::*;

#[inline(always)]
pub fn split_bf16(w: u16) -> (u8, u8) {
    let exp = ((w >> 7) & 0xFF) as u8;
    let sm = (((w >> 8) & 0x80) | (w & 0x7F)) as u8;
    (exp, sm)
}

#[inline(always)]
pub fn merge_bf16(exp: u8, sm: u8) -> u16 {
    (((sm as u16) & 0x80) << 8) | ((exp as u16) << 7) | ((sm as u16) & 0x7F)
}

pub struct EntropyStats {
    pub num_weights: usize,
    pub unique_exponents: usize,
    pub entropy_exp_bits: f64,
    pub entropy_sm_bits: f64,
    pub theoretical_savings_pct: f64,
    pub top15_coverage_pct: f64,
}

pub fn analyze_entropy(weights: &[u16]) -> EntropyStats {
    let n = weights.len();
    let (exp_counts, sm_counts) = weights
        .par_chunks(65536)
        .fold(
            || ([0u64; 256], [0u64; 256]),
            |(mut ec, mut sc), chunk| {
                for &w in chunk {
                    let (e, s) = split_bf16(w);
                    ec[e as usize] += 1;
                    sc[s as usize] += 1;
                }
                (ec, sc)
            },
        )
        .reduce(
            || ([0u64; 256], [0u64; 256]),
            |(mut e1, mut s1), (e2, s2)| {
                for i in 0..256 {
                    e1[i] += e2[i];
                    s1[i] += s2[i];
                }
                (e1, s1)
            },
        );

    let entropy = |counts: &[u64; 256]| -> f64 {
        let nf = n as f64;
        counts
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = c as f64 / nf;
                -p * p.log2()
            })
            .sum()
    };

    let h_exp = entropy(&exp_counts);
    let h_sm = entropy(&sm_counts);
    let unique_exponents = exp_counts.iter().filter(|&&c| c > 0).count();

    let mut sorted = exp_counts;
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let top15: u64 = sorted[..15].iter().sum();

    EntropyStats {
        num_weights: n,
        unique_exponents,
        entropy_exp_bits: h_exp,
        entropy_sm_bits: h_sm,
        theoretical_savings_pct: (1.0 - (h_exp + h_sm) / 16.0) * 100.0,
        top15_coverage_pct: (top15 as f64 / n as f64) * 100.0,
    }
}

pub struct LUT4Tensor {
    pub m: usize,
    pub k: usize,
    pub sm: Vec<u8>,
    pub exp_packed: Vec<u8>,
    pub lut: [u8; 16],
    pub row_outlier_offsets: Vec<u32>,
    pub outlier_cols: Vec<u16>,
    pub outlier_exps: Vec<u8>,
    pub outlier_sms: Vec<u8>,
}

impl LUT4Tensor {
    #[allow(dead_code)]
    pub fn original_bytes(&self) -> usize {
        self.m * self.k * 2
    }

    pub fn compressed_bytes(&self) -> usize {
        self.sm.len()
            + self.exp_packed.len()
            + self.lut.len()
            + self.row_outlier_offsets.len() * 4
            + self.outlier_cols.len() * 2
            + self.outlier_exps.len()
            + self.outlier_sms.len()
    }

    #[allow(dead_code)]
    pub fn bits_per_weight(&self) -> f64 {
        (self.compressed_bytes() * 8) as f64 / (self.m * self.k) as f64
    }
}

pub fn encode_lut4(weights: &[u16], m: usize, k: usize) -> LUT4Tensor {
    assert_eq!(weights.len(), m * k);
    assert_eq!(k % 8, 0, "K must be divisible by 8");

    // 1. Parallel histogram of exponents
    let exp_counts = weights
        .par_chunks(65536)
        .fold(
            || [0u64; 256],
            |mut counts, chunk| {
                for &w in chunk {
                    counts[((w >> 7) & 0xFF) as usize] += 1;
                }
                counts
            },
        )
        .reduce(
            || [0u64; 256],
            |mut a, b| {
                for i in 0..256 {
                    a[i] += b[i];
                }
                a
            },
        );

    let mut order: Vec<usize> = (0..256).collect();
    order.sort_unstable_by(|&a, &b| exp_counts[b].cmp(&exp_counts[a]));

    let mut lut = [0u8; 16];
    let mut inv_lut = [15u8; 256];
    for i in 0..15 {
        let e = order[i] as u8;
        lut[i] = e;
        inv_lut[e as usize] = i as u8;
    }

    // 2. Parallel per-row encoding (zeroing sm at escape positions for 100% branchless GPU kernel)
    let half_k = k / 2;
    let row_results: Vec<(Vec<u8>, Vec<u8>, Vec<u16>, Vec<u8>, Vec<u8>)> = (0..m)
        .into_par_iter()
        .map(|r| {
            let row = &weights[r * k..(r + 1) * k];
            let mut sm = Vec::with_capacity(k);
            let mut ep = Vec::with_capacity(half_k);
            let mut o_cols = Vec::new();
            let mut o_exps = Vec::new();
            let mut o_sms = Vec::new();

            for c in (0..k).step_by(2) {
                let (e0, s0) = split_bf16(row[c]);
                let (e1, s1) = split_bf16(row[c + 1]);

                let code0 = inv_lut[e0 as usize];
                let code1 = inv_lut[e1 as usize];
                if code0 == 15 {
                    sm.push(0);
                    o_cols.push(c as u16);
                    o_exps.push(e0);
                    o_sms.push(s0);
                } else {
                    sm.push(s0);
                }
                if code1 == 15 {
                    sm.push(0);
                    o_cols.push((c + 1) as u16);
                    o_exps.push(e1);
                    o_sms.push(s1);
                } else {
                    sm.push(s1);
                }
                ep.push(code0 | (code1 << 4));
            }
            (sm, ep, o_cols, o_exps, o_sms)
        })
        .collect();

    let mut sm = Vec::with_capacity(m * k);
    let mut exp_packed = Vec::with_capacity(m * half_k);
    let mut row_outlier_offsets = Vec::with_capacity(m + 1);
    let mut outlier_cols = Vec::new();
    let mut outlier_exps = Vec::new();
    let mut outlier_sms = Vec::new();
    row_outlier_offsets.push(0u32);

    for (r_sm, r_ep, r_cols, r_exps, r_sms) in row_results {
        sm.extend_from_slice(&r_sm);
        exp_packed.extend_from_slice(&r_ep);
        outlier_cols.extend_from_slice(&r_cols);
        outlier_exps.extend_from_slice(&r_exps);
        outlier_sms.extend_from_slice(&r_sms);
        row_outlier_offsets.push(outlier_cols.len() as u32);
    }

    LUT4Tensor {
        m,
        k,
        sm,
        exp_packed,
        lut,
        row_outlier_offsets,
        outlier_cols,
        outlier_exps,
        outlier_sms,
    }
}

pub fn decode_lut4_cpu(t: &LUT4Tensor) -> Vec<u16> {
    let mut out = vec![0u16; t.m * t.k];
    let half_k = t.k / 2;
    for r in 0..t.m {
        let sm_row = &t.sm[r * t.k..(r + 1) * t.k];
        let ep_row = &t.exp_packed[r * half_k..(r + 1) * half_k];
        let out_row = &mut out[r * t.k..(r + 1) * t.k];
        for c in 0..half_k {
            let b = ep_row[c];
            let e0 = t.lut[(b & 0x0F) as usize];
            let e1 = t.lut[(b >> 4) as usize];
            out_row[2 * c] = merge_bf16(e0, sm_row[2 * c]);
            out_row[2 * c + 1] = merge_bf16(e1, sm_row[2 * c + 1]);
        }
        let s = t.row_outlier_offsets[r] as usize;
        let e = t.row_outlier_offsets[r + 1] as usize;
        for o in s..e {
            let col = t.outlier_cols[o] as usize;
            out_row[col] = merge_bf16(t.outlier_exps[o], t.outlier_sms[o]);
        }
    }
    out
}

pub struct HuffmanTensor {
    pub m: usize,
    pub k: usize,
    pub tile_size: usize,
    pub max_bits: usize,
    pub sm: Vec<u8>,
    pub bitstream: Vec<u32>,
    pub tile_bit_offsets: Vec<u32>,
    pub lut_sym: Vec<u8>,
    pub lut_len: Vec<u8>,
}

impl HuffmanTensor {
    pub fn original_bytes(&self) -> usize {
        self.m * self.k * 2
    }

    pub fn compressed_bytes(&self) -> usize {
        self.sm.len()
            + self.bitstream.len() * 4
            + self.tile_bit_offsets.len() * 4
            + self.lut_sym.len()
            + self.lut_len.len()
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.compressed_bytes() * 8) as f64 / (self.m * self.k) as f64
    }
}

#[derive(Eq, PartialEq)]
enum HuffNode {
    Leaf(usize),
    Branch(Box<HuffNode>, Box<HuffNode>),
}

impl Ord for HuffNode {
    fn cmp(&self, _other: &Self) -> std::cmp::Ordering {
        std::cmp::Ordering::Equal
    }
}
impl PartialOrd for HuffNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn build_canonical_huffman(counts: &[u64; 256], max_bits: usize) -> ([u8; 256], [u32; 256]) {
    let active: Vec<usize> = (0..256).filter(|&i| counts[i] > 0).collect();
    let mut lengths = [0u8; 256];
    let mut codes = [0u32; 256];
    if active.is_empty() {
        return (lengths, codes);
    }
    if active.len() == 1 {
        lengths[active[0]] = 1;
        return (lengths, codes);
    }

    let mut heap = BinaryHeap::new();
    for &s in &active {
        heap.push(Reverse((counts[s], s, HuffNode::Leaf(s))));
    }
    let mut uid = 256usize;
    while heap.len() > 1 {
        let Reverse((f1, _, n1)) = heap.pop().unwrap();
        let Reverse((f2, _, n2)) = heap.pop().unwrap();
        heap.push(Reverse((f1 + f2, uid, HuffNode::Branch(Box::new(n1), Box::new(n2)))));
        uid += 1;
    }

    fn walk(node: &HuffNode, depth: usize, lengths: &mut [u8; 256]) {
        match node {
            HuffNode::Leaf(s) => lengths[*s] = depth.max(1) as u8,
            HuffNode::Branch(l, r) => {
                walk(l, depth + 1, lengths);
                walk(r, depth + 1, lengths);
            }
        }
    }
    let Reverse((_, _, root)) = heap.pop().unwrap();
    walk(&root, 0, &mut lengths);

    // Length-limit to max_bits via Kraft inequality
    if lengths.iter().any(|&l| l as usize > max_bits) {
        for l in &mut lengths {
            if *l as usize > max_bits {
                *l = max_bits as u8;
            }
        }
        let mut by_freq = active.clone();
        by_freq.sort_unstable_by(|&a, &b| counts[b].cmp(&counts[a]).then(a.cmp(&b)));
        let kraft_max = 1u64 << max_bits;
        loop {
            let kraft: u64 = by_freq.iter().map(|&s| 1u64 << (max_bits - lengths[s] as usize)).sum();
            if kraft <= kraft_max {
                break;
            }
            for &s in by_freq.iter().rev() {
                if (lengths[s] as usize) < max_bits {
                    lengths[s] += 1;
                    break;
                }
            }
        }
    }

    let mut sorted = active;
    sorted.sort_unstable_by_key(|&s| (lengths[s], s));
    let mut code = 0u32;
    let mut prev_len = lengths[sorted[0]] as u32;
    for s in sorted {
        let cur_len = lengths[s] as u32;
        code <<= cur_len - prev_len;
        codes[s] = code;
        code += 1;
        prev_len = cur_len;
    }

    (lengths, codes)
}

pub fn encode_huffman(weights: &[u16], m: usize, k: usize, tile_size: usize, max_bits: usize) -> HuffmanTensor {
    assert_eq!(weights.len(), m * k);
    assert_eq!(k % tile_size, 0);

    let exp_counts = weights
        .par_chunks(65536)
        .fold(
            || [0u64; 256],
            |mut counts, chunk| {
                for &w in chunk {
                    counts[((w >> 7) & 0xFF) as usize] += 1;
                }
                counts
            },
        )
        .reduce(
            || [0u64; 256],
            |mut a, b| {
                for i in 0..256 {
                    a[i] += b[i];
                }
                a
            },
        );

    let (lengths, codes) = build_canonical_huffman(&exp_counts, max_bits);

    let lut_size = 1usize << max_bits;
    let mut lut_sym = vec![0u8; lut_size];
    let mut lut_len = vec![0u8; lut_size];
    for sym in 0..256 {
        let l = lengths[sym] as usize;
        if l > 0 {
            let c = codes[sym] as usize;
            let shift = max_bits - l;
            for idx in (c << shift)..((c + 1) << shift) {
                lut_sym[idx] = sym as u8;
                lut_len[idx] = l as u8;
            }
        }
    }

    let num_tiles = (m * k) / tile_size;
    // Compute exact bit-length of each tile in parallel
    let tile_bits: Vec<u32> = (0..num_tiles)
        .into_par_iter()
        .map(|t| {
            let slice = &weights[t * tile_size..(t + 1) * tile_size];
            slice.iter().map(|&w| lengths[((w >> 7) & 0xFF) as usize] as u32).sum()
        })
        .collect();

    let mut tile_bit_offsets = Vec::with_capacity(num_tiles);
    let mut acc_bits = 0u64;
    for &tb in &tile_bits {
        tile_bit_offsets.push(acc_bits as u32);
        acc_bits += tb as u64;
    }

    let num_words = ((acc_bits + 31) / 32 + 2) as usize;
    let mut bitstream = vec![0u32; num_words];
    let mut sm = vec![0u8; m * k];

    // Fast sequential bit-packing (takes ~30ms for 12M weights in Rust -O3!)
    let mut bit_pos = 0u64;
    for (idx, &w) in weights.iter().enumerate() {
        let (e, s) = split_bf16(w);
        sm[idx] = s;
        let clen = lengths[e as usize] as u64;
        let code = codes[e as usize] as u64;
        let w_idx = (bit_pos >> 5) as usize;
        let b_off = bit_pos & 31;
        let shifted = code << (64 - b_off - clen);
        bitstream[w_idx] |= (shifted >> 32) as u32;
        bitstream[w_idx + 1] |= (shifted & 0xFFFF_FFFF) as u32;
        bit_pos += clen;
    }

    HuffmanTensor {
        m,
        k,
        tile_size,
        max_bits,
        sm,
        bitstream,
        tile_bit_offsets,
        lut_sym,
        lut_len,
    }
}
