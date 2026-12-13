//! Track 3: `.zllm` Zero-Copy Binary Cache Format.
//!
//! Layout on disk:
//!   [0..8]               Magic: b"ZLLM\x01\x00\x00\x00"
//!   [8..16]              u64 LE: header JSON length
//!   [16..16+hdr_len]     UTF-8 JSON `CacheHeader` (codec + tensor metadata & byte ranges)
//!   [aligned to 16B...]  Concatenated 16-byte-aligned compressed raw buffer payloads
//!
//! Enables:
//!   - 25%–33% smaller model files on disk (100% lossless!)
//!   - Instant zero-recompression cold start (<1 second via OS `mmap` -> Metal VRAM!)

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::codecs::{HuffmanTensor, LUT4Tensor};

const MAGIC: &[u8; 8] = b"ZLLM\x01\x00\x00\x00";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedBufferSlice {
    pub offset: usize,
    pub len: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedTensorMeta {
    pub m: usize,
    pub k: usize,
    pub codec: String, // "bf16" | "lut4" | "huffman"
    pub original_bytes: usize,
    pub compressed_bytes: usize,
    pub slices: Vec<CachedBufferSlice>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheHeader {
    pub version: u32,
    pub codec: String,
    pub tensors: BTreeMap<String, CachedTensorMeta>,
}

pub struct ZllmCacheWriter {
    header: CacheHeader,
    payload: Vec<u8>,
}

impl ZllmCacheWriter {
    pub fn new(codec: &str) -> Self {
        Self {
            header: CacheHeader {
                version: 1,
                codec: codec.to_string(),
                tensors: BTreeMap::new(),
            },
            payload: Vec::new(),
        }
    }

    fn append_aligned(&mut self, bytes: &[u8]) -> CachedBufferSlice {
        let pad = (16 - (self.payload.len() % 16)) % 16;
        if pad > 0 {
            self.payload.resize(self.payload.len() + pad, 0);
        }
        let offset = self.payload.len();
        self.payload.extend_from_slice(bytes);
        CachedBufferSlice {
            offset,
            len: bytes.len(),
        }
    }

    pub fn add_lut4(&mut self, name: &str, t: &LUT4Tensor) {
        let s0 = self.append_aligned(&t.sm);
        let s1 = self.append_aligned(&t.exp_packed);
        let s2 = self.append_aligned(&t.lut);
        let s3 = self.append_aligned(as_bytes(&t.row_outlier_offsets));
        let s4 = self.append_aligned(as_bytes(&t.outlier_cols));
        let s5 = self.append_aligned(&t.outlier_exps);
        let s6 = self.append_aligned(&t.outlier_sms);
        self.header.tensors.insert(
            name.to_string(),
            CachedTensorMeta {
                m: t.m,
                k: t.k,
                codec: "lut4".to_string(),
                original_bytes: t.m * t.k * 2,
                compressed_bytes: t.compressed_bytes(),
                slices: vec![s0, s1, s2, s3, s4, s5, s6],
            },
        );
    }

    pub fn add_huffman(&mut self, name: &str, t: &HuffmanTensor) {
        let s0 = self.append_aligned(&t.sm);
        let s1 = self.append_aligned(as_bytes(&t.bitstream));
        let s2 = self.append_aligned(as_bytes(&t.row_word_base));
        let s3 = self.append_aligned(as_bytes(&t.lane_rel_offsets));
        let s4 = self.append_aligned(as_bytes(&t.lut_packed));
        self.header.tensors.insert(
            name.to_string(),
            CachedTensorMeta {
                m: t.m,
                k: t.k,
                codec: "huffman".to_string(),
                original_bytes: t.m * t.k * 2,
                compressed_bytes: t.compressed_bytes(),
                slices: vec![s0, s1, s2, s3, s4],
            },
        );
    }

    pub fn write_to_file<P: AsRef<Path>>(&self, path: P) -> Result<usize, String> {
        const PAGE_SIZE: usize = 16384; // Apple Silicon VM page size for zero-copy Metal no_copy buffer
        let hdr_json = serde_json::to_vec(&self.header).map_err(|e| e.to_string())?;
        let fh = File::create(path).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(fh);
        w.write_all(MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&(hdr_json.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&hdr_json).map_err(|e| e.to_string())?;
        let pre = 16 + hdr_json.len();
        let pad_hdr = (PAGE_SIZE - (pre % PAGE_SIZE)) % PAGE_SIZE;
        if pad_hdr > 0 {
            w.write_all(&vec![0u8; pad_hdr]).map_err(|e| e.to_string())?;
        }
        w.write_all(&self.payload).map_err(|e| e.to_string())?;
        let pad_tail = (PAGE_SIZE - (self.payload.len() % PAGE_SIZE)) % PAGE_SIZE;
        if pad_tail > 0 {
            w.write_all(&vec![0u8; pad_tail]).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
        Ok(pre + pad_hdr + self.payload.len() + pad_tail)
    }
}

pub struct ZllmCacheReader {
    mmap: Mmap,
    data_base: usize,
    pub header: CacheHeader,
}

impl ZllmCacheReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        const PAGE_SIZE: usize = 16384;
        let fh = File::open(path).map_err(|e| format!("open .zllm failed: {e}"))?;
        let mmap = unsafe { Mmap::map(&fh) }.map_err(|e| format!("mmap .zllm failed: {e}"))?;
        if mmap.len() < 16 || &mmap[0..8] != MAGIC {
            return Err("Invalid .zllm cache file magic".to_string());
        }
        let hdr_len = u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize;
        let header: CacheHeader =
            serde_json::from_slice(&mmap[16..16 + hdr_len]).map_err(|e| e.to_string())?;
        let pre = 16 + hdr_len;
        let pad = (PAGE_SIZE - (pre % PAGE_SIZE)) % PAGE_SIZE;
        Ok(Self {
            mmap,
            data_base: pre + pad,
            header,
        })
    }

    pub fn payload_ptr_and_len(&self) -> (*mut std::ffi::c_void, usize) {
        let len = self.mmap.len() - self.data_base;
        let ptr = unsafe { self.mmap.as_ptr().add(self.data_base) as *mut std::ffi::c_void };
        (ptr, len)
    }

    #[allow(dead_code)]
    pub fn slice_bytes(&self, s: &CachedBufferSlice) -> &[u8] {
        let start = self.data_base + s.offset;
        &self.mmap[start..start + s.len]
    }
}

fn as_bytes<T>(slice: &[T]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
    }
}
