//! Zero-conversion direct `.safetensors` mmap loader -> Metal VRAM.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use memmap2::Mmap;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

pub struct SafetensorsLoader {
    mmaps: Vec<Mmap>,
    pub index: BTreeMap<String, (usize, usize, TensorMeta)>,
}

impl SafetensorsLoader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let mut files = Vec::new();
        if p.is_file() {
            files.push(p.to_path_buf());
        } else {
            let rd = std::fs::read_dir(p).map_err(|e| format!("read_dir failed: {e}"))?;
            for entry in rd.flatten() {
                let ep = entry.path();
                if ep.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                    files.push(ep);
                }
            }
            files.sort();
        }
        if files.is_empty() {
            return Err(format!("No .safetensors files found in {}", p.display()));
        }

        let mut mmaps = Vec::new();
        let mut index = BTreeMap::new();

        for (f_idx, fp) in files.iter().enumerate() {
            let fh = File::open(fp).map_err(|e| format!("open failed: {e}"))?;
            let mm = unsafe { Mmap::map(&fh) }.map_err(|e| format!("mmap failed: {e}"))?;
            let header_len = u64::from_le_bytes(mm[0..8].try_into().unwrap()) as usize;
            let header_str = std::str::from_utf8(&mm[8..8 + header_len])
                .map_err(|e| format!("invalid utf8 header: {e}"))?;
            let raw: serde_json::Value =
                serde_json::from_str(header_str).map_err(|e| format!("json error: {e}"))?;
            let data_base = 8 + header_len;

            if let Some(obj) = raw.as_object() {
                for (k, v) in obj {
                    if k == "__metadata__" {
                        continue;
                    }
                    if let Ok(meta) = serde_json::from_value::<TensorMeta>(v.clone()) {
                        index.insert(k.clone(), (f_idx, data_base, meta));
                    }
                }
            }
            mmaps.push(mm);
        }

        Ok(Self { mmaps, index })
    }

    pub fn bf16_2d_tensors(&self) -> Vec<(String, usize, usize)> {
        self.index
            .iter()
            .filter_map(|(name, (_, _, meta))| {
                if meta.dtype == "BF16" && meta.shape.len() == 2 {
                    Some((name.clone(), meta.shape[0], meta.shape[1]))
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn read_bf16_slice(&self, name: &str) -> &[u16] {
        let (f_idx, data_base, meta) = &self.index[name];
        let [start, end] = meta.data_offsets;
        let bytes = &self.mmaps[*f_idx][data_base + start..data_base + end];
        let (prefix, middle, suffix) = unsafe { bytes.align_to::<u16>() };
        assert!(prefix.is_empty() && suffix.is_empty(), "Unaligned BF16 tensor");
        middle
    }

    /// Read any BF16, F16, or F32 tensor (e.g., norms, biases, conv1d weights) as Vec<f32>.
    pub fn read_f32_vec(&self, name: &str) -> Vec<f32> {
        let (f_idx, data_base, meta) = &self.index[name];
        let [start, end] = meta.data_offsets;
        let bytes = &self.mmaps[*f_idx][data_base + start..data_base + end];
        match meta.dtype.as_str() {
            "F32" => {
                let (p, m, s) = unsafe { bytes.align_to::<f32>() };
                assert!(p.is_empty() && s.is_empty());
                m.to_vec()
            }
            "BF16" => {
                let (p, m, s) = unsafe { bytes.align_to::<u16>() };
                assert!(p.is_empty() && s.is_empty());
                m.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
            }
            "F16" => {
                let (p, m, s) = unsafe { bytes.align_to::<u16>() };
                assert!(p.is_empty() && s.is_empty());
                m.iter().map(|&h| f16_to_f32(h)).collect()
            }
            other => panic!("Unsupported dtype {other} for tensor {name}"),
        }
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}
