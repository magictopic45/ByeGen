//! Memory-mapped safetensors reader. Weights stay on disk; tensors are handed
//! out as byte slices and streamed to the GPU only when a layer needs them.

use anyhow::{Context, Result, anyhow, bail};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dtype {
    BF16,
    F16,
    F32,
    U32,
}

struct Entry {
    map: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

pub struct Store {
    maps: Vec<Mmap>,
    index: HashMap<String, Entry>,
}

pub struct View<'a> {
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

impl Store {
    pub fn open(paths: &[PathBuf]) -> Result<Store> {
        let mut maps = Vec::new();
        let mut index = HashMap::new();
        for (mi, path) in paths.iter().enumerate() {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let map = unsafe { Mmap::map(&file)? };
            if map.len() < 8 {
                bail!("{}: truncated file", path.display());
            }
            let hlen = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
            if 8 + hlen > map.len() {
                bail!("{}: truncated header", path.display());
            }
            let header: serde_json::Value = serde_json::from_slice(&map[8..8 + hlen])?;
            let base = 8 + hlen;
            for (name, v) in header.as_object().ok_or_else(|| anyhow!("bad header"))? {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = match v["dtype"].as_str().unwrap_or("") {
                    "BF16" => Dtype::BF16,
                    "F16" => Dtype::F16,
                    "F32" => Dtype::F32,
                    "U32" => Dtype::U32,
                    other => bail!("{name}: unsupported dtype {other}"),
                };
                let shape: Vec<usize> = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                let off = v["data_offsets"].as_array().unwrap();
                let (start, end) = (base + off[0].as_u64().unwrap() as usize, base + off[1].as_u64().unwrap() as usize);
                if end > map.len() {
                    bail!("{}: file is incomplete (tensor {name} runs past the end)", path.display());
                }
                index.insert(name.clone(), Entry { map: mi, dtype, shape, start, end });
            }
            maps.push(map);
        }
        Ok(Store { maps, index })
    }

    /// Open every `*.safetensors` shard of a component directory.
    pub fn open_dir(dir: &Path) -> Result<Store> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("read {}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            bail!("no safetensors in {}", dir.display());
        }
        Store::open(&paths)
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.index.keys()
    }

    pub fn get(&self, name: &str) -> Result<View<'_>> {
        let e = self.index.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        Ok(View { dtype: e.dtype, shape: &e.shape, data: &self.maps[e.map][e.start..e.end] })
    }

    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.get(name)?.to_f32())
    }
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | 0x7f80_0000 | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

impl View<'_> {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn to_f32(&self) -> Vec<f32> {
        match self.dtype {
            Dtype::BF16 => self.data.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            Dtype::F16 => self.data.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            Dtype::F32 => self.data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            Dtype::U32 => self.data.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect(),
        }
    }

    /// One row of a 2-D tensor as f32 (embedding lookups).
    pub fn row_f32(&self, row: usize) -> Vec<f32> {
        let cols = self.shape[1];
        let es = match self.dtype {
            Dtype::BF16 | Dtype::F16 => 2,
            _ => 4,
        };
        let v = View { dtype: self.dtype, shape: &self.shape[1..], data: &self.data[row * cols * es..(row + 1) * cols * es] };
        v.to_f32()
    }
}
