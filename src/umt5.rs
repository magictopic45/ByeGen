//! umT5-XXL text encoder (24 blocks, bf16), streamed block by block.
//! Only the real tokens are encoded: padded positions are masked out of the
//! attention in the reference and zeroed afterwards, so they never matter.

use crate::gpu::Gpu;
use crate::ops::*;
use crate::weights::Store;
use anyhow::{Result, anyhow, bail};
use std::path::Path;

const DIM: usize = 4096;
const HEADS: usize = 64;
const FF: usize = 10240;
const BLOCKS: usize = 24;
const BUCKETS: usize = 32;

pub fn tokenize(tokenizer_json: &Path, prompt: &str, max_len: usize) -> Result<Vec<u32>> {
    let tok = tokenizers::Tokenizer::from_file(tokenizer_json).map_err(|e| anyhow!("tokenizer: {e}"))?;
    let enc = tok.encode(prompt, true).map_err(|e| anyhow!("tokenize: {e}"))?;
    let mut ids = enc.get_ids().to_vec();
    if ids.len() > max_len {
        ids.truncate(max_len);
        ids[max_len - 1] = 1; // </s>
    }
    if ids.is_empty() {
        bail!("{}", crate::i18n::tr("e.empty_prompt"));
    }
    Ok(ids)
}

fn bucket(rel: i64) -> usize {
    let nb = (BUCKETS / 2) as i64;
    let mut b = if rel > 0 { nb } else { 0 };
    let r = rel.abs();
    let max_exact = nb / 2;
    b += if r < max_exact {
        r
    } else {
        let v = max_exact + ((r as f32 / max_exact as f32).ln() / (128.0 / max_exact as f32).ln() * (nb - max_exact) as f32) as i64;
        v.min(nb - 1)
    };
    b as usize
}

/// Returns the encoder output for the given tokens: `[len, 4096]`.
pub fn encode(gpu: &Gpu, dir: &Path, ids: &[u32], on_block: &mut dyn FnMut(usize, usize) -> bool) -> Result<Vec<f32>> {
    let st = Store::open_dir(dir)?;
    let l = ids.len();
    let emb = st.get("token_embedding.weight")?;
    let mut x0 = Vec::with_capacity(l * DIM);
    for &id in ids {
        x0.extend(emb.row_f32(id as usize));
    }
    let x = gpu.upload_f32(&x0, l, DIM);
    let rms = |w: &crate::gpu::Buf, src: &crate::gpu::Buf, dst: &crate::gpu::Buf| {
        norm(gpu, src, 0, dst, 0, l, NormOpts { kind: NormKind::Rms, eps: 1e-6, weight: Some(w), ..Default::default() });
    };
    let vecb = |name: &str| -> Result<crate::gpu::Buf> {
        let v = st.f32(name)?;
        Ok(gpu.upload_f32(&v, 1, v.len()))
    };
    for b in 0..BLOCKS {
        let p = format!("blocks.{b}");
        // per-block relative position bias [heads, l, l]
        let table = st.f32(&format!("{p}.pos_embedding.embedding.weight"))?; // [buckets, heads]
        let mut bias = vec![0f32; HEADS * l * l];
        for h in 0..HEADS {
            for q in 0..l {
                for k in 0..l {
                    bias[(h * l + q) * l + k] = table[bucket(k as i64 - q as i64) * HEADS + h];
                }
            }
        }
        let biasb = gpu.upload_f32(&bias, HEADS * l, l);
        let xn = gpu.alloc(l, DIM);
        rms(&vecb(&format!("{p}.norm1.weight"))?, &x, &xn);
        let qkv = gpu.alloc(l, 3 * DIM);
        {
            let pre = prep(gpu, &xn, 0, DIM, 0, l);
            for (i, n) in ["q", "k", "v"].iter().enumerate() {
                dlinear(gpu, &pre, &DLin::load_named(gpu, &st, &format!("{p}.attn.{n}.weight"), None)?, &qkv, i * DIM, 0, false);
            }
        }
        let att = gpu.alloc(l, DIM);
        attention(gpu, Attn { q: &qkv, q_off: 0, q_row0: 0, nq: l, kv: &qkv, k_off: DIM, v_off: 2 * DIM, nk: l, heads: HEADS, d: DIM / HEADS, scale: 1.0, mode: AttnMode::All, bias: Some(&biasb), out: &att, o_row0: 0 });
        dlinear(gpu, &prep(gpu, &att, 0, DIM, 0, l), &DLin::load_named(gpu, &st, &format!("{p}.attn.o.weight"), None)?, &x, 0, 0, true);
        rms(&vecb(&format!("{p}.norm2.weight"))?, &x, &xn);
        let (f1, fg) = (gpu.alloc(l, FF), gpu.alloc(l, FF));
        {
            let pre = prep(gpu, &xn, 0, DIM, 0, l);
            dlinear(gpu, &pre, &DLin::load_named(gpu, &st, &format!("{p}.ffn.fc1.weight"), None)?, &f1, 0, 0, false);
            dlinear(gpu, &pre, &DLin::load_named(gpu, &st, &format!("{p}.ffn.gate_proj.weight"), None)?, &fg, 0, 0, false);
        }
        ew(gpu, Ew::MulGeluTanh, &f1, 0, Some((&fg, 0)), l, 0.0);
        dlinear(gpu, &prep(gpu, &f1, 0, FF, 0, l), &DLin::load_named(gpu, &st, &format!("{p}.ffn.fc2.weight"), None)?, &x, 0, 0, true);
        crate::dit::dbg(gpu, &format!("umt5 block {b}"), &x, l);
        gpu.wait();
        if !on_block(b + 1, BLOCKS) {
            bail!("{}", crate::i18n::tr("p.cancelled"));
        }
    }
    let out = gpu.alloc(l, DIM);
    rms(&vecb("norm.weight")?, &x, &out);
    Ok(gpu.read(&out))
}
