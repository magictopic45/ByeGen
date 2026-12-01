//! LongCat-Video-Avatar 1.6 DiT (48 single-stream blocks) on the WGSL kernels,
//! with layer offloading: block weights are streamed from the mmap to the GPU
//! when needed and evicted when the resident budget is exceeded.

use crate::gpu::{Buf, Gpu};
use crate::ops::*;
use crate::weights::{Dtype, Store, bf16_to_f32};
use anyhow::{Result, bail};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

pub const C: usize = 4096;
const HEADS: usize = 32;
const HD: usize = 128;
const FFN: usize = 11008;
pub const DEPTH: usize = 48;
const AUDIO_TOKENS: usize = 32;
const AUDIO_DIM: usize = 768;
pub const TEXT_LEN: usize = 512;

/// Runtime LoRA side-path: `y += mult * alpha * up(down(x))`.
struct Lora {
    down: Buf,
    ups: Vec<Buf>,
    rank: usize,
    in_dim: usize,
    out_each: usize,
    alpha: f32,
}

impl Lora {
    /// Not every linear has an adapter (7 targets per block).
    fn exists(st: &Store, module: &str) -> bool {
        st.has(&format!("lora___lorahyphen___{}.lora_down.weight", module.replace('.', "___lorahyphen___")))
    }
    fn load(gpu: &Gpu, st: &Store, module: &str) -> Result<Lora> {
        let key = format!("lora___lorahyphen___{}", module.replace('.', "___lorahyphen___"));
        let down = st.get(&format!("{key}.lora_down.weight"))?;
        if down.dtype != Dtype::BF16 {
            bail!("{module}: LoRA must be bf16");
        }
        let mut ups = Vec::new();
        let mut out_each = 0;
        if st.has(&format!("{key}.lora_up.weight")) {
            let u = st.get(&format!("{key}.lora_up.weight"))?;
            out_each = u.shape[0];
            ups.push(gpu.upload_raw(u.data));
        } else {
            let mut i = 0;
            while st.has(&format!("{key}.lora_up.blocks.{i}.weight")) {
                let u = st.get(&format!("{key}.lora_up.blocks.{i}.weight"))?;
                out_each = u.shape[0];
                ups.push(gpu.upload_raw(u.data));
                i += 1;
            }
        }
        if ups.is_empty() {
            bail!("{module}: LoRA has no up projection");
        }
        let alpha = st.f32(&format!("{key}.alpha_scale")).map(|v| v[0]).unwrap_or(1.0);
        Ok(Lora { rank: down.shape[0] / ups.len(), in_dim: down.shape[1], down: gpu.upload_raw(down.data), ups, out_each, alpha })
    }
    fn bytes(&self) -> u64 {
        self.down.bytes() + self.ups.iter().map(|u| u.bytes()).sum::<u64>()
    }
}

/// Quantized linear plus its (optional) LoRA adapters with their multipliers.
struct LLin {
    base: QLin,
    loras: Vec<(Lora, f32)>,
}

impl LLin {
    fn apply(&self, gpu: &Gpu, pre: &Prepped, y: &Buf, y_off: usize, y_row0: usize) {
        qlinear(gpu, pre, &self.base, y, y_off, y_row0, false);
        for (lo, mult) in &self.loras {
            let r = lo.rank * lo.ups.len();
            let mid = gpu.alloc(pre.n, r);
            dlinear_raw(gpu, pre, 0, lo.in_dim, &lo.down, r, None, &mid, 0, 0, false, 1.0);
            let pm = prep(gpu, &mid, 0, r, 0, pre.n);
            for (i, up) in lo.ups.iter().enumerate() {
                dlinear_raw(gpu, &pm, i * lo.rank, lo.rank, up, lo.out_each, None, y, y_off + i * lo.out_each, y_row0, true, mult * lo.alpha);
            }
        }
    }
}

struct Block {
    qkv: LLin,
    attn_proj: LLin,
    c_q: LLin,
    c_kv: LLin,
    c_proj: LLin,
    a_q: QLin,
    a_kv: QLin,
    a_proj: QLin,
    w1: LLin,
    w2: LLin,
    w3: LLin,
    attn_qn: Buf,
    attn_kn: Buf,
    c_qn: Buf,
    c_kn: Buf,
    a_qn: Buf,
    a_kn: Buf,
    pre_crs: (Buf, Buf),
    pre_vid: (Buf, Buf),
    lora_tag: u32,
    bytes: u64,
}

/// Which LoRAs are active, with their multipliers (index into `Dit::loras`).
#[derive(Clone, PartialEq)]
pub struct LoraMix(pub Vec<(usize, f32)>);

impl LoraMix {
    fn tag(&self) -> u32 {
        self.0.iter().fold(17u32, |h, (i, m)| h.wrapping_mul(31).wrapping_add(*i as u32 + 1).wrapping_mul(31).wrapping_add(m.to_bits()))
    }
}

/// Per-step conditioning of the transformer.
pub struct Cond<'a> {
    /// `[TEXT_LEN, C]` caption features after the caption embedder (padding rows zeroed).
    pub text: &'a Buf,
    /// `[T_lat * 32, 768]` audio context tokens.
    pub audio: &'a Buf,
    /// Leading clean latent frames (run at timestep 0).
    pub num_cond: usize,
    /// Video continuation: the first latent is the reference image, placed at this temporal RoPE index.
    pub ref_index: Option<usize>,
}

#[derive(Clone, Debug)]
pub enum BlockEvent {
    /// Block weights streamed from disk to the GPU (bytes).
    Streamed { block: usize, bytes: u64 },
    Done { block: usize },
}

pub struct Dit {
    gpu: Arc<Gpu>,
    st: Store,
    loras: Vec<Store>,
    blocks: Vec<Option<Block>>,
    lru: Vec<usize>,
    pub budget_bytes: u64,
    pub resident_bytes: u64,
    x_embed: DLin,
    y0: DLin,
    y1: DLin,
    final_lin: DLin,
    ap1: QLin,
    ap1_vf: QLin,
    ap2: QLin,
    ap3: QLin,
    ap_norm: (Buf, Buf),
    t_cache: HashMap<u32, Vec<f32>>,
    ada_cache: HashMap<(usize, u32), Arc<Vec<f32>>>,
    rope_cache: HashMap<(usize, usize, usize, Option<usize>), Buf>,
}

fn vec_buf(gpu: &Gpu, st: &Store, name: &str) -> Result<Buf> {
    let v = st.f32(name)?;
    Ok(gpu.upload_f32(&v, 1, v.len()))
}

impl Dit {
    pub fn open(gpu: Arc<Gpu>, dir: &Path, lora_files: &[std::path::PathBuf], budget_bytes: u64) -> Result<Dit> {
        let st = Store::open_dir(dir)?;
        let loras = lora_files.iter().map(|p| Store::open(std::slice::from_ref(p))).collect::<Result<Vec<_>>>()?;
        let g = &*gpu;
        Ok(Dit {
            x_embed: DLin::load(g, &st, "x_embedder.proj")?,
            y0: DLin::load(g, &st, "y_embedder.y_proj.0")?,
            y1: DLin::load(g, &st, "y_embedder.y_proj.2")?,
            final_lin: DLin::load(g, &st, "final_layer.linear")?,
            ap1: QLin::load(g, &st, "audio_proj.proj1")?,
            ap1_vf: QLin::load(g, &st, "audio_proj.proj1_vf")?,
            ap2: QLin::load(g, &st, "audio_proj.proj2")?,
            ap3: QLin::load(g, &st, "audio_proj.proj3")?,
            ap_norm: (vec_buf(g, &st, "audio_proj.norm.weight")?, vec_buf(g, &st, "audio_proj.norm.bias")?),
            blocks: (0..DEPTH).map(|_| None).collect(),
            lru: Vec::new(),
            budget_bytes,
            resident_bytes: 0,
            t_cache: HashMap::new(),
            ada_cache: HashMap::new(),
            rope_cache: HashMap::new(),
            gpu,
            st,
            loras,
        })
    }

    // ---- weight streaming ---------------------------------------------------

    fn load_loras(&self, i: usize, module: &str, mix: &LoraMix) -> Result<Vec<(Lora, f32)>> {
        mix.0
            .iter()
            .filter(|(li, m)| *m != 0.0 && Lora::exists(&self.loras[*li], &format!("blocks.{i}.{module}")))
            .map(|(li, m)| Ok((Lora::load(&self.gpu, &self.loras[*li], &format!("blocks.{i}.{module}"))?, *m)))
            .collect()
    }

    fn load_block(&self, i: usize, mix: &LoraMix) -> Result<Block> {
        let (g, st) = (&*self.gpu, &self.st);
        let p = |s: &str| format!("blocks.{i}.{s}");
        let ll = |m: &str| -> Result<LLin> { Ok(LLin { base: QLin::load(g, st, &p(m))?, loras: self.load_loras(i, m, mix)? }) };
        let mut b = Block {
            qkv: ll("attn.qkv")?,
            attn_proj: ll("attn.proj")?,
            c_q: ll("cross_attn.q_linear")?,
            c_kv: ll("cross_attn.kv_linear")?,
            c_proj: ll("cross_attn.proj")?,
            a_q: QLin::load(g, st, &p("audio_cross_attn.q_linear"))?,
            a_kv: QLin::load(g, st, &p("audio_cross_attn.kv_linear"))?,
            a_proj: QLin::load(g, st, &p("audio_cross_attn.proj"))?,
            w1: ll("ffn.w1")?,
            w2: ll("ffn.w2")?,
            w3: ll("ffn.w3")?,
            attn_qn: vec_buf(g, st, &p("attn.q_norm.weight"))?,
            attn_kn: vec_buf(g, st, &p("attn.k_norm.weight"))?,
            c_qn: vec_buf(g, st, &p("cross_attn.q_norm.weight"))?,
            c_kn: vec_buf(g, st, &p("cross_attn.k_norm.weight"))?,
            a_qn: vec_buf(g, st, &p("audio_cross_attn.q_norm.weight"))?,
            a_kn: vec_buf(g, st, &p("audio_cross_attn.k_norm.weight"))?,
            pre_crs: (vec_buf(g, st, &p("pre_crs_attn_norm.weight"))?, vec_buf(g, st, &p("pre_crs_attn_norm.bias"))?),
            pre_vid: (vec_buf(g, st, &p("pre_video_crs_attn_norm.weight"))?, vec_buf(g, st, &p("pre_video_crs_attn_norm.bias"))?),
            lora_tag: mix.tag(),
            bytes: 0,
        };
        let ll_bytes = |l: &LLin| l.base.bytes() + l.loras.iter().map(|(lo, _)| lo.bytes()).sum::<u64>();
        b.bytes = [&b.qkv, &b.attn_proj, &b.c_q, &b.c_kv, &b.c_proj, &b.w1, &b.w2, &b.w3].iter().map(|l| ll_bytes(l)).sum::<u64>()
            + b.a_q.bytes()
            + b.a_kv.bytes()
            + b.a_proj.bytes();
        Ok(b)
    }

    /// Make block `i` resident with the right LoRAs; returns the bytes streamed (0 if cached).
    fn ensure_block(&mut self, i: usize, mix: &LoraMix) -> Result<u64> {
        if let Some(b) = &self.blocks[i] {
            if b.lora_tag == mix.tag() {
                self.lru.retain(|&x| x != i);
                self.lru.push(i);
                return Ok(0);
            }
            // Same base weights, different adapters (DMD → OPSD at step 5): swap the LoRAs only.
            let mut blk = self.blocks[i].take().unwrap();
            let before = blk.bytes;
            let mut added = 0u64;
            for (name, l) in [("attn.qkv", &mut blk.qkv), ("attn.proj", &mut blk.attn_proj), ("cross_attn.q_linear", &mut blk.c_q), ("cross_attn.kv_linear", &mut blk.c_kv), ("cross_attn.proj", &mut blk.c_proj), ("ffn.w1", &mut blk.w1), ("ffn.w2", &mut blk.w2), ("ffn.w3", &mut blk.w3)] {
                blk.bytes -= l.loras.iter().map(|(lo, _)| lo.bytes()).sum::<u64>();
                l.loras = self.load_loras(i, name, mix)?;
                let nb = l.loras.iter().map(|(lo, _)| lo.bytes()).sum::<u64>();
                blk.bytes += nb;
                added += nb;
            }
            blk.lora_tag = mix.tag();
            self.resident_bytes = self.resident_bytes - before + blk.bytes;
            self.blocks[i] = Some(blk);
            self.lru.retain(|&x| x != i);
            self.lru.push(i);
            return Ok(added);
        }
        let blk = self.load_block(i, mix)?;
        let bytes = blk.bytes;
        while self.resident_bytes + bytes > self.budget_bytes && !self.lru.is_empty() {
            let victim = self.lru.remove(0);
            if let Some(v) = self.blocks[victim].take() {
                self.resident_bytes -= v.bytes;
            }
        }
        self.resident_bytes += bytes;
        self.blocks[i] = Some(blk);
        self.lru.push(i);
        Ok(bytes)
    }

    pub fn evict_all(&mut self) {
        for b in self.blocks.iter_mut() {
            *b = None;
        }
        self.lru.clear();
        self.resident_bytes = 0;
    }

    // ---- CPU side: timestep embedding and AdaLN tables ----------------------

    fn t_embed(&mut self, t: f32) -> Result<Vec<f32>> {
        if let Some(v) = self.t_cache.get(&t.to_bits()) {
            return Ok(v.clone());
        }
        let half = 128;
        let mut f = vec![0f32; 256];
        for i in 0..half {
            let a = t * (-(10000f32.ln()) * i as f32 / half as f32).exp();
            f[i] = a.cos();
            f[half + i] = a.sin();
        }
        let h = dense_cpu(&self.st, "t_embedder.mlp.0", &f)?;
        let h: Vec<f32> = h.iter().map(|&x| silu(x)).collect();
        let out = dense_cpu(&self.st, "t_embedder.mlp.2", &h)?;
        self.t_cache.insert(t.to_bits(), out.clone());
        Ok(out)
    }

    /// `Linear(SiLU(t_emb))` of an AdaLN head, cached per (layer, timestep).
    fn ada(&mut self, layer: usize, name: &str, t: f32) -> Result<Arc<Vec<f32>>> {
        let key = (layer, t.to_bits());
        if let Some(v) = self.ada_cache.get(&key) {
            return Ok(v.clone());
        }
        let te: Vec<f32> = self.t_embed(t)?.iter().map(|&x| silu(x)).collect();
        let v = Arc::new(dense_cpu(&self.st, name, &te)?);
        self.ada_cache.insert(key, v.clone());
        Ok(v)
    }

    /// Per-frame table `[T, width]` taking `cols` of the AdaLN output: cond frames use t=0.
    fn frame_table(&self, t_lat: usize, num_cond: usize, zero: &[f32], noise: &[f32], cols: std::ops::Range<usize>) -> Buf {
        let w = cols.len();
        let mut v = Vec::with_capacity(t_lat * w);
        for f in 0..t_lat {
            v.extend_from_slice(&(if f < num_cond { zero } else { noise })[cols.clone()]);
        }
        self.gpu.upload_f32(&v, t_lat, w)
    }

    fn rope(&mut self, grid: (usize, usize, usize), ref_index: Option<usize>) -> Buf {
        let key = (grid.0, grid.1, grid.2, ref_index);
        if let Some(b) = self.rope_cache.get(&key) {
            return b.clone();
        }
        let (t, h, w) = grid;
        let dim_t = HD - 4 * (HD / 6);
        let dim_hw = 2 * (HD / 6);
        let freqs = |dim: usize| -> Vec<f64> { (0..dim / 2).map(|i| 1.0 / 10000f64.powf((2 * i) as f64 / dim as f64)).collect() };
        let (ft, fh) = (freqs(dim_t), freqs(dim_hw));
        let mut cs = vec![0f32; t * h * w * HD];
        cs.par_chunks_mut(HD).enumerate().for_each(|(n, row)| {
            let (ti, hi, wi) = (n / (h * w), (n / w) % h, n % w);
            let tpos = match ref_index {
                Some(r) => if ti == 0 { r as f64 } else { (ti - 1) as f64 },
                None => ti as f64,
            };
            let mut o = 0;
            for (pos, fr) in [(tpos, &ft), (hi as f64, &fh), (wi as f64, &fh)] {
                for f in fr.iter() {
                    let a = pos * f;
                    row[o] = a.cos() as f32;
                    row[o + 1] = a.sin() as f32;
                    o += 2;
                }
            }
        });
        let b = self.gpu.upload_f32(&cs, t * h * w, HD);
        self.rope_cache.clear();
        self.rope_cache.insert(key, b.clone());
        b
    }

    // ---- conditioning ---------------------------------------------------------

    /// Caption embedder: umT5 features `[len, 4096]` → `[TEXT_LEN, C]`, padding rows zero.
    pub fn embed_text(&self, feats: &[f32], len: usize) -> Buf {
        let g = &*self.gpu;
        let mut padded = vec![0f32; TEXT_LEN * C];
        padded[..len * C].copy_from_slice(&feats[..len * C]);
        let x = g.upload_f32(&padded, TEXT_LEN, C);
        let h = g.alloc(TEXT_LEN, C);
        dlinear(g, &prep(g, &x, 0, C, 0, TEXT_LEN), &self.y0, &h, 0, 0, false);
        ew(g, Ew::GeluTanh, &h, 0, None, TEXT_LEN, 0.0);
        let y = g.alloc(TEXT_LEN, C);
        dlinear(g, &prep(g, &h, 0, C, 0, TEXT_LEN), &self.y1, &y, 0, 0, false);
        if len < TEXT_LEN {
            ew(g, Ew::Scale, &y, len, None, TEXT_LEN - len, 0.0);
        }
        y
    }

    /// AudioProjModel: per-video-frame windows `[frames, 5, 5, 1280]` → `[T_lat*32, 768]`
    /// context tokens. With `with_ref`, the first latent's tokens are duplicated in front
    /// (reference-image latent of a continuation segment).
    pub fn audio_tokens(&self, win: &[f32], frames: usize, with_ref: bool) -> Buf {
        let g = &*self.gpu;
        let fsz = 5 * 5 * 1280; // one frame: W=5 windows x S=5 groups x 1280
        let ws = 5 * 1280; // one window token
        assert_eq!(win.len(), frames * fsz);
        let n_t = (frames - 1) / 4;
        let first = g.upload_f32(&win[..fsz], 1, fsz);
        // Later frames, 4 per latent: first sub-frame keeps window tokens 0..=2, the two
        // middle ones their centre token, the last one tokens 2..5  → 8 tokens.
        let mut vf = Vec::with_capacity(n_t * 8 * ws);
        for gi in 0..n_t {
            let fr = |k: usize| &win[(1 + gi * 4 + k) * fsz..(2 + gi * 4 + k) * fsz];
            vf.extend_from_slice(&fr(0)[..3 * ws]);
            vf.extend_from_slice(&fr(1)[2 * ws..3 * ws]);
            vf.extend_from_slice(&fr(2)[2 * ws..3 * ws]);
            vf.extend_from_slice(&fr(3)[2 * ws..5 * ws]);
        }
        let t_lat = n_t + 1;
        let a = g.alloc(t_lat, 512);
        qlinear(g, &prep(g, &first, 0, fsz, 0, 1), &self.ap1, &a, 0, 0, false);
        if n_t > 0 {
            let vfb = g.upload_f32(&vf, n_t, 8 * ws);
            qlinear(g, &prep(g, &vfb, 0, 8 * ws, 0, n_t), &self.ap1_vf, &a, 0, 1, false);
        }
        ew(g, Ew::Relu, &a, 0, None, t_lat, 0.0);
        let b = g.alloc(t_lat, 512);
        qlinear(g, &prep(g, &a, 0, 512, 0, t_lat), &self.ap2, &b, 0, 0, false);
        ew(g, Ew::Relu, &b, 0, None, t_lat, 0.0);
        let c = g.alloc(t_lat, AUDIO_TOKENS * AUDIO_DIM);
        qlinear(g, &prep(g, &b, 0, 512, 0, t_lat), &self.ap3, &c, 0, 0, false);
        let cv = c.view(t_lat * AUDIO_TOKENS, AUDIO_DIM);
        let extra = with_ref as usize;
        let out = g.alloc((t_lat + extra) * AUDIO_TOKENS, AUDIO_DIM);
        norm(g, &cv, 0, &out, extra * AUDIO_TOKENS, t_lat * AUDIO_TOKENS, NormOpts { eps: 1e-5, weight: Some(&self.ap_norm.0), bias: Some(&self.ap_norm.1), ..Default::default() });
        if with_ref {
            let tmp = g.alloc(AUDIO_TOKENS, AUDIO_DIM);
            g.copy_rows(&out, AUDIO_TOKENS, &tmp, 0, AUDIO_TOKENS);
            g.copy_rows(&tmp, 0, &out, 0, AUDIO_TOKENS);
        }
        out
    }

    // ---- forward --------------------------------------------------------------

    /// One denoiser evaluation. `latents` is `[16, T, H, W]` (channel-first), returns the same shape.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        latents: &[f32],
        (t_lat, h_lat, w_lat): (usize, usize, usize),
        timestep: f32,
        cond: &Cond,
        mix: &LoraMix,
        on_block: &mut dyn FnMut(BlockEvent) -> bool,
    ) -> Result<Vec<f32>> {
        let gpu = self.gpu.clone();
        let g = &*gpu;
        let (nh, nw) = (h_lat / 2, w_lat / 2);
        let tpf = nh * nw;
        let n = t_lat * tpf;
        let ncl = cond.num_cond;
        let ncl_rows = ncl * tpf;
        let nn = n - ncl_rows;
        let t_noise = t_lat - ncl;
        assert_eq!(latents.len(), 16 * t_lat * h_lat * w_lat);
        assert_eq!(cond.audio.rows, t_lat * AUDIO_TOKENS);

        // Patchify on the CPU, embed on the GPU.
        let mut patches = vec![0f32; n * 64];
        patches.par_chunks_mut(64).enumerate().for_each(|(tok, p)| {
            let (ti, i, j) = (tok / tpf, (tok / nw) % nh, tok % nw);
            for kh in 0..2 {
                for kw in 0..2 {
                    for c in 0..16 {
                        p[(kh * 2 + kw) * 16 + c] = latents[((c * t_lat + ti) * h_lat + 2 * i + kh) * w_lat + 2 * j + kw];
                    }
                }
            }
        });
        let pb = g.upload_f32(&patches, n, 64);
        let x = g.alloc(n, C);
        dlinear(g, &prep(g, &pb, 0, 64, 0, n), &self.x_embed, &x, 0, 0, false);
        dbg(g, "x_embed", &x, n);
        dbg(g, "text", cond.text, 64);
        dbg(g, "audio", cond.audio, cond.audio.rows);

        let cs = self.rope((t_lat, nh, nw), cond.ref_index);
        let (seg_a, seg_b) = if ncl > 1 { (tpf, ncl_rows) } else { (0, ncl_rows) };

        for i in 0..DEPTH {
            let streamed = self.ensure_block(i, mix)?;
            if streamed > 0 && !on_block(BlockEvent::Streamed { block: i, bytes: streamed }) {
                bail!("{}", crate::i18n::tr("p.cancelled"));
            }
            let ada0 = self.ada(i, &format!("blocks.{i}.adaLN_modulation.1"), 0.0)?;
            let ada1 = self.ada(i, &format!("blocks.{i}.adaLN_modulation.1"), timestep)?;
            let aada = self.ada(i + 1000, &format!("blocks.{i}.audio_adaLN_modulation.1"), timestep)?;
            let mod1 = self.frame_table(t_lat, ncl, &ada0, &ada1, 0..2 * C);
            let g1 = self.frame_table(t_lat, ncl, &ada0, &ada1, 2 * C..3 * C);
            let mod2 = self.frame_table(t_lat, ncl, &ada0, &ada1, 3 * C..5 * C);
            let g2 = self.frame_table(t_lat, ncl, &ada0, &ada1, 5 * C..6 * C);
            let amod = self.frame_table(t_lat, 0, &aada, &aada, 0..2 * C);
            let ag = self.frame_table(t_lat, 0, &aada, &aada, 2 * C..3 * C);
            let b = self.blocks[i].as_ref().unwrap();

            // 1. self-attention
            let xm = g.alloc(n, C);
            norm(g, &x, 0, &xm, 0, n, NormOpts { modulate: Some((&mod1, tpf, 0)), ..Default::default() });
            let qkv = g.alloc(n, 3 * C);
            b.qkv.apply(g, &prep(g, &xm, 0, C, 0, n), &qkv, 0, 0);
            if i == 0 { dbg(g, "b0 xm(mod1)", &xm, n); dbg(g, "b0 qkv", &qkv, n); }
            headnorm(g, &qkv, 0, n, 0, HEADS, HD, &b.attn_qn, Some((&cs, 0)));
            headnorm(g, &qkv, 0, n, C, HEADS, HD, &b.attn_kn, Some((&cs, 0)));
            if i == 0 { dbg(g, "b0 qkv normed", &qkv, n); }
            let att = g.alloc(n, C);
            let scale = (HD as f32).powf(-0.5);
            attention(g, Attn { q: &qkv, q_off: 0, q_row0: 0, nq: n, kv: &qkv, k_off: C, v_off: 2 * C, nk: n, heads: HEADS, d: HD, scale, mode: AttnMode::Segments { a: seg_a, b: seg_b }, bias: None, out: &att, o_row0: 0 });
            drop(qkv);
            let prj = g.alloc(n, C);
            b.attn_proj.apply(g, &prep(g, &att, 0, C, 0, n), &prj, 0, 0);
            if i == 0 { dbg(g, "b0 att", &att, n); dbg(g, "b0 attn_proj", &prj, n); }
            gate_add(g, &x, 0, &prj, 0, n, Some((&g1, tpf)));
            if i == 0 { dbg(g, "b0 x after self", &x, n); }

            if nn > 0 {
                // 2. text cross-attention (noise tokens only)
                norm(g, &x, 0, &xm, 0, n, NormOpts { weight: Some(&b.pre_crs.0), bias: Some(&b.pre_crs.1), ..Default::default() });
                let qc = g.alloc(nn, C);
                b.c_q.apply(g, &prep(g, &xm, 0, C, ncl_rows, nn), &qc, 0, 0);
                let kvt = g.alloc(TEXT_LEN, 2 * C);
                b.c_kv.apply(g, &prep(g, cond.text, 0, C, 0, TEXT_LEN), &kvt, 0, 0);
                headnorm(g, &qc, 0, nn, 0, HEADS, HD, &b.c_qn, None);
                headnorm(g, &kvt, 0, TEXT_LEN, 0, HEADS, HD, &b.c_kn, None);
                attention(g, Attn { q: &qc, q_off: 0, q_row0: 0, nq: nn, kv: &kvt, k_off: 0, v_off: C, nk: TEXT_LEN, heads: HEADS, d: HD, scale, mode: AttnMode::All, bias: None, out: &att, o_row0: 0 });
                b.c_proj.apply(g, &prep(g, &att, 0, C, 0, nn), &prj, 0, 0);
                gate_add(g, &x, ncl_rows, &prj, 0, nn, None);
                if i == 0 { dbg(g, "b0 x after text", &x, n); }

                // 3. audio cross-attention: each frame attends to its own 32 audio tokens
                norm(g, &x, 0, &xm, 0, n, NormOpts { weight: Some(&b.pre_vid.0), bias: Some(&b.pre_vid.1), ..Default::default() });
                qlinear(g, &prep(g, &xm, 0, C, ncl_rows, nn), &b.a_q, &qc, 0, 0, false);
                let na = t_noise * AUDIO_TOKENS;
                let kva = g.alloc(na, 2 * C);
                qlinear(g, &prep(g, cond.audio, 0, AUDIO_DIM, ncl * AUDIO_TOKENS, na), &b.a_kv, &kva, 0, 0, false);
                headnorm(g, &qc, 0, nn, 0, HEADS, HD, &b.a_qn, None);
                headnorm(g, &kva, 0, na, 0, HEADS, HD, &b.a_kn, None);
                attention(g, Attn { q: &qc, q_off: 0, q_row0: 0, nq: nn, kv: &kva, k_off: 0, v_off: C, nk: na, heads: HEADS, d: HD, scale, mode: AttnMode::PerFrame { tpf, m: AUDIO_TOKENS }, bias: None, out: &att, o_row0: 0 });
                qlinear(g, &prep(g, &att, 0, C, 0, nn), &b.a_proj, &prj, 0, 0, false);
                norm(g, &prj, 0, &xm, 0, nn, NormOpts { modulate: Some((&amod, tpf, ncl_rows)), ..Default::default() });
                gate_add(g, &x, ncl_rows, &xm, 0, nn, Some((&ag, tpf)));
                if i == 0 { dbg(g, "b0 x after audio", &x, n); }
            }
            drop(att);

            // 4. SwiGLU feed-forward
            norm(g, &x, 0, &xm, 0, n, NormOpts { modulate: Some((&mod2, tpf, 0)), ..Default::default() });
            let (h1, h3) = (g.alloc(n, FFN), g.alloc(n, FFN));
            {
                let pre = prep(g, &xm, 0, C, 0, n);
                b.w1.apply(g, &pre, &h1, 0, 0);
                b.w3.apply(g, &pre, &h3, 0, 0);
            }
            ew(g, Ew::SiluMul, &h1, 0, Some((&h3, 0)), n, 0.0);
            drop(h3);
            b.w2.apply(g, &prep(g, &h1, 0, FFN, 0, n), &prj, 0, 0);
            gate_add(g, &x, 0, &prj, 0, n, Some((&g2, tpf)));
            if i == 0 { dbg(g, "b0 xm(mod2)", &xm, n); dbg(g, "b0 h1 (silu*w3)", &h1, n); dbg(g, "b0 ffn out", &prj, n); dbg(g, "b0 gate2", &g2, t_lat); }
            if i < 3 || i % 8 == 7 { dbg(g, &format!("x after block {i}"), &x, n); dbg(g, &format!("  cond frame rows {i}"), &x, tpf); }

            g.wait();
            if !on_block(BlockEvent::Done { block: i }) {
                bail!("{}", crate::i18n::tr("p.cancelled"));
            }
        }

        // Final layer
        let f0 = self.ada(2000, "final_layer.adaLN_modulation.1", 0.0)?;
        let f1 = self.ada(2000, "final_layer.adaLN_modulation.1", timestep)?;
        let fm = self.frame_table(t_lat, ncl, &f0, &f1, 0..2 * C);
        let xm = g.alloc(n, C);
        norm(g, &x, 0, &xm, 0, n, NormOpts { modulate: Some((&fm, tpf, 0)), ..Default::default() });
        let out = g.alloc(n, 64);
        dlinear(g, &prep(g, &xm, 0, C, 0, n), &self.final_lin, &out, 0, 0, false);
        dbg(g, "final xm", &xm, n);
        dbg(g, "pred", &out, n);
        let o = g.read(&out);

        // Unpatchify: token features are [kh, kw, c].
        let mut res = vec![0f32; 16 * t_lat * h_lat * w_lat];
        for tok in 0..n {
            let (ti, i, j) = (tok / tpf, (tok / nw) % nh, tok % nw);
            for kh in 0..2 {
                for kw in 0..2 {
                    for c in 0..16 {
                        res[((c * t_lat + ti) * h_lat + 2 * i + kh) * w_lat + 2 * j + kw] = o[tok * 64 + (kh * 2 + kw) * 16 + c];
                    }
                }
            }
        }
        Ok(res)
    }
}

/// Debug: print mean / rms / non-finite count of a buffer when BYEGEN_DEBUG is set.
pub fn dbg(gpu: &Gpu, what: &str, b: &Buf, rows: usize) {
    if std::env::var("BYEGEN_DEBUG").is_err() {
        return;
    }
    let v = gpu.read_rows(b, 0, rows);
    let bad = v.iter().filter(|x| !x.is_finite()).count();
    let n = v.len() as f64;
    let mean = v.iter().filter(|x| x.is_finite()).map(|&x| x as f64).sum::<f64>() / n;
    let rms = (v.iter().filter(|x| x.is_finite()).map(|&x| (x as f64).powi(2)).sum::<f64>() / n).sqrt();
    let mx = v.iter().filter(|x| x.is_finite()).fold(0f32, |m, x| m.max(x.abs()));
    eprintln!("    [dbg] {what:<22} mean {mean:+.4} rms {rms:.4} max {mx:.3} non-finite {bad}/{}", v.len());
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `W·x + b` on the CPU (all cores), reading the weight straight from the mmap.
fn dense_cpu(st: &Store, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let w = st.get(&format!("{name}.weight"))?;
    let bias = st.f32(&format!("{name}.bias"))?;
    let (out, inp) = (w.shape[0], w.shape[1]);
    assert_eq!(inp, x.len());
    let mut y = vec![0f32; out];
    match w.dtype {
        Dtype::F32 => y.par_iter_mut().enumerate().for_each(|(o, y)| {
            let row = &w.data[o * inp * 4..(o + 1) * inp * 4];
            let mut s = 0f32;
            for (c, xv) in row.chunks_exact(4).zip(x) {
                s += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * xv;
            }
            *y = s + bias[o];
        }),
        Dtype::BF16 => y.par_iter_mut().enumerate().for_each(|(o, y)| {
            let row = &w.data[o * inp * 2..(o + 1) * inp * 2];
            let mut s = 0f32;
            for (c, xv) in row.chunks_exact(2).zip(x) {
                s += bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) * xv;
            }
            *y = s + bias[o];
        }),
        _ => bail!("{name}: unsupported dtype for a CPU linear"),
    }
    Ok(y)
}
