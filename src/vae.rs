//! Wan 2.1 causal video VAE (AutoencoderKLWan) on the WGSL kernels.
//! Encoding and decoding are streamed chunk by chunk with the same causal
//! feature caches as the reference, so memory stays bounded and decoded frames
//! can be shown while the rest of the clip is still being produced.

use crate::gpu::{Buf, Gpu};
use crate::ops::*;
use crate::weights::Store;
use anyhow::Result;
use std::path::Path;
use std::sync::Arc;

const MEAN: [f32; 16] = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921];
const STD: [f32; 16] = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160];

enum Slot {
    Empty,
    /// Decoder temporal upsampler has seen its first chunk (which skips the time conv).
    Rep,
    Vol(Vol),
}

struct Caches {
    slots: Vec<Slot>,
    idx: usize,
}

impl Caches {
    fn new() -> Self {
        Caches { slots: Vec::new(), idx: 0 }
    }
    fn next(&mut self) -> &mut Slot {
        if self.idx == self.slots.len() {
            self.slots.push(Slot::Empty);
        }
        self.idx += 1;
        &mut self.slots[self.idx - 1]
    }
}

fn gamma(gpu: &Gpu, st: &Store, name: &str) -> Result<Buf> {
    let v = st.f32(name)?;
    Ok(gpu.upload_f32(&v, 1, v.len()))
}

fn rms(gpu: &Gpu, x: &Vol, g: &Buf, silu: bool) -> Vol {
    let y = Vol::new(gpu, x.t, x.h, x.w, x.c);
    norm(gpu, &x.b, 0, &y.b, 0, x.rows(), NormOpts { kind: NormKind::L2, weight: Some(g), silu, ..Default::default() });
    y
}

/// 3x3x3 causal conv fed by (and updating) a two-frame cache.
fn cconv(gpu: &Gpu, x: &Vol, cv: &Conv, slot: &mut Slot) -> Vol {
    let prev = match slot {
        Slot::Vol(v) => Some(&*v),
        _ => None,
    };
    let new_cache = if x.t >= 2 {
        x.tail(gpu, 2)
    } else if let Some(p) = prev {
        Vol::concat_t(gpu, &p.tail(gpu, 1), x)
    } else {
        x.tail(gpu, 1)
    };
    let pad_t = (cv.k[0] - 1).saturating_sub(prev.map_or(0, |p| p.t));
    let y = conv3d(gpu, x, cv, ConvOpts { stride: [1, 1, 1], pad_t, prev, pad_hw: [1, 1], pad_after_hw: [1, 1] });
    *slot = Slot::Vol(new_cache);
    y
}

fn conv_plain(gpu: &Gpu, x: &Vol, cv: &Conv, pad: usize) -> Vol {
    conv3d(gpu, x, cv, ConvOpts { stride: [1, 1, 1], pad_t: 0, prev: None, pad_hw: [pad, pad], pad_after_hw: [pad, pad] })
}

struct ResBlock {
    norm1: Buf,
    conv1: Conv,
    norm2: Buf,
    conv2: Conv,
    shortcut: Option<Conv>,
}

impl ResBlock {
    fn load(gpu: &Gpu, st: &Store, p: &str) -> Result<ResBlock> {
        let sc = format!("{p}.conv_shortcut");
        Ok(ResBlock {
            norm1: gamma(gpu, st, &format!("{p}.norm1.gamma"))?,
            conv1: Conv::load(gpu, st, &format!("{p}.conv1"))?,
            norm2: gamma(gpu, st, &format!("{p}.norm2.gamma"))?,
            conv2: Conv::load(gpu, st, &format!("{p}.conv2"))?,
            shortcut: if st.has(&format!("{sc}.weight")) { Some(Conv::load(gpu, st, &sc)?) } else { None },
        })
    }
    fn forward(&self, gpu: &Gpu, x: &Vol, c: &mut Caches) -> Vol {
        let h = match &self.shortcut {
            Some(sc) => conv_plain(gpu, x, sc, 0),
            None => x.clone(),
        };
        let a = rms(gpu, x, &self.norm1, true);
        let y = cconv(gpu, &a, &self.conv1, c.next());
        let a = rms(gpu, &y, &self.norm2, true);
        let y = cconv(gpu, &a, &self.conv2, c.next());
        ew(gpu, Ew::AddScaled, &y.b, 0, Some((&h.b, 0)), y.rows(), 1.0);
        y
    }
}

struct AttnBlock {
    norm: Buf,
    to_qkv: Conv,
    proj: Conv,
}

impl AttnBlock {
    fn load(gpu: &Gpu, st: &Store, p: &str) -> Result<AttnBlock> {
        Ok(AttnBlock { norm: gamma(gpu, st, &format!("{p}.norm.gamma"))?, to_qkv: Conv::load(gpu, st, &format!("{p}.to_qkv"))?, proj: Conv::load(gpu, st, &format!("{p}.proj"))? })
    }
    /// Single-head spatial self-attention, frame by frame.
    fn forward(&self, gpu: &Gpu, x: &Vol) -> Vol {
        let c = x.c;
        let n = rms(gpu, x, &self.norm, false);
        let qkv = conv_plain(gpu, &n, &self.to_qkv, 0);
        let att = Vol::new(gpu, x.t, x.h, x.w, c);
        let hw = x.h * x.w;
        attention(gpu, Attn { q: &qkv.b, q_off: 0, q_row0: 0, nq: x.rows(), kv: &qkv.b, k_off: c, v_off: 2 * c, nk: x.rows(), heads: 1, d: c, scale: (c as f32).powf(-0.5), mode: AttnMode::PerFrame { tpf: hw, m: hw }, bias: None, out: &att.b, o_row0: 0 });
        let y = conv_plain(gpu, &att, &self.proj, 0);
        ew(gpu, Ew::AddScaled, &y.b, 0, Some((&x.b, 0)), y.rows(), 1.0);
        y
    }
}

struct MidBlock {
    r0: ResBlock,
    attn: AttnBlock,
    r1: ResBlock,
}

impl MidBlock {
    fn load(gpu: &Gpu, st: &Store, p: &str) -> Result<MidBlock> {
        Ok(MidBlock { r0: ResBlock::load(gpu, st, &format!("{p}.resnets.0"))?, attn: AttnBlock::load(gpu, st, &format!("{p}.attentions.0"))?, r1: ResBlock::load(gpu, st, &format!("{p}.resnets.1"))? })
    }
    fn forward(&self, gpu: &Gpu, x: &Vol, c: &mut Caches) -> Vol {
        let x = self.r0.forward(gpu, x, c);
        let x = self.attn.forward(gpu, &x);
        self.r1.forward(gpu, &x, c)
    }
}

enum Down {
    Res(ResBlock),
    Sample { conv: Conv, time: Option<Conv> },
}

struct UpBlock {
    res: Vec<ResBlock>,
    up: Option<(Conv, Option<Conv>)>,
}

pub struct Vae {
    gpu: Arc<Gpu>,
    enc_in: Conv,
    enc_down: Vec<Down>,
    enc_mid: MidBlock,
    enc_norm: Buf,
    enc_out: Conv,
    quant: Conv,
    post_quant: Conv,
    dec_in: Conv,
    dec_mid: MidBlock,
    dec_up: Vec<UpBlock>,
    dec_norm: Buf,
    dec_out: Conv,
}

impl Vae {
    pub fn open(gpu: Arc<Gpu>, dir: &Path) -> Result<Vae> {
        let st = Store::open_dir(dir)?;
        let g = &*gpu;
        let mut enc_down = Vec::new();
        for i in 0..11 {
            let p = format!("encoder.down_blocks.{i}");
            if st.has(&format!("{p}.conv1.weight")) {
                enc_down.push(Down::Res(ResBlock::load(g, &st, &p)?));
            } else {
                let tc = format!("{p}.time_conv");
                enc_down.push(Down::Sample { conv: Conv::load(g, &st, &format!("{p}.resample.1"))?, time: if st.has(&format!("{tc}.weight")) { Some(Conv::load(g, &st, &tc)?) } else { None } });
            }
        }
        let mut dec_up = Vec::new();
        for i in 0..4 {
            let p = format!("decoder.up_blocks.{i}");
            let res = (0..3).map(|r| ResBlock::load(g, &st, &format!("{p}.resnets.{r}"))).collect::<Result<Vec<_>>>()?;
            let up = if st.has(&format!("{p}.upsamplers.0.resample.1.weight")) {
                let tc = format!("{p}.upsamplers.0.time_conv");
                Some((Conv::load(g, &st, &format!("{p}.upsamplers.0.resample.1"))?, if st.has(&format!("{tc}.weight")) { Some(Conv::load(g, &st, &tc)?) } else { None }))
            } else {
                None
            };
            dec_up.push(UpBlock { res, up });
        }
        Ok(Vae {
            enc_in: Conv::load(g, &st, "encoder.conv_in")?,
            enc_down,
            enc_mid: MidBlock::load(g, &st, "encoder.mid_block")?,
            enc_norm: gamma(g, &st, "encoder.norm_out.gamma")?,
            enc_out: Conv::load(g, &st, "encoder.conv_out")?,
            quant: Conv::load(g, &st, "quant_conv")?,
            post_quant: Conv::load(g, &st, "post_quant_conv")?,
            dec_in: Conv::load(g, &st, "decoder.conv_in")?,
            dec_mid: MidBlock::load(g, &st, "decoder.mid_block")?,
            dec_up,
            dec_norm: gamma(g, &st, "decoder.norm_out.gamma")?,
            dec_out: Conv::load(g, &st, "decoder.conv_out")?,
            gpu,
        })
    }

    fn encode_chunk(&self, x: &Vol, c: &mut Caches) -> Vol {
        let g = &*self.gpu;
        c.idx = 0;
        let mut x = cconv(g, x, &self.enc_in, c.next());
        for d in &self.enc_down {
            x = match d {
                Down::Res(r) => r.forward(g, &x, c),
                Down::Sample { conv, time } => {
                    let y = conv3d(g, &x, conv, ConvOpts { stride: [1, 2, 2], pad_t: 0, prev: None, pad_hw: [0, 0], pad_after_hw: [1, 1] });
                    match time {
                        None => y,
                        Some(tc) => {
                            let slot = c.next();
                            match slot {
                                Slot::Vol(prev) => {
                                    let last = prev.tail(g, 1);
                                    let out = conv3d(g, &y, tc, ConvOpts { stride: [2, 1, 1], pad_t: 0, prev: Some(&last), pad_hw: [0, 0], pad_after_hw: [0, 0] });
                                    *slot = Slot::Vol(y.tail(g, 1));
                                    out
                                }
                                _ => {
                                    *slot = Slot::Vol(y.clone());
                                    y
                                }
                            }
                        }
                    }
                }
            };
        }
        let x = self.enc_mid.forward(g, &x, c);
        let a = rms(g, &x, &self.enc_norm, true);
        cconv(g, &a, &self.enc_out, c.next())
    }

    /// Frames `[T, H, W, 3]` in [-1, 1] (T = 4k+1) → normalized latents `[16, T_lat, H/8, W/8]`.
    pub fn encode(&self, frames: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
        let g = &*self.gpu;
        assert_eq!(frames.len(), t * h * w * 3);
        assert!(t % 4 == 1 && h % 8 == 0 && w % 8 == 0);
        let mut c = Caches::new();
        let (hl, wl) = (h / 8, w / 8);
        let t_lat = 1 + (t - 1) / 4;
        let mut out = vec![0f32; 16 * t_lat * hl * wl];
        let fsz = h * w * 3;
        for i in 0..t_lat {
            let (f0, fc) = if i == 0 { (0, 1) } else { (1 + 4 * (i - 1), 4) };
            let x = Vol { b: g.upload_f32(&frames[f0 * fsz..(f0 + fc) * fsz], fc * h * w, 3), t: fc, h, w, c: 3 };
            let e = self.encode_chunk(&x, &mut c);
            let q = conv_plain(g, &e, &self.quant, 0);
            assert_eq!((q.t, q.h, q.w, q.c), (1, hl, wl, 32));
            let v = g.read(&q.b);
            for p in 0..hl * wl {
                for ch in 0..16 {
                    out[(ch * t_lat + i) * hl * wl + p] = (v[p * 32 + ch] - MEAN[ch]) / STD[ch];
                }
            }
        }
        out
    }

    fn decode_chunk(&self, x: &Vol, c: &mut Caches) -> Vol {
        let g = &*self.gpu;
        c.idx = 0;
        let x = cconv(g, x, &self.dec_in, c.next());
        let mut x = self.dec_mid.forward(g, &x, c);
        for ub in &self.dec_up {
            for r in &ub.res {
                x = r.forward(g, &x, c);
            }
            if let Some((conv, time)) = &ub.up {
                if let Some(tc) = time {
                    let slot = c.next();
                    match slot {
                        Slot::Empty => *slot = Slot::Rep, // first chunk: no temporal upsampling
                        _ => {
                            let prev = match slot {
                                Slot::Vol(v) => Some(&*v),
                                _ => None,
                            };
                            let new_cache = if x.t >= 2 {
                                x.tail(g, 2)
                            } else if let Some(p) = prev {
                                Vol::concat_t(g, &p.tail(g, 1), &x)
                            } else {
                                x.tail(g, 1)
                            };
                            let pad_t = 2usize.saturating_sub(prev.map_or(0, |p| p.t));
                            let y = conv3d(g, &x, tc, ConvOpts { stride: [1, 1, 1], pad_t, prev, pad_hw: [0, 0], pad_after_hw: [0, 0] });
                            *slot = Slot::Vol(new_cache);
                            x = unshuffle_t(g, &y);
                        }
                    }
                }
                let up = upsample2x(g, &x);
                x = conv_plain(g, &up, conv, 1);
            }
        }
        let a = rms(g, &x, &self.dec_norm, true);
        let y = cconv(g, &a, &self.dec_out, c.next());
        ew(g, Ew::Clamp1, &y.b, 0, None, y.rows(), 0.0);
        y
    }

    /// Normalized latents `[16, T_lat, h, w]` → frames `[T, 8h, 8w, 3]` in [-1, 1], streamed:
    /// `on_frames(first_frame_index, frames, count)` is called after every latent frame.
    /// Returns false from the callback to stop.
    pub fn decode(&self, z: &[f32], t_lat: usize, hl: usize, wl: usize, on_frames: &mut dyn FnMut(usize, &[f32], usize) -> bool) {
        let g = &*self.gpu;
        assert_eq!(z.len(), 16 * t_lat * hl * wl);
        let mut c = Caches::new();
        let mut done = 0;
        for i in 0..t_lat {
            let mut zi = vec![0f32; hl * wl * 16];
            for p in 0..hl * wl {
                for ch in 0..16 {
                    zi[p * 16 + ch] = z[(ch * t_lat + i) * hl * wl + p] * STD[ch] + MEAN[ch];
                }
            }
            let x = Vol { b: g.upload_f32(&zi, hl * wl, 16), t: 1, h: hl, w: wl, c: 16 };
            let x = conv_plain(g, &x, &self.post_quant, 0);
            let y = self.decode_chunk(&x, &mut c);
            let px = g.read(&y.b);
            let count = y.t;
            if !on_frames(done, &px, count) {
                return;
            }
            done += count;
        }
    }
}
