//! Typed wrappers around the WGSL kernels.

use crate::gpu::{Buf, Gpu, SUBMIT_BUDGET, rows_yz};
use crate::weights::{Dtype, Store};
use anyhow::{Result, bail};

const PREP: &str = include_str!("shaders/prep.wgsl");
const QLINEAR: &str = include_str!("shaders/qlinear.wgsl");
const DLINEAR: &str = include_str!("shaders/dlinear.wgsl");
const QLINEAR_T: &str = include_str!("shaders/qlinear_tiled.wgsl");
const DLINEAR_T: &str = include_str!("shaders/dlinear_tiled.wgsl");

/// Tiled shared-memory matmuls, experimental (`BYEGEN_TILED=1`): slower than the register
/// kernels on the M5 Pro in the first measurement, so off by default.
fn tiled() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("BYEGEN_TILED").is_ok_and(|v| v == "1"))
}
const NORM: &str = include_str!("shaders/norm.wgsl");
const EW: &str = include_str!("shaders/ew.wgsl");
const GATE: &str = include_str!("shaders/gate.wgsl");
const HEADNORM: &str = include_str!("shaders/headnorm.wgsl");
const ATTN: &str = include_str!("shaders/attn.wgsl");
const CONV3D: &str = include_str!("shaders/conv3d.wgsl");
const RESAMPLE: &str = include_str!("shaders/resample.wgsl");

fn fb(x: f32) -> u32 {
    x.to_bits()
}

/// 4-bit quantized linear layer, weights kept packed on the GPU.
pub struct QLin {
    pub w: Buf,
    pub sc: Buf,
    pub bi: Buf,
    pub bias: Option<Buf>,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl QLin {
    pub fn load(gpu: &Gpu, st: &Store, name: &str) -> Result<QLin> {
        let w = st.get(&format!("{name}.weight"))?;
        if w.dtype != Dtype::U32 {
            bail!("{name}: expected 4-bit packed weight");
        }
        let (out_dim, in_dim) = (w.shape[0], w.shape[1] * 8);
        if in_dim % 64 != 0 {
            bail!("{name}: in_dim {in_dim} not a multiple of the group size");
        }
        let sc = st.get(&format!("{name}.scales"))?;
        let bi = st.get(&format!("{name}.biases"))?;
        if sc.dtype != Dtype::BF16 || sc.shape[1] != in_dim / 64 {
            bail!("{name}: unexpected scales layout");
        }
        let bias_name = format!("{name}.bias");
        let bias = if st.has(&bias_name) { Some(gpu.upload_f32(&st.f32(&bias_name)?, 1, out_dim)) } else { None };
        Ok(QLin { w: gpu.upload_raw(w.data), sc: gpu.upload_raw(sc.data), bi: gpu.upload_raw(bi.data), bias, in_dim, out_dim })
    }
    pub fn bytes(&self) -> u64 {
        self.w.bytes() + self.sc.bytes() + self.bi.bytes()
    }
}

/// Dense linear layer on raw bf16 weights `[out, in]`.
pub struct DLin {
    pub w: Buf,
    pub bias: Option<Buf>,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl DLin {
    pub fn load(gpu: &Gpu, st: &Store, name: &str) -> Result<DLin> {
        Self::load_named(gpu, st, &format!("{name}.weight"), Some(&format!("{name}.bias")))
    }
    pub fn load_named(gpu: &Gpu, st: &Store, wname: &str, bname: Option<&str>) -> Result<DLin> {
        let w = st.get(wname)?;
        if w.dtype != Dtype::BF16 {
            bail!("{wname}: expected bf16");
        }
        let out_dim = w.shape[0];
        let in_dim: usize = w.shape[1..].iter().product();
        if in_dim % 2 != 0 {
            bail!("{wname}: odd in_dim");
        }
        let bias = match bname {
            Some(b) if st.has(b) => Some(gpu.upload_f32(&st.f32(b)?, 1, out_dim)),
            _ => None,
        };
        Ok(DLin { w: gpu.upload_raw(w.data), bias, in_dim, out_dim })
    }
    pub fn bytes(&self) -> u64 {
        self.w.bytes()
    }
}

/// Activations repacked for the matmul kernels (4 tokens per vec4).
pub struct Prepped {
    pub x4: Buf,
    pub s4: Buf,
    pub n: usize,
    pub in_dim: usize,
}

/// Repack `n` rows of `x` starting at `row0`, columns `[x_off, x_off+in_dim)`.
pub fn prep(gpu: &Gpu, x: &Buf, x_off: usize, in_dim: usize, row0: usize, n: usize) -> Prepped {
    assert!(in_dim % 64 == 0, "in_dim must be a multiple of 64");
    let nb = n.div_ceil(32) * 8; // whole 32-token tiles for the tiled kernels
    let g = in_dim / 64;
    let x4 = gpu.alloc(nb * 4, in_dim);
    let s4 = gpu.alloc(nb * 4, g);
    gpu.run(
        "prep",
        PREP,
        &[x, &x4, &s4],
        &[in_dim as u32, x.cols as u32, x_off as u32, row0 as u32, n as u32, 0, g as u32],
        [g.div_ceil(64) as u32, nb as u32, 1],
        (n * in_dim) as f64 * 0.1,
    );
    Prepped { x4, s4, n, in_dim }
}

fn chunks(nb: usize, macs_per_block: f64) -> usize {
    ((SUBMIT_BUDGET / macs_per_block.max(1.0)) as usize).clamp(1, nb.max(1))
}

pub fn qlinear(gpu: &Gpu, pre: &Prepped, l: &QLin, y: &Buf, y_off: usize, y_row0: usize, accumulate: bool) {
    assert_eq!(pre.in_dim, l.in_dim);
    assert!(y_off + l.out_dim <= y.cols && y_row0 + pre.n <= y.rows);
    let flags = accumulate as u32 | ((l.bias.is_some() as u32) << 1);
    let bias = l.bias.as_ref().unwrap_or(gpu.dummy());
    if tiled() {
        let tiles = pre.n.div_ceil(32);
        let per_tile = 32.0 * (l.in_dim * l.out_dim) as f64;
        let step = chunks(tiles, per_tile);
        let mut t0 = 0;
        while t0 < tiles {
            let cnt = step.min(tiles - t0);
            gpu.run(
                "qlinear_t",
                QLINEAR_T,
                &[&pre.x4, &pre.s4, &l.w, &l.sc, &l.bi, bias, y],
                &[l.in_dim as u32, l.out_dim as u32, (l.in_dim / 64) as u32, (l.in_dim / 8) as u32, (t0 * 8) as u32, pre.n as u32, y.cols as u32, y_off as u32, y_row0 as u32, flags],
                [l.out_dim.div_ceil(64) as u32, cnt as u32, 1],
                per_tile * cnt as f64,
            );
            t0 += cnt;
        }
        return;
    }
    let nb = pre.n.div_ceil(8); // pairs of 4-token blocks
    let per_block = 8.0 * (l.in_dim * l.out_dim) as f64;
    let step = chunks(nb, per_block);
    let mut nb0 = 0;
    while nb0 < nb {
        let cnt = step.min(nb - nb0);
        gpu.run(
            "qlinear",
            QLINEAR,
            &[&pre.x4, &pre.s4, &l.w, &l.sc, &l.bi, bias, y],
            &[
                l.in_dim as u32,
                l.out_dim as u32,
                (l.in_dim / 64) as u32,
                (l.in_dim / 8) as u32,
                (nb0 * 2) as u32,
                pre.n as u32,
                y.cols as u32,
                y_off as u32,
                y_row0 as u32,
                flags,
            ],
            [l.out_dim.div_ceil(64) as u32, cnt as u32, 1],
            per_block * cnt as f64,
        );
        nb0 += cnt;
    }
}

/// `y[.., y_off..] (+)= scale * x[.., x_off..x_off+in] · w[w_row0.., ..]ᵀ + bias`
#[allow(clippy::too_many_arguments)]
pub fn dlinear_raw(
    gpu: &Gpu,
    pre: &Prepped,
    x_off: usize,
    in_dim: usize,
    w: &Buf,
    out_dim: usize,
    bias: Option<&Buf>,
    y: &Buf,
    y_off: usize,
    y_row0: usize,
    accumulate: bool,
    scale: f32,
) {
    assert!(x_off + in_dim <= pre.in_dim && in_dim % 2 == 0);
    assert!(y_off + out_dim <= y.cols && y_row0 + pre.n <= y.rows, "dlinear output out of range");
    let flags = accumulate as u32 | ((bias.is_some() as u32) << 1);
    let b = bias.unwrap_or(gpu.dummy());
    if tiled() && in_dim % 64 == 0 && x_off % 64 == 0 {
        let tiles = pre.n.div_ceil(32);
        let per_tile = 32.0 * (in_dim * out_dim) as f64;
        let step = chunks(tiles, per_tile);
        let mut t0 = 0;
        while t0 < tiles {
            let cnt = step.min(tiles - t0);
            gpu.run(
                "dlinear_t",
                DLINEAR_T,
                &[&pre.x4, w, b, y],
                &[in_dim as u32, pre.in_dim as u32, x_off as u32, out_dim as u32, in_dim as u32, 0, (t0 * 8) as u32, pre.n as u32, y.cols as u32, y_off as u32, y_row0 as u32, flags, fb(scale)],
                [out_dim.div_ceil(64) as u32, cnt as u32, 1],
                per_tile * cnt as f64,
            );
            t0 += cnt;
        }
        return;
    }
    let nb = pre.n.div_ceil(4);
    let per_block = 4.0 * (in_dim * out_dim) as f64;
    let step = chunks(nb, per_block);
    let mut nb0 = 0;
    while nb0 < nb {
        let cnt = step.min(nb - nb0);
        gpu.run(
            "dlinear",
            DLINEAR,
            &[&pre.x4, w, b, y],
            &[
                in_dim as u32,
                pre.in_dim as u32,
                x_off as u32,
                out_dim as u32,
                in_dim as u32,
                0,
                nb0 as u32,
                pre.n as u32,
                y.cols as u32,
                y_off as u32,
                y_row0 as u32,
                flags,
                fb(scale),
            ],
            [out_dim.div_ceil(64) as u32, cnt as u32, 1],
            per_block * cnt as f64,
        );
        nb0 += cnt;
    }
}

pub fn dlinear(gpu: &Gpu, pre: &Prepped, l: &DLin, y: &Buf, y_off: usize, y_row0: usize, accumulate: bool) {
    dlinear_raw(gpu, pre, 0, l.in_dim, &l.w, l.out_dim, l.bias.as_ref(), y, y_off, y_row0, accumulate, 1.0);
}

#[derive(Clone, Copy, PartialEq)]
pub enum NormKind {
    Layer = 0,
    Rms = 1,
    L2 = 2,
}

pub struct NormOpts<'a> {
    pub kind: NormKind,
    pub eps: f32,
    pub weight: Option<&'a Buf>,
    pub bias: Option<&'a Buf>,
    /// Per-frame `[F, 2C]` (shift, scale) table, tokens-per-frame, absolute row of the first row.
    pub modulate: Option<(&'a Buf, usize, usize)>,
    pub silu: bool,
}

impl Default for NormOpts<'_> {
    fn default() -> Self {
        NormOpts { kind: NormKind::Layer, eps: 1e-6, weight: None, bias: None, modulate: None, silu: false }
    }
}

/// Normalise `n` rows of `x` (from `x_row0`) into `y` (from `y_row0`).
pub fn norm(gpu: &Gpu, x: &Buf, x_row0: usize, y: &Buf, y_row0: usize, n: usize, o: NormOpts) {
    assert_eq!(x.cols, y.cols);
    let c = x.cols;
    let flags = o.weight.is_some() as u32 | (o.bias.is_some() as u32) << 1 | (o.modulate.is_some() as u32) << 2 | (o.silu as u32) << 3;
    let (md, tpf, f_row0) = o.modulate.unwrap_or((gpu.dummy(), 1, 0));
    let (gx, gy) = rows_yz(n, 64);
    gpu.run(
        "norm",
        NORM,
        &[x, o.weight.unwrap_or(gpu.dummy()), o.bias.unwrap_or(gpu.dummy()), md, y],
        &[n as u32, c as u32, x_row0 as u32, y_row0 as u32, o.kind as u32, flags, fb(o.eps), tpf as u32, f_row0 as u32],
        [gx, gy, 1],
        (n * c) as f64 * 0.3,
    );
}

#[derive(Clone, Copy)]
pub enum Ew {
    SiluMul = 0,
    AddScaled = 1,
    MulGeluTanh = 2,
    GeluErf = 3,
    Relu = 4,
    Silu = 5,
    GeluTanh = 6,
    Clamp1 = 7,
    Scale = 8,
}

/// In-place element-wise op on `rows` rows of `a` (from `a_row0`), with optional operand `b`.
pub fn ew(gpu: &Gpu, op: Ew, a: &Buf, a_row0: usize, b: Option<(&Buf, usize)>, rows: usize, s: f32) {
    let (bb, b_row0) = b.unwrap_or((gpu.dummy(), 0));
    if b.is_some() {
        assert_eq!(a.cols, bb.cols);
    }
    let (gy, gz) = rows_yz(rows, 1);
    gpu.run(
        "ew",
        EW,
        &[a, bb],
        &[rows as u32, a.cols as u32, a_row0 as u32, b_row0 as u32, op as u32, fb(s)],
        [a.cols.div_ceil(64) as u32, gy, gz],
        (rows * a.cols) as f64 * 0.1,
    );
}

/// `x[x_row0+r] += gate[frame] * y[y_row0+r]` for `rows` rows; `gate` is `[F, C]` with `tpf` tokens per frame.
pub fn gate_add(gpu: &Gpu, x: &Buf, x_row0: usize, y: &Buf, y_row0: usize, rows: usize, gate: Option<(&Buf, usize)>) {
    assert_eq!(x.cols, y.cols);
    let (g, tpf) = gate.unwrap_or((gpu.dummy(), 1));
    let (gy, gz) = rows_yz(rows, 1);
    gpu.run(
        "gate",
        GATE,
        &[x, y, g],
        &[rows as u32, x.cols as u32, x_row0 as u32, y_row0 as u32, tpf as u32, gate.is_some() as u32],
        [x.cols.div_ceil(64) as u32, gy, gz],
        (rows * x.cols) as f64 * 0.1,
    );
}

/// Per-head RMS norm (+ RoPE from a `[rows, d]` (cos, sin) table) in place.
#[allow(clippy::too_many_arguments)]
pub fn headnorm(gpu: &Gpu, b: &Buf, row0: usize, rows: usize, col_off: usize, heads: usize, d: usize, weight: &Buf, rope: Option<(&Buf, usize)>) {
    let (cs, cs_row0) = rope.unwrap_or((gpu.dummy(), 0));
    let (gy, gz) = rows_yz(rows, 8);
    gpu.run(
        "headnorm",
        HEADNORM,
        &[b, weight, cs],
        &[rows as u32, row0 as u32, b.cols as u32, col_off as u32, heads as u32, d as u32, fb(1e-6), rope.is_some() as u32, cs_row0 as u32],
        [heads.div_ceil(8) as u32, gy, gz],
        (rows * heads * d) as f64 * 0.3,
    );
}

pub enum AttnMode {
    /// Self-attention with conditioning segments (rows `< a` see keys `[0,a)`, rows `< b` see `[a,b)`).
    Segments { a: usize, b: usize },
    All,
    /// Each query sees the `m` keys of its own frame (`tpf` queries per frame).
    PerFrame { tpf: usize, m: usize },
}

pub struct Attn<'a> {
    pub q: &'a Buf,
    pub q_off: usize,
    pub q_row0: usize,
    pub nq: usize,
    pub kv: &'a Buf,
    pub k_off: usize,
    pub v_off: usize,
    pub nk: usize,
    pub heads: usize,
    pub d: usize,
    pub scale: f32,
    pub mode: AttnMode,
    /// Additive `[heads, nq, nk]` bias.
    pub bias: Option<&'a Buf>,
    pub out: &'a Buf,
    pub o_row0: usize,
}

pub fn attention(gpu: &Gpu, a: Attn) {
    assert!(a.d % 4 == 0 && a.q.cols % 4 == 0 && a.kv.cols % 4 == 0 && a.out.cols == a.heads * a.d);
    let (mode, sa, sb, tpf, m, kw) = match a.mode {
        AttnMode::Segments { a: sa, b: sb } => (0, sa, sb, 1, 0, a.nk),
        AttnMode::All => (1, 0, 0, 1, 0, a.nk),
        AttnMode::PerFrame { tpf, m } => (2, 0, 0, tpf, m, m),
    };
    // Queries are processed in chunks so the score matrix stays small (<= ~384 MB).
    let per_q = (a.heads * a.d * kw) as f64;
    let by_mem = (384usize << 20) / (a.heads * kw * 4).max(1);
    let by_cost = (SUBMIT_BUDGET / per_q.max(1.0)) as usize;
    let qc = by_mem.min(by_cost).clamp(4, a.nq.max(4)).min(65535 * 4);
    let scores = gpu.alloc(a.heads * qc, kw);
    let bias = a.bias.unwrap_or(gpu.dummy());
    let dv = a.d / 4;
    let mut q0 = 0;
    while q0 < a.nq {
        let cnt = qc.min(a.nq - q0);
        let params = [
            a.q.cols as u32,
            a.q_off as u32,
            a.kv.cols as u32,
            a.k_off as u32,
            a.v_off as u32,
            a.heads as u32,
            a.nq as u32,
            a.q_row0 as u32,
            a.o_row0 as u32,
            a.out.cols as u32,
            a.nk as u32,
            mode,
            sa as u32,
            sb as u32,
            tpf as u32,
            m as u32,
            fb(a.scale),
            a.bias.is_some() as u32,
            a.nk as u32,
            q0 as u32,
            qc as u32,
            kw as u32,
            dv as u32,
        ];
        let bufs = [a.q, a.kv, bias, &scores, a.out];
        let cost = per_q * cnt as f64;
        gpu.run_entry("attn_scores", ATTN, "scores", &bufs[..4], &[1, 2, 3, 4], &params, [kw.div_ceil(16) as u32, cnt.div_ceil(4) as u32, a.heads.div_ceil(4) as u32], cost);
        gpu.run_entry("attn_softmax", ATTN, "softmax", &[&scores], &[4], &params, [cnt.div_ceil(16) as u32, a.heads.div_ceil(4) as u32, 1], cost * 0.05);
        gpu.run_entry("attn_apply", ATTN, "apply", &[a.kv, &scores, a.out], &[2, 4, 5], &params, [dv.div_ceil(8) as u32, cnt.div_ceil(8) as u32, a.heads.div_ceil(4) as u32], cost);
        q0 += cnt;
    }
}

/// Conv3d weights re-laid out for the kernel: `[(tap*ci + i) * co4 + o4]` vec4, f32.
pub struct Conv {
    pub w: Buf,
    pub bias: Buf,
    pub ci: usize,
    pub co: usize,
    pub k: [usize; 3],
}

impl Conv {
    /// `name.weight` is `(O, kT, kH, kW, I)` or `(O, kH, kW, I)` (2-D conv), channels-last.
    pub fn load(gpu: &Gpu, st: &Store, name: &str) -> Result<Conv> {
        use rayon::prelude::*;
        let v = st.get(&format!("{name}.weight"))?;
        let (co, k, ci) = match v.shape.len() {
            5 => (v.shape[0], [v.shape[1], v.shape[2], v.shape[3]], v.shape[4]),
            4 => (v.shape[0], [1, v.shape[1], v.shape[2]], v.shape[3]),
            _ => bail!("{name}: unexpected conv weight rank"),
        };
        let src = v.to_f32();
        let taps = k[0] * k[1] * k[2];
        let co4 = co.div_ceil(4);
        let mut dst = vec![0f32; taps * ci * co4 * 4];
        dst.par_chunks_mut(co4 * 4).enumerate().for_each(|(ti, row)| {
            // ti = tap * ci + i
            for o in 0..co {
                row[o] = src[o * taps * ci + ti];
            }
        });
        let mut bias = st.f32(&format!("{name}.bias"))?;
        bias.resize(co4 * 4, 0.0);
        Ok(Conv { w: gpu.upload_f32(&dst, taps * ci, co4 * 4), bias: gpu.upload_f32(&bias, 1, co4 * 4), ci, co, k })
    }
}

/// A `[T, H, W, C]` activation volume (rows = T*H*W, cols = C).
#[derive(Clone)]
pub struct Vol {
    pub b: Buf,
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub c: usize,
}

impl Vol {
    pub fn new(gpu: &Gpu, t: usize, h: usize, w: usize, c: usize) -> Vol {
        Vol { b: gpu.alloc(t * h * w, c), t, h, w, c }
    }
    pub fn rows(&self) -> usize {
        self.t * self.h * self.w
    }
    /// The last `n` frames as a new volume (copy).
    pub fn tail(&self, gpu: &Gpu, n: usize) -> Vol {
        let n = n.min(self.t);
        let out = Vol::new(gpu, n, self.h, self.w, self.c);
        gpu.copy_rows(&self.b, (self.t - n) * self.h * self.w, &out.b, 0, n * self.h * self.w);
        out
    }
    pub fn concat_t(gpu: &Gpu, a: &Vol, b: &Vol) -> Vol {
        assert!(a.h == b.h && a.w == b.w && a.c == b.c);
        let out = Vol::new(gpu, a.t + b.t, a.h, a.w, a.c);
        gpu.copy_rows(&a.b, 0, &out.b, 0, a.rows());
        gpu.copy_rows(&b.b, 0, &out.b, a.rows(), b.rows());
        out
    }
}

pub struct ConvOpts<'a> {
    pub stride: [usize; 3],
    /// Zero frames in front of the sequence.
    pub pad_t: usize,
    /// Frames placed between the zero padding and `x` (causal cache).
    pub prev: Option<&'a Vol>,
    /// Zero padding before (top/left); the far side is padded as needed by `out_hw`.
    pub pad_hw: [usize; 2],
    /// Extra zero padding after (bottom/right).
    pub pad_after_hw: [usize; 2],
}

pub fn conv3d(gpu: &Gpu, x: &Vol, cv: &Conv, o: ConvOpts) -> Vol {
    assert_eq!(x.c, cv.ci, "conv input channels");
    let prev_t = o.prev.map_or(0, |p| p.t);
    if let Some(p) = o.prev {
        assert!(p.h == x.h && p.w == x.w && p.c == x.c);
    }
    let tl = o.pad_t + prev_t + x.t;
    let to = (tl - cv.k[0]) / o.stride[0] + 1;
    let ho = (x.h + o.pad_hw[0] + o.pad_after_hw[0] - cv.k[1]) / o.stride[1] + 1;
    let wo = (x.w + o.pad_hw[1] + o.pad_after_hw[1] - cv.k[2]) / o.stride[2] + 1;
    let y = Vol::new(gpu, to, ho, wo, cv.co);
    let co4 = cv.co.div_ceil(4);
    let prev = o.prev.map_or(gpu.dummy(), |p| &p.b);
    let per_z = (wo * cv.co * cv.ci * cv.k[0] * cv.k[1] * cv.k[2]) as f64;
    let zn = to * ho;
    let step = ((SUBMIT_BUDGET / per_z.max(1.0)) as usize).clamp(2, zn.max(2)) / 2 * 2;
    let mut z0 = 0;
    while z0 < zn {
        let cnt = step.min(zn - z0);
        gpu.run(
            "conv3d",
            CONV3D,
            &[&x.b, prev, &cv.w, &cv.bias, &y.b],
            &[
                x.t as u32,
                x.h as u32,
                x.w as u32,
                cv.ci as u32,
                cv.co as u32,
                co4 as u32,
                cv.k[0] as u32,
                cv.k[1] as u32,
                cv.k[2] as u32,
                o.stride[0] as u32,
                o.stride[1] as u32,
                o.stride[2] as u32,
                o.pad_t as u32,
                prev_t as u32,
                o.pad_hw[0] as u32,
                o.pad_hw[1] as u32,
                to as u32,
                ho as u32,
                wo as u32,
                z0 as u32,
            ],
            [co4.div_ceil(4) as u32, wo.div_ceil(8) as u32, cnt.div_ceil(2) as u32],
            per_z * cnt as f64,
        );
        z0 += cnt;
    }
    y
}

pub fn upsample2x(gpu: &Gpu, x: &Vol) -> Vol {
    let y = Vol::new(gpu, x.t, x.h * 2, x.w * 2, x.c);
    let (gy, gz) = rows_yz(y.rows(), 1);
    gpu.run("resample", RESAMPLE, &[&x.b, &y.b], &[x.t as u32, x.h as u32, x.w as u32, x.c as u32, 0], [x.c.div_ceil(64) as u32, gy, gz], (y.rows() * x.c) as f64 * 0.1);
    y
}

/// `[T, H, W, 2C]` → `[2T, H, W, C]` (frame pairs interleaved).
pub fn unshuffle_t(gpu: &Gpu, x: &Vol) -> Vol {
    let c = x.c / 2;
    let y = Vol::new(gpu, x.t * 2, x.h, x.w, c);
    let (gy, gz) = rows_yz(y.rows(), 1);
    gpu.run("resample", RESAMPLE, &[&x.b, &y.b], &[x.t as u32, x.h as u32, x.w as u32, c as u32, 1], [c.div_ceil(64) as u32, gy, gz], (y.rows() * c) as f64 * 0.1);
    y
}
