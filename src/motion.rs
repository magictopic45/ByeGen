//! Motion compensation between the low-resolution neural guide and the persistent
//! Gaussian avatar.
//!
//! Every canonical point (a pixel of guide frame 0, i.e. of the photo) is tracked
//! frame to frame with coarse-to-fine Lucas-Kanade optical flow (all CPU cores) and
//! its displacement accumulated. Each point also gets a confidence: low where the
//! surface it carries no longer matches the guide (occlusion, mouth opening, hands
//! crossing). The renderer takes shape and motion from the guide itself and only
//! adds the photo's fine detail where the confidence is high, so a tracking error
//! can misplace texture but never breaks the animation.

use rayon::prelude::*;

fn luma(rgb: &[f32]) -> Vec<f32> {
    rgb.chunks_exact(3).map(|p| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]).collect()
}

fn sample(img: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, w as f32 - 1.0);
    let y = y.clamp(0.0, h as f32 - 1.0);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    (img[y0 * w + x0] * (1.0 - fx) + img[y0 * w + x1] * fx) * (1.0 - fy) + (img[y1 * w + x0] * (1.0 - fx) + img[y1 * w + x1] * fx) * fy
}

fn sample2(f: &[[f32; 2]], w: usize, h: usize, x: f32, y: f32) -> [f32; 2] {
    let x = x.clamp(0.0, w as f32 - 1.0);
    let y = y.clamp(0.0, h as f32 - 1.0);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let l = |a: [f32; 2], b: [f32; 2], t: f32| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    l(l(f[y0 * w + x0], f[y0 * w + x1], fx), l(f[y1 * w + x0], f[y1 * w + x1], fx), fy)
}

fn half(img: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (w2, h2) = (w / 2, h / 2);
    let mut o = vec![0f32; w2 * h2];
    for y in 0..h2 {
        for x in 0..w2 {
            o[y * w2 + x] = 0.25 * (img[2 * y * w + 2 * x] + img[2 * y * w + 2 * x + 1] + img[(2 * y + 1) * w + 2 * x] + img[(2 * y + 1) * w + 2 * x + 1]);
        }
    }
    (o, w2, h2)
}

/// Weighted separable tent blur of a vector field.
fn smooth(f: &[[f32; 2]], wgt: &[f32], w: usize, h: usize, r: isize) -> Vec<[f32; 2]> {
    let pass = |src: &[[f32; 3]], horiz: bool| -> Vec<[f32; 3]> {
        (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as isize, (i / w) as isize);
                let mut s = [0f32; 3];
                for d in -r..=r {
                    let (xx, yy) = if horiz { (x + d, y) } else { (x, y + d) };
                    if xx < 0 || yy < 0 || xx >= w as isize || yy >= h as isize {
                        continue;
                    }
                    let k = (r + 1 - d.abs()) as f32;
                    let v = src[yy as usize * w + xx as usize];
                    s[0] += v[0] * k;
                    s[1] += v[1] * k;
                    s[2] += v[2] * k;
                }
                s
            })
            .collect()
    };
    let wf: Vec<[f32; 3]> = f.iter().zip(wgt).map(|(v, c)| [v[0] * c, v[1] * c, *c]).collect();
    pass(&pass(&wf, true), false).iter().map(|v| [v[0] / v[2].max(1e-9), v[1] / v[2].max(1e-9)]).collect()
}

/// Dense Lucas-Kanade from `tpl` to `tgt` at one pyramid level, starting from `init`.
fn lk(tpl: &[f32], tgt: &[f32], w: usize, h: usize, init: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let at = |x: isize, y: isize| tpl[y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize];
    let grad: Vec<[f32; 2]> = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            [0.5 * (at(x + 1, y) - at(x - 1, y)), 0.5 * (at(x, y + 1) - at(x, y - 1))]
        })
        .collect();
    const R: isize = 3;
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            let (mut a, mut b, mut c) = (0.02f32, 0f32, 0.02f32);
            for dy in -R..=R {
                for dx in -R..=R {
                    let j = (y + dy).clamp(0, h as isize - 1) as usize * w + (x + dx).clamp(0, w as isize - 1) as usize;
                    a += grad[j][0] * grad[j][0];
                    b += grad[j][0] * grad[j][1];
                    c += grad[j][1] * grad[j][1];
                }
            }
            let det = a * c - b * b;
            let mut d = init[i];
            for _ in 0..4 {
                let (mut ex, mut ey) = (0f32, 0f32);
                for dy in -R..=R {
                    for dx in -R..=R {
                        let (xx, yy) = ((x + dx).clamp(0, w as isize - 1), (y + dy).clamp(0, h as isize - 1));
                        let j = yy as usize * w + xx as usize;
                        let e = sample(tgt, w, h, xx as f32 + d[0], yy as f32 + d[1]) - tpl[j];
                        ex += grad[j][0] * e;
                        ey += grad[j][1] * e;
                    }
                }
                let (ux, uy) = ((c * ex - b * ey) / det, (a * ey - b * ex) / det);
                d[0] -= ux.clamp(-1.5, 1.5);
                d[1] -= uy.clamp(-1.5, 1.5);
                if ux.abs() + uy.abs() < 0.01 {
                    break;
                }
            }
            d
        })
        .collect()
}

/// Coarse-to-fine dense flow `a → b` (displacement of every pixel of `a`).
fn flow(a: &[f32], b: &[f32], w: usize, h: usize) -> Vec<[f32; 2]> {
    let mut pa = vec![(a.to_vec(), w, h)];
    let mut pb = vec![b.to_vec()];
    while pa.last().unwrap().1 >= 32 && pa.last().unwrap().2 >= 24 && pa.len() < 4 {
        let (img, lw, lh) = pa.last().unwrap();
        let next = half(img, *lw, *lh);
        pb.push(half(pb.last().unwrap(), *lw, *lh).0);
        pa.push(next);
    }
    let mut f: Vec<[f32; 2]> = vec![[0.0; 2]; pa.last().unwrap().1 * pa.last().unwrap().2];
    for lvl in (0..pa.len()).rev() {
        let (img, lw, lh) = &pa[lvl];
        if f.len() != lw * lh {
            // upsample the coarser estimate
            let (cw, ch) = (pa[lvl + 1].1, pa[lvl + 1].2);
            f = (0..lw * lh)
                .map(|i| {
                    let v = sample2(&f, cw, ch, ((i % lw) as f32 + 0.5) / 2.0 - 0.5, ((i / lw) as f32 + 0.5) / 2.0 - 0.5);
                    [v[0] * 2.0, v[1] * 2.0]
                })
                .collect();
        }
        f = lk(img, &pb[lvl], *lw, *lh, &f);
        let ones = vec![1f32; lw * lh];
        f = smooth(&f, &ones, *lw, *lh, 1);
    }
    f
}

pub struct Tracker {
    pub gw: usize,
    pub gh: usize,
    g0: Vec<f32>,
    prev: Vec<f32>,
    disp: Vec<[f32; 2]>, // canonical point → its position in the current frame (guide pixels)
    texture: Vec<f32>,   // how well a canonical point can be tracked (gradient energy)
}

impl Tracker {
    /// `rgb0`: guide frame 0, RGB8.
    pub fn new(rgb0: &[u8], gw: usize, gh: usize) -> Tracker {
        let f: Vec<f32> = rgb0.iter().map(|&v| v as f32 / 255.0).collect();
        let g0 = luma(&f);
        let at = |x: isize, y: isize| g0[y.clamp(0, gh as isize - 1) as usize * gw + x.clamp(0, gw as isize - 1) as usize];
        let texture = (0..gw * gh)
            .map(|i| {
                let (x, y) = ((i % gw) as isize, (i / gw) as isize);
                let mut e = 0f32;
                for dy in -2..=2isize {
                    for dx in -2..=2isize {
                        let gx = at(x + dx + 1, y + dy) - at(x + dx - 1, y + dy);
                        let gy = at(x + dx, y + dy + 1) - at(x + dx, y + dy - 1);
                        e += gx * gx + gy * gy;
                    }
                }
                e + 1e-4
            })
            .collect();
        Tracker { gw, gh, prev: g0.clone(), g0, disp: vec![[0.0; 2]; gw * gh], texture }
    }

    /// Track guide frame `rgb` (RGB8). Returns, on the guide grid:
    /// - motion: per canonical point `(dx / gw, dy / gh, detail confidence, 0)`
    /// - guide: the frame itself as `(r, g, b, 1)` in [0, 1]
    pub fn step(&mut self, rgb: &[u8]) -> (Vec<f32>, Vec<f32>) {
        let (gw, gh) = (self.gw, self.gh);
        let cur_rgb: Vec<f32> = rgb.iter().map(|&v| v as f32 / 255.0).collect();
        let cur = luma(&cur_rgb);
        // Frame-to-frame flow, then move every canonical point along it.
        let f = flow(&self.prev, &cur, gw, gh);
        let moved: Vec<[f32; 2]> = self
            .disp
            .par_iter()
            .enumerate()
            .map(|(i, d)| {
                let (x, y) = ((i % gw) as f32 + d[0], (i / gw) as f32 + d[1]);
                let v = sample2(&f, gw, gh, x, y);
                [d[0] + v[0], d[1] + v[1]]
            })
            .collect();
        // Photometric check against frame 0: does the point still show the same surface?
        let err: Vec<f32> = moved
            .par_iter()
            .enumerate()
            .map(|(i, d)| (sample(&cur, gw, gh, (i % gw) as f32 + d[0], (i / gw) as f32 + d[1]) - self.g0[i]).abs())
            .collect();
        let conf: Vec<f32> = err.iter().map(|e| (-(e / 0.12).powi(2)).exp()).collect();
        // Regularise: reliable, textured points dictate the motion of their neighbours.
        let wgt: Vec<f32> = conf.iter().zip(&self.texture).map(|(c, t)| (c + 0.05) * t).collect();
        self.disp = smooth(&moved, &wgt, gw, gh, 2);
        self.prev = cur;
        let conf_s = {
            let cf: Vec<[f32; 2]> = conf.iter().map(|&c| [c, 0.0]).collect();
            smooth(&cf, &vec![1.0; gw * gh], gw, gh, 2)
        };
        let mut motion = vec![0f32; gw * gh * 4];
        motion.par_chunks_mut(4).enumerate().for_each(|(i, m)| {
            m[0] = self.disp[i][0] / gw as f32;
            m[1] = self.disp[i][1] / gh as f32;
            m[2] = conf_s[i][0];
        });
        let mut guide = vec![1f32; gw * gh * 4];
        guide.par_chunks_mut(4).zip(cur_rgb.par_chunks(3)).for_each(|(g, c)| g[..3].copy_from_slice(c));
        (motion, guide)
    }
}
