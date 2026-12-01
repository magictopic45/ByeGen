//! Kernel checks against straightforward CPU references, and a throughput benchmark.

use crate::gpu::Gpu;
use crate::ops::*;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn f(&mut self) -> f32 {
        (self.next() as f32 / (1u32 << 31) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f()).collect()
    }
    /// Random values that are exactly representable in bf16.
    fn bf16(&mut self, n: usize) -> (Vec<u8>, Vec<f32>) {
        let mut bytes = Vec::with_capacity(n * 2);
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            let bits = (self.f() * 0.5).to_bits() >> 16;
            bytes.extend_from_slice(&(bits as u16).to_le_bytes());
            vals.push(f32::from_bits(bits << 16));
        }
        (bytes, vals)
    }
}

fn max_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-6);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

fn report(name: &str, err: f32) -> bool {
    let ok = err < 2e-4 && err.is_finite();
    println!("  {:<28} rel err {:.2e}  {}", name, err, if ok { "OK" } else { "FAIL" });
    ok
}

pub fn run(gpu: &Gpu) -> bool {
    let mut r = Rng(7);
    let mut ok = true;

    // ---- qlinear + dlinear -------------------------------------------------
    {
        let (n, in_dim, out_dim) = (7usize, 128usize, 70usize);
        let x = r.vec((n + 2) * (in_dim + 64));
        let xb = gpu.upload_f32(&x, n + 2, in_dim + 64);
        let words: Vec<u32> = (0..out_dim * in_dim / 8).map(|_| r.next() ^ (r.next() << 16)).collect();
        let g = in_dim / 64;
        let (scb, sc) = r.bf16(out_dim * g);
        let (bib, bi) = r.bf16(out_dim * g);
        let bias = r.vec(out_dim);
        let l = QLin {
            w: gpu.upload_raw(bytemuck::cast_slice(&words)),
            sc: gpu.upload_raw(&scb),
            bi: gpu.upload_raw(&bib),
            bias: Some(gpu.upload_f32(&bias, 1, out_dim)),
            in_dim,
            out_dim,
        };
        let pre = prep(gpu, &xb, 64, in_dim, 2, n);
        let y = gpu.alloc(n, out_dim + 10);
        gpu.write_f32(&y, &vec![0.0; n * (out_dim + 10)]);
        qlinear(gpu, &pre, &l, &y, 10, 0, false);
        let got = gpu.read(&y);
        let mut want = vec![0f32; n * (out_dim + 10)];
        for t in 0..n {
            for o in 0..out_dim {
                let mut s = bias[o] as f64;
                for i in 0..in_dim {
                    let q = (words[(o * in_dim + i) / 8] >> (4 * (i % 8))) & 15;
                    let w = q as f32 * sc[o * g + i / 64] + bi[o * g + i / 64];
                    s += (w * x[(t + 2) * (in_dim + 64) + 64 + i]) as f64;
                }
                want[t * (out_dim + 10) + 10 + o] = s as f32;
            }
        }
        ok &= report("qlinear (4-bit)", max_err(&got, &want));

        let (wb, w) = r.bf16(out_dim * in_dim);
        let d = DLin { w: gpu.upload_raw(&wb), bias: Some(gpu.upload_f32(&bias, 1, out_dim)), in_dim, out_dim };
        dlinear(gpu, &pre, &d, &y, 10, 0, true);
        let got2 = gpu.read(&y);
        let mut want2 = want.clone();
        for t in 0..n {
            for o in 0..out_dim {
                let mut s = bias[o] as f64;
                for i in 0..in_dim {
                    s += (w[o * in_dim + i] * x[(t + 2) * (in_dim + 64) + 64 + i]) as f64;
                }
                want2[t * (out_dim + 10) + 10 + o] += s as f32;
            }
        }
        ok &= report("dlinear (bf16, accumulate)", max_err(&got2, &want2));
    }

    // ---- norm -------------------------------------------------------------
    {
        let (n, c, tpf) = (10usize, 48usize, 5usize);
        let x = r.vec(n * c);
        let md = r.vec(2 * 2 * c);
        let (xb, mdb, y) = (gpu.upload_f32(&x, n, c), gpu.upload_f32(&md, 2, 2 * c), gpu.alloc(n, c));
        norm(gpu, &xb, 0, &y, 0, n, NormOpts { modulate: Some((&mdb, tpf, 0)), ..Default::default() });
        let got = gpu.read(&y);
        let mut want = vec![0f32; n * c];
        for t in 0..n {
            let row = &x[t * c..(t + 1) * c];
            let mean = row.iter().sum::<f32>() / c as f32;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / c as f32;
            for i in 0..c {
                let f = t / tpf;
                want[t * c + i] = (row[i] - mean) / (var + 1e-6).sqrt() * (1.0 + md[f * 2 * c + c + i]) + md[f * 2 * c + i];
            }
        }
        ok &= report("layernorm + modulate", max_err(&got, &want));
    }

    // ---- headnorm + attention ---------------------------------------------
    {
        let (n, heads, d) = (40usize, 3usize, 16usize);
        let c = heads * d;
        let qkv = r.vec(n * 3 * c);
        let wn = r.vec(d);
        let cs: Vec<f32> = (0..n * d / 2).flat_map(|i| { let a = i as f32 * 0.37; [a.cos(), a.sin()] }).collect();
        let b = gpu.upload_f32(&qkv, n, 3 * c);
        let (wnb, csb) = (gpu.upload_f32(&wn, 1, d), gpu.upload_f32(&cs, n, d));
        headnorm(gpu, &b, 0, n, 0, heads, d, &wnb, Some((&csb, 0)));
        headnorm(gpu, &b, 0, n, c, heads, d, &wnb, Some((&csb, 0)));
        let mut e = qkv.clone();
        for t in 0..n {
            for part in 0..2 {
                for h in 0..heads {
                    let o = t * 3 * c + part * c + h * d;
                    let ms = e[o..o + d].iter().map(|v| v * v).sum::<f32>() / d as f32;
                    let mul = 1.0 / (ms + 1e-6).sqrt();
                    for i in (0..d).step_by(2) {
                        let (x1, x2) = (e[o + i] * mul * wn[i], e[o + i + 1] * mul * wn[i + 1]);
                        let (co, si) = (cs[t * d + i], cs[t * d + i + 1]);
                        e[o + i] = x1 * co - x2 * si;
                        e[o + i + 1] = x2 * co + x1 * si;
                    }
                }
            }
        }
        ok &= report("headnorm + rope", max_err(&gpu.read(&b), &e));

        let (sa, sb) = (8usize, 16usize);
        let out = gpu.alloc(n, c);
        let scale = (d as f32).powf(-0.5);
        attention(gpu, Attn { q: &b, q_off: 0, q_row0: 0, nq: n, kv: &b, k_off: c, v_off: 2 * c, nk: n, heads, d, scale, mode: AttnMode::Segments { a: sa, b: sb }, bias: None, out: &out, o_row0: 0 });
        let mut want = vec![0f32; n * c];
        for q in 0..n {
            let (k0, k1) = if q < sa { (0, sa) } else if q < sb { (sa, sb) } else { (0, n) };
            for h in 0..heads {
                let qo = q * 3 * c + h * d;
                let s: Vec<f32> = (k0..k1).map(|j| (0..d).map(|i| e[qo + i] * e[j * 3 * c + c + h * d + i]).sum::<f32>() * scale).collect();
                let m = s.iter().cloned().fold(f32::MIN, f32::max);
                let z: f32 = s.iter().map(|v| (v - m).exp()).sum();
                for (jj, j) in (k0..k1).enumerate() {
                    let p = (s[jj] - m).exp() / z;
                    for i in 0..d {
                        want[q * c + h * d + i] += p * e[j * 3 * c + 2 * c + h * d + i];
                    }
                }
            }
        }
        ok &= report("attention (segments)", max_err(&gpu.read(&out), &want));
    }

    // ---- conv3d -------------------------------------------------------------
    {
        let (t, h, w, ci, co) = (3usize, 5usize, 6usize, 8usize, 6usize);
        let k = [3usize, 3, 3];
        let x = r.vec(t * h * w * ci);
        let prev = r.vec(h * w * ci);
        let wt = r.vec(co * 27 * ci); // (O, kT, kH, kW, I)
        let bias = r.vec(co);
        let taps = 27;
        let co4 = co.div_ceil(4);
        let mut wl = vec![0f32; taps * ci * co4 * 4];
        for ti in 0..taps * ci {
            for o in 0..co {
                wl[ti * co4 * 4 + o] = wt[o * taps * ci + ti];
            }
        }
        let mut bp = bias.clone();
        bp.resize(co4 * 4, 0.0);
        let cv = Conv { w: gpu.upload_f32(&wl, taps * ci, co4 * 4), bias: gpu.upload_f32(&bp, 1, co4 * 4), ci, co, k };
        let xv = Vol { b: gpu.upload_f32(&x, t * h * w, ci), t, h, w, c: ci };
        let pv = Vol { b: gpu.upload_f32(&prev, h * w, ci), t: 1, h, w, c: ci };
        let y = conv3d(gpu, &xv, &cv, ConvOpts { stride: [1, 2, 1], pad_t: 1, prev: Some(&pv), pad_hw: [1, 1], pad_after_hw: [1, 1] });
        let (to, ho, wo) = (t, (h + 2 - 3) / 2 + 1, w);
        assert_eq!((y.t, y.h, y.w), (to, ho, wo));
        let mut want = vec![0f32; to * ho * wo * co];
        for tt in 0..to {
            for yy in 0..ho {
                for xx in 0..wo {
                    for o in 0..co {
                        let mut s = bias[o];
                        for dt in 0..3 {
                            let tl = tt + dt;
                            if tl < 1 { continue; }
                            for dy in 0..3 {
                                let sy = (yy * 2 + dy) as isize - 1;
                                if sy < 0 || sy >= h as isize { continue; }
                                for dx in 0..3 {
                                    let sx = (xx + dx) as isize - 1;
                                    if sx < 0 || sx >= w as isize { continue; }
                                    for i in 0..ci {
                                        let v = if tl == 1 { prev[((sy as usize) * w + sx as usize) * ci + i] } else { x[(((tl - 2) * h + sy as usize) * w + sx as usize) * ci + i] };
                                        s += v * wt[((o * 3 + dt) * 3 + dy) * 3 * ci + dx * ci + i];
                                    }
                                }
                            }
                        }
                        want[((tt * ho + yy) * wo + xx) * co + o] = s;
                    }
                }
            }
        }
        ok &= report("conv3d (causal, stride)", max_err(&gpu.read(&y.b), &want));
    }
    ok
}

/// Throughput of the two matmul kernels and attention at DiT-like sizes.
pub fn bench(gpu: &Gpu) {
    for n in [480usize, 3456] {
        bench_n(gpu, n);
    }
}

fn bench_n(gpu: &Gpu, n: usize) {
    let mut r = Rng(3);
    let (in_dim, out_dim) = (4096usize, 4096usize);
    let x = r.vec(n * in_dim);
    let xb = gpu.upload_f32(&x, n, in_dim);
    let words: Vec<u32> = (0..out_dim * in_dim / 8).map(|_| r.next() ^ (r.next() << 16)).collect();
    let g = in_dim / 64;
    let (scb, _) = r.bf16(out_dim * g);
    let l = QLin { w: gpu.upload_raw(bytemuck::cast_slice(&words)), sc: gpu.upload_raw(&scb), bi: gpu.upload_raw(&scb), bias: None, in_dim, out_dim };
    let (wb, _) = r.bf16(out_dim * in_dim);
    let d = DLin { w: gpu.upload_raw(&wb), bias: None, in_dim, out_dim };
    let y = gpu.alloc(n, out_dim);
    let pre = prep(gpu, &xb, 0, in_dim, 0, n);
    qlinear(gpu, &pre, &l, &y, 0, 0, false);
    dlinear(gpu, &pre, &d, &y, 0, 0, false);
    gpu.wait();
    let macs = (n * in_dim * out_dim) as f64;
    for (name, f) in [("qlinear 4-bit", 0), ("dlinear bf16", 1), ("prep", 2)] {
        let t = Instant::now();
        let reps = 3;
        for _ in 0..reps {
            match f {
                0 => qlinear(gpu, &pre, &l, &y, 0, 0, false),
                1 => dlinear(gpu, &pre, &d, &y, 0, 0, false),
                _ => { prep(gpu, &xb, 0, in_dim, 0, n); }
            }
        }
        gpu.wait();
        let dt = t.elapsed().as_secs_f64() / reps as f64;
        println!("  {name:<14} {n}x{in_dim}->{out_dim}: {:.3} s  ({:.1} G MAC/s)", dt, macs / dt / 1e9);
    }
    let (heads, dd) = (32usize, 128usize);
    let qkv = gpu.alloc(n, 3 * in_dim);
    gpu.write_f32(&qkv, &r.vec(n * 3 * in_dim));
    let out = gpu.alloc(n, in_dim);
    let t = Instant::now();
    attention(gpu, Attn { q: &qkv, q_off: 0, q_row0: 0, nq: n, kv: &qkv, k_off: in_dim, v_off: 2 * in_dim, nk: n, heads, d: dd, scale: 0.088, mode: AttnMode::All, bias: None, out: &out, o_row0: 0 });
    gpu.wait();
    println!("  self-attention {n} tokens x {heads} heads: {:.3} s", t.elapsed().as_secs_f64());
}
