// Row-wise normalisation over the last axis.
// kind 0: LayerNorm, 1: RMS norm (mean of squares), 2: L2 normalise * sqrt(C) (Wan VAE).
// flags 1: * weight, 2: + bias, 4: AdaLN modulate with per-frame (shift, scale), 8: SiLU after.
struct P { n: u32, c: u32, x_row0: u32, y_row0: u32, kind: u32, flags: u32, eps: f32, tpf: u32, f_row0: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> WT: array<f32>;
@group(0) @binding(3) var<storage, read> BS: array<f32>;
@group(0) @binding(4) var<storage, read> MD: array<f32>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x + gid.y * 32768u;
  if (r >= p.n) { return; }
  let xb = (p.x_row0 + r) * p.c;
  let yb = (p.y_row0 + r) * p.c;
  var mean = 0.0;
  var mul = 1.0;
  if (p.kind == 0u) {
    var s = 0.0;
    for (var i = 0u; i < p.c; i++) { s += X[xb + i]; }
    mean = s / f32(p.c);
    var v = 0.0;
    for (var i = 0u; i < p.c; i++) { let d = X[xb + i] - mean; v += d * d; }
    mul = inverseSqrt(v / f32(p.c) + p.eps);
  } else {
    var v = 0.0;
    for (var i = 0u; i < p.c; i++) { let d = X[xb + i]; v += d * d; }
    if (p.kind == 1u) { mul = inverseSqrt(v / f32(p.c) + p.eps); }
    else { mul = sqrt(f32(p.c)) / sqrt(max(v, 1e-12)); }
  }
  let mb = ((p.f_row0 + r) / p.tpf) * 2u * p.c;
  for (var i = 0u; i < p.c; i++) {
    var y = (X[xb + i] - mean) * mul;
    if ((p.flags & 1u) != 0u) { y *= WT[i]; }
    if ((p.flags & 2u) != 0u) { y += BS[i]; }
    if ((p.flags & 4u) != 0u) { y = y * (1.0 + MD[mb + p.c + i]) + MD[mb + i]; }
    if ((p.flags & 8u) != 0u) { y = y / (1.0 + exp(clamp(-y, -80.0, 80.0))); }
    Y[yb + i] = y;
  }
}
