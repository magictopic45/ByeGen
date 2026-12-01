// Causal 3D convolution, channels-last. The logical input along time is
// zeros(pad_t) ++ PREV (prev_t frames) ++ X (t frames); spatial zero padding
// is implicit. Weights are laid out [(tap*ci_n + ci) * co4_n + co4] as vec4.
struct P { t: u32, h: u32, w: u32, ci: u32, co: u32, co4: u32, kt: u32, kh: u32,
           kw: u32, st: u32, sh: u32, sw: u32, pad_t: u32, prev_t: u32, ph: u32, pw: u32,
           to: u32, ho: u32, wo: u32, z0: u32, flags: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> PREV: array<f32>;
@group(0) @binding(3) var<storage, read> WT: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> BIAS: array<f32>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(4, 8, 2)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c4 = gid.x;
  let xo = gid.y;
  let z = gid.z + p.z0;
  if (c4 >= p.co4 || xo >= p.wo || z >= p.to * p.ho) { return; }
  let tout = z / p.ho;
  let yo = z % p.ho;
  var acc = vec4<f32>(0.0);
  for (var dt = 0u; dt < p.kt; dt++) {
    let tt = tout * p.st + dt;
    if (tt < p.pad_t) { continue; }
    let tl = tt - p.pad_t;
    let from_prev = tl < p.prev_t;
    let tf = select(tl - p.prev_t, tl, from_prev);
    for (var dy = 0u; dy < p.kh; dy++) {
      let yy = yo * p.sh + dy;
      if (yy < p.ph || yy - p.ph >= p.h) { continue; }
      for (var dx = 0u; dx < p.kw; dx++) {
        let xx = xo * p.sw + dx;
        if (xx < p.pw || xx - p.pw >= p.w) { continue; }
        let xb = ((tf * p.h + (yy - p.ph)) * p.w + (xx - p.pw)) * p.ci;
        let wb = (((dt * p.kh + dy) * p.kw + dx) * p.ci) * p.co4 + c4;
        if (from_prev) {
          for (var ci = 0u; ci < p.ci; ci++) { acc += PREV[xb + ci] * WT[wb + ci * p.co4]; }
        } else {
          for (var ci = 0u; ci < p.ci; ci++) { acc += X[xb + ci] * WT[wb + ci * p.co4]; }
        }
      }
    }
  }
  let yb = ((tout * p.ho + yo) * p.wo + xo) * p.co;
  for (var c = 0u; c < 4u; c++) {
    let co = c4 * 4u + c;
    if (co < p.co) { Y[yb + co] = acc[c] + BIAS[co]; }
  }
}
