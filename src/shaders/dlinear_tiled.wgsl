// Tiled dense linear layer on bf16 weights (same tiling as qlinear_tiled.wgsl).
struct P { in_dim: u32, x4_stride: u32, x_off: u32, out_dim: u32, w_stride: u32, w_row0: u32, nb0: u32, n: u32,
           y_stride: u32, y_off: u32, y_row0: u32, flags: u32, scale: f32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> W: array<u32>;
@group(0) @binding(3) var<storage, read> BIAS: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

const WR: u32 = 65u;
var<workgroup> WS: array<f32, 4160>;
var<workgroup> XS: array<vec4<f32>, 512>;

fn store(n: u32, o: u32, v: vec4<f32>) {
  if (o >= p.out_dim) { return; }
  let acc_mode = (p.flags & 1u) != 0u;
  for (var c = 0u; c < 4u; c++) {
    if (n + c < p.n) {
      let yi = (p.y_row0 + n + c) * p.y_stride + p.y_off + o;
      if (acc_mode) { Y[yi] += v[c]; } else { Y[yi] = v[c]; }
    }
  }
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let o0 = wid.x * 64u;
  let nb_base = p.nb0 + wid.y * 8u;
  let ol = t % 32u;
  let tb = t / 32u;
  var a0 = vec4<f32>(0.0);
  var a1 = vec4<f32>(0.0);
  let kt_n = p.in_dim / 64u;
  for (var kt = 0u; kt < kt_n; kt++) {
    for (var r = 0u; r < 8u; r++) {
      let wi = t * 8u + r;          // 0..2047: 64 rows x 32 words
      let row = wi / 32u;
      let col = wi % 32u;
      let o = o0 + row;
      var w = 0u;
      if (o < p.out_dim) { w = W[(((p.w_row0 + o) * p.w_stride + kt * 64u) >> 1u) + col]; }
      WS[row * WR + col * 2u] = bitcast<f32>(w << 16u);
      WS[row * WR + col * 2u + 1u] = bitcast<f32>(w & 0xffff0000u);
    }
    for (var r = 0u; r < 2u; r++) {
      let xi = t * 2u + r;
      XS[xi] = X4[(nb_base + xi / 64u) * p.x4_stride + p.x_off + kt * 64u + (xi % 64u)];
    }
    workgroupBarrier();
    let r0 = ol * WR;
    let r1 = (ol + 32u) * WR;
    let xb = tb * 64u;
    for (var i = 0u; i < 64u; i++) {
      let x = XS[xb + i];
      a0 += WS[r0 + i] * x;
      a1 += WS[r1 + i] * x;
    }
    workgroupBarrier();
  }
  a0 *= p.scale;
  a1 *= p.scale;
  let o_a = o0 + ol;
  let o_b = o0 + ol + 32u;
  if ((p.flags & 2u) != 0u) {
    if (o_a < p.out_dim) { a0 += vec4<f32>(BIAS[o_a]); }
    if (o_b < p.out_dim) { a1 += vec4<f32>(BIAS[o_b]); }
  }
  let n = (nb_base + tb) * 4u;
  store(n, o_a, a0);
  store(n, o_b, a1);
}
