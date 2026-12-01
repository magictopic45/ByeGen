// Tiled 4-bit linear layer (MLX packing, group size 64).
// A workgroup computes a 64-output x 32-token tile. For each group of 64 inputs it
// loads the 64x64 weight tile once (coalesced, unpacked into shared memory) and the
// 32x64 activation tile, then every thread does 2 outputs x 4 tokens from shared memory.
// Weights are therefore read once per 32 tokens instead of once per 8, and contiguously.
struct P { in_dim: u32, out_dim: u32, g: u32, wpr: u32, nb0: u32, n: u32, y_stride: u32, y_off: u32, y_row0: u32, flags: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> S4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> W: array<u32>;
@group(0) @binding(4) var<storage, read> SC: array<u32>;
@group(0) @binding(5) var<storage, read> BI: array<u32>;
@group(0) @binding(6) var<storage, read> BIAS: array<f32>;
@group(0) @binding(7) var<storage, read_write> Y: array<f32>;

const WR: u32 = 65u; // padded row stride: avoids shared-memory bank conflicts
var<workgroup> WS: array<f32, 4160>;        // 64 outputs x 64 inputs
var<workgroup> XS: array<vec4<f32>, 512>;   // 8 token blocks x 64 inputs
var<workgroup> SCS: array<f32, 64>;
var<workgroup> BIS: array<f32, 64>;
var<workgroup> SS: array<vec4<f32>, 8>;

fn bf16(w: u32, i: u32) -> f32 { return bitcast<f32>(((w >> ((i & 1u) * 16u)) & 0xffffu) << 16u); }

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
  for (var g = 0u; g < p.g; g++) {
    for (var r = 0u; r < 2u; r++) {
      let wi = t * 2u + r;          // 0..511: 64 rows x 8 words
      let row = wi / 8u;
      let col = wi % 8u;
      let o = o0 + row;
      var w = 0u;
      if (o < p.out_dim) { w = W[o * p.wpr + g * 8u + col]; }
      let base = row * WR + col * 8u;
      for (var k = 0u; k < 8u; k++) { WS[base + k] = f32((w >> (4u * k)) & 15u); }
      let xi = t * 2u + r;          // 0..511: 8 blocks x 64 inputs
      XS[xi] = X4[(nb_base + xi / 64u) * p.in_dim + g * 64u + (xi % 64u)];
    }
    if (t < 64u) {
      let o = o0 + t;
      var sc = 0.0;
      var bi = 0.0;
      if (o < p.out_dim) { let qi = o * p.g + g; sc = bf16(SC[qi >> 1u], qi); bi = bf16(BI[qi >> 1u], qi); }
      SCS[t] = sc;
      BIS[t] = bi;
    } else if (t < 72u) {
      SS[t - 64u] = S4[(nb_base + t - 64u) * p.g + g];
    }
    workgroupBarrier();
    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    let r0 = ol * WR;
    let r1 = (ol + 32u) * WR;
    let xb = tb * 64u;
    for (var i = 0u; i < 64u; i++) {
      let x = XS[xb + i];
      c0 += WS[r0 + i] * x;
      c1 += WS[r1 + i] * x;
    }
    a0 += SCS[ol] * c0 + BIS[ol] * SS[tb];
    a1 += SCS[ol + 32u] * c1 + BIS[ol + 32u] * SS[tb];
    workgroupBarrier();
  }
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
