// Linear layer evaluated directly on MLX 4-bit packed weights (group size 64):
//   w[o,i] = q[o,i] * scale[o,i/64] + bias[o,i/64],  q = 4-bit nibble.
// One invocation = one output feature for two blocks of 4 tokens (8 tokens),
// so each weight word is fetched and unpacked once for 8 tokens.
struct P { in_dim: u32, out_dim: u32, g: u32, wpr: u32, nb0: u32, n: u32, y_stride: u32, y_off: u32, y_row0: u32, flags: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> S4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> W: array<u32>;
@group(0) @binding(4) var<storage, read> SC: array<u32>;
@group(0) @binding(5) var<storage, read> BI: array<u32>;
@group(0) @binding(6) var<storage, read> BIAS: array<f32>;
@group(0) @binding(7) var<storage, read_write> Y: array<f32>;

fn bf16(w: u32, i: u32) -> f32 { return bitcast<f32>(((w >> ((i & 1u) * 16u)) & 0xffffu) << 16u); }

fn store(n: u32, o: u32, v: vec4<f32>) {
  let acc_mode = (p.flags & 1u) != 0u;
  for (var c = 0u; c < 4u; c++) {
    if (n + c < p.n) {
      let yi = (p.y_row0 + n + c) * p.y_stride + p.y_off + o;
      if (acc_mode) { Y[yi] += v[c]; } else { Y[yi] = v[c]; }
    }
  }
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let o = gid.x;
  let nb = gid.y * 2u + p.nb0;
  if (o >= p.out_dim) { return; }
  var out0 = vec4<f32>(0.0);
  var out1 = vec4<f32>(0.0);
  let wrow = o * p.wpr;
  let xrow0 = nb * p.in_dim;
  let xrow1 = xrow0 + p.in_dim;
  let srow = nb * p.g;
  let qrow = o * p.g;
  for (var g = 0u; g < p.g; g++) {
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    let wb = wrow + g * 8u;
    let xo = g * 64u;
    for (var k = 0u; k < 8u; k++) {
      let w = W[wb + k];
      let x0 = xrow0 + xo + k * 8u;
      let x1 = xrow1 + xo + k * 8u;
      let q0 = f32(w & 15u);
      let q1 = f32((w >> 4u) & 15u);
      let q2 = f32((w >> 8u) & 15u);
      let q3 = f32((w >> 12u) & 15u);
      let q4 = f32((w >> 16u) & 15u);
      let q5 = f32((w >> 20u) & 15u);
      let q6 = f32((w >> 24u) & 15u);
      let q7 = f32(w >> 28u);
      a0 += q0 * X4[x0] + q1 * X4[x0 + 1u] + q2 * X4[x0 + 2u] + q3 * X4[x0 + 3u]
          + q4 * X4[x0 + 4u] + q5 * X4[x0 + 5u] + q6 * X4[x0 + 6u] + q7 * X4[x0 + 7u];
      a1 += q0 * X4[x1] + q1 * X4[x1 + 1u] + q2 * X4[x1 + 2u] + q3 * X4[x1 + 3u]
          + q4 * X4[x1 + 4u] + q5 * X4[x1 + 5u] + q6 * X4[x1 + 6u] + q7 * X4[x1 + 7u];
    }
    let qi = qrow + g;
    let sc = bf16(SC[qi >> 1u], qi);
    let bi = bf16(BI[qi >> 1u], qi);
    out0 += sc * a0 + bi * S4[srow + g];
    out1 += sc * a1 + bi * S4[srow + p.g + g];
  }
  if ((p.flags & 2u) != 0u) { out0 += vec4<f32>(BIAS[o]); out1 += vec4<f32>(BIAS[o]); }
  store(nb * 4u, o, out0);
  store(nb * 4u + 4u, o, out1);
}
