// Dense linear layer on raw bfloat16 weights (two bf16 per u32 word).
// Y[n, y_off+o] (+)= scale * sum_i W[w_row0+o, i] * X[n, x_off+i] + bias[o]
struct P { in_dim: u32, x4_stride: u32, x_off: u32, out_dim: u32, w_stride: u32, w_row0: u32, nb0: u32, n: u32,
           y_stride: u32, y_off: u32, y_row0: u32, flags: u32, scale: f32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> W: array<u32>;
@group(0) @binding(3) var<storage, read> BIAS: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let o = gid.x;
  let nb = gid.y + p.nb0;
  if (o >= p.out_dim) { return; }
  var acc = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  let wb = ((p.w_row0 + o) * p.w_stride) >> 1u;
  let xb = nb * p.x4_stride + p.x_off;
  let half = p.in_dim >> 1u;
  for (var k = 0u; k < half; k++) {
    let w = W[wb + k];
    acc += bitcast<f32>(w << 16u) * X4[xb + 2u * k];
    acc2 += bitcast<f32>(w & 0xffff0000u) * X4[xb + 2u * k + 1u];
  }
  var out = (acc + acc2) * p.scale;
  if ((p.flags & 2u) != 0u) { out += vec4<f32>(BIAS[o]); }
  let n = nb * 4u;
  let acc_mode = (p.flags & 1u) != 0u;
  for (var c = 0u; c < 4u; c++) {
    if (n + c < p.n) {
      let yi = (p.y_row0 + n + c) * p.y_stride + p.y_off + o;
      if (acc_mode) { Y[yi] += out[c]; } else { Y[yi] = out[c]; }
    }
  }
}
