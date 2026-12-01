// Per-head RMS norm (x * rsqrt(mean(x^2)+eps) * weight) followed by optional
// rotary position embedding, in place on a [rows, stride] buffer.
struct P { rows: u32, row0: u32, stride: u32, col_off: u32, h: u32, d: u32, eps: f32, flags: u32, cs_row0: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> B: array<f32>;
@group(0) @binding(2) var<storage, read> WN: array<f32>;
@group(0) @binding(3) var<storage, read> CS: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let h = gid.x;
  let r = gid.y + gid.z * 32768u;
  if (h >= p.h || r >= p.rows) { return; }
  let b = (p.row0 + r) * p.stride + p.col_off + h * p.d;
  var v = 0.0;
  for (var i = 0u; i < p.d; i++) { let x = B[b + i]; v += x * x; }
  let mul = inverseSqrt(v / f32(p.d) + p.eps);
  let rope = (p.flags & 1u) != 0u;
  let cb = (p.cs_row0 + r) * p.d;
  for (var i = 0u; i < p.d; i += 2u) {
    let x1 = B[b + i] * mul * WN[i];
    let x2 = B[b + i + 1u] * mul * WN[i + 1u];
    if (rope) {
      let c = CS[cb + i];
      let s = CS[cb + i + 1u];
      B[b + i] = x1 * c - x2 * s;
      B[b + i + 1u] = x2 * c + x1 * s;
    } else {
      B[b + i] = x1;
      B[b + i + 1u] = x2;
    }
  }
}
