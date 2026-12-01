// Repack rows of X into 4-token blocks (one vec4 per input feature) and
// compute the per-group (64 features) sums needed by the 4-bit bias term.
struct P { in_dim: u32, x_stride: u32, x_off: u32, x_row0: u32, n: u32, nb0: u32, g: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> X4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> S4: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x;
  let nb = gid.y + p.nb0;
  if (g >= p.g) { return; }
  let n = nb * 4u;
  var s = vec4<f32>(0.0);
  for (var i = 0u; i < 64u; i++) {
    let c = g * 64u + i;
    let col = p.x_off + c;
    var v = vec4<f32>(0.0);
    if (n < p.n) { v.x = X[(p.x_row0 + n) * p.x_stride + col]; }
    if (n + 1u < p.n) { v.y = X[(p.x_row0 + n + 1u) * p.x_stride + col]; }
    if (n + 2u < p.n) { v.z = X[(p.x_row0 + n + 2u) * p.x_stride + col]; }
    if (n + 3u < p.n) { v.w = X[(p.x_row0 + n + 3u) * p.x_stride + col]; }
    X4[nb * p.in_dim + c] = v;
    s += v;
  }
  S4[nb * p.g + g] = s;
}
