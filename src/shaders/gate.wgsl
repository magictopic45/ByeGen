// Gated residual: X[x_row0+r, c] += G[frame(r), c] * Y[y_row0+r, c]
struct P { rows: u32, cols: u32, x_row0: u32, y_row0: u32, tpf: u32, flags: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> X: array<f32>;
@group(0) @binding(2) var<storage, read> Y: array<f32>;
@group(0) @binding(3) var<storage, read> G: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let r = gid.y + gid.z * 32768u;
  if (c >= p.cols || r >= p.rows) { return; }
  var g = 1.0;
  if ((p.flags & 1u) != 0u) { g = G[((p.x_row0 + r) / p.tpf) * p.cols + c]; }
  X[(p.x_row0 + r) * p.cols + c] += g * Y[(p.y_row0 + r) * p.cols + c];
}
