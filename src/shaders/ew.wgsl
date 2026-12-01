// Element-wise ops, in place on A.
struct P { rows: u32, cols: u32, a_row0: u32, b_row0: u32, op: u32, s: f32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;

// The tanh argument is clamped: Metal's tanh returns NaN for large inputs.
fn gelu_tanh(x: f32) -> f32 { return 0.5 * x * (1.0 + tanh(clamp(0.7978845608 * (x + 0.044715 * x * x * x), -15.0, 15.0))); }
fn erf(x: f32) -> f32 {
  let s = sign(x); let a = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
  return s * y;
}
fn silu(x: f32) -> f32 { return x / (1.0 + exp(clamp(-x, -80.0, 80.0))); }

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let r = gid.y + gid.z * 32768u;
  if (c >= p.cols || r >= p.rows) { return; }
  let ai = (p.a_row0 + r) * p.cols + c;
  let bi = (p.b_row0 + r) * p.cols + c;
  let a = A[ai];
  var y = a;
  switch (p.op) {
    case 0u { y = silu(a) * B[bi]; }
    case 1u { y = a + p.s * B[bi]; }
    case 2u { y = a * gelu_tanh(B[bi]); }
    case 3u { y = 0.5 * a * (1.0 + erf(a * 0.70710678118)); }
    case 4u { y = max(a, 0.0); }
    case 5u { y = silu(a); }
    case 6u { y = gelu_tanh(a); }
    case 7u { y = clamp(a, -1.0, 1.0); }
    default { y = a * p.s; }
  }
  A[ai] = y;
}
