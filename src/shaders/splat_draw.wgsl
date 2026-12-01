// Universal Gaussian shader: every Gaussian is one instance of a procedural
// 4-vertex quad; the whole avatar is a single indirect draw call.
struct Cam { view: mat4x4<f32>, fx: f32, fy: f32, w: f32, h: f32, n: u32, near: f32, far: f32, pad: u32, gw: u32, gh: u32, aw: u32, ah: u32, rect: vec4<f32> }
@group(0) @binding(0) var<uniform> cam: Cam;
@group(0) @binding(1) var<storage, read> PA: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> PB: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> SORTED: array<u32>;
@group(0) @binding(5) var<storage, read> PC: array<vec4<f32>>;

struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) col: vec4<f32> }

@vertex
fn gaussianVertex(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  let s = SORTED[ii];
  let a = PA[s];
  let b = PB[s];
  let corner = vec2<f32>(f32(vi & 1u) * 2.0 - 1.0, f32(vi >> 1u) * 2.0 - 1.0) * 3.0;
  let px = a.xy + corner.x * a.zw + corner.y * b.xy;
  var o: VOut;
  o.pos = vec4<f32>(px.x / cam.w * 2.0 - 1.0, 1.0 - px.y / cam.h * 2.0, 0.0, 1.0);
  o.uv = corner;
  o.col = vec4<f32>(PC[s].rgb, b.z);
  return o;
}

@fragment
fn gaussianFragment(i: VOut) -> @location(0) vec4<f32> {
  let d2 = dot(i.uv, i.uv);
  if (d2 > 9.0) { discard; }
  let alpha = i.col.a * exp(-0.5 * d2);       // G(x) = exp(-0.5 xᵀ Σ⁻¹ x)
  if (alpha < 0.004) { discard; }
  return vec4<f32>(i.col.rgb * alpha, alpha);  // premultiplied alpha
}
