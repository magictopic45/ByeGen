// GPU-driven Gaussian pipeline: project + cull + compact, then a one-pass
// 16-bit radix (counting) sort back-to-front, and the indirect draw arguments.
// Nothing is read back to the CPU.
struct Cam { view: mat4x4<f32>, fx: f32, fy: f32, w: f32, h: f32, n: u32, near: f32, far: f32, pad: u32, gw: u32, gh: u32, aw: u32, ah: u32, rect: vec4<f32> }
@group(0) @binding(0) var<uniform> cam: Cam;
// Persistent structure-of-arrays attributes.
@group(0) @binding(1) var<storage, read> POS: array<vec4<f32>>;   // xyz, opacity
@group(0) @binding(2) var<storage, read> ROT: array<vec4<f32>>;   // quaternion xyzw
@group(0) @binding(3) var<storage, read> SCL: array<vec4<f32>>;   // xyz, unused
// Per-frame data.
@group(0) @binding(4) var<storage, read_write> PA: array<vec4<f32>>;  // centre px, axis 1 px
@group(0) @binding(5) var<storage, read_write> PB: array<vec4<f32>>;  // axis 2 px, opacity, source index
@group(0) @binding(6) var<storage, read_write> KEYS: array<u32>;
@group(0) @binding(7) var<storage, read_write> HIST: array<atomic<u32>>;   // 65536 bins
@group(0) @binding(8) var<storage, read_write> CNT: array<atomic<u32>>;    // [visible count]
@group(0) @binding(9) var<storage, read_write> SORTED: array<u32>;
@group(0) @binding(10) var<storage, read_write> IND: array<u32>;           // indirect draw args
// Neural guide of the current frame, on a gw x gh grid over the avatar (deformGaussians).
@group(0) @binding(11) var<storage, read> FLOW: array<vec4<f32>>;   // canonical point: dx, dy (fraction), detail confidence
@group(0) @binding(12) var<storage, read> GUIDE: array<vec4<f32>>;  // guide frame rgb
@group(0) @binding(13) var<storage, read_write> PC: array<vec4<f32>>; // per visible slot: final colour
@group(0) @binding(14) var<storage, read> COL: array<vec4<f32>>;      // photo colour
@group(0) @binding(15) var<storage, read> LOW: array<vec4<f32>>;      // photo low-pass at guide resolution

fn bilerp_flow(g: vec2<f32>) -> vec4<f32> {
  let gx = clamp(g.x, 0.0, f32(cam.gw) - 1.0); let gy = clamp(g.y, 0.0, f32(cam.gh) - 1.0);
  let x0 = u32(gx); let y0 = u32(gy);
  let x1 = min(x0 + 1u, cam.gw - 1u); let y1 = min(y0 + 1u, cam.gh - 1u);
  let fx = gx - f32(x0); let fy = gy - f32(y0);
  return mix(mix(FLOW[y0 * cam.gw + x0], FLOW[y0 * cam.gw + x1], fx), mix(FLOW[y1 * cam.gw + x0], FLOW[y1 * cam.gw + x1], fx), fy);
}
fn bilerp_guide(g: vec2<f32>) -> vec4<f32> {
  let gx = clamp(g.x, 0.0, f32(cam.gw) - 1.0); let gy = clamp(g.y, 0.0, f32(cam.gh) - 1.0);
  let x0 = u32(gx); let y0 = u32(gy);
  let x1 = min(x0 + 1u, cam.gw - 1u); let y1 = min(y0 + 1u, cam.gh - 1u);
  let fx = gx - f32(x0); let fy = gy - f32(y0);
  return mix(mix(GUIDE[y0 * cam.gw + x0], GUIDE[y0 * cam.gw + x1], fx), mix(GUIDE[y1 * cam.gw + x0], GUIDE[y1 * cam.gw + x1], fx), fy);
}

@compute @workgroup_size(256)
fn clear(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < 65536u) { atomicStore(&HIST[gid.x], 0u); }
  if (gid.x == 0u) { atomicStore(&CNT[0], 0u); }
}

fn quat_mat(q: vec4<f32>) -> mat3x3<f32> {
  let x = q.x; let y = q.y; let z = q.z; let w = q.w;
  return mat3x3<f32>(
    vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
    vec3<f32>(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
    vec3<f32>(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)));
}

@compute @workgroup_size(256)
fn project(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= cam.n) { return; }
  let p = POS[i];
  if (p.w < 0.004) { return; }
  // Deform (subject only). `rect` is the subject rectangle in the frame, the only region
  // the neural guide covers; `m` is 1 inside it and fades to 0 at its border, so the
  // background keeps the photo untouched and costs no diffusion at all.
  let aspect = f32(cam.aw) / f32(cam.ah);
  let uv = vec2<f32>(p.x / aspect + 0.5, 0.5 - p.y);
  let size = cam.rect.zw - cam.rect.xy;
  let ruv = (uv - cam.rect.xy) / size;
  let gdim = vec2<f32>(f32(cam.gw), f32(cam.gh));
  let cg = ruv * gdim - vec2<f32>(0.5);
  let edge = min(min(ruv.x, 1.0 - ruv.x) * gdim.x, min(ruv.y, 1.0 - ruv.y) * gdim.y);
  let m = clamp(edge / 3.0, 0.0, 1.0);
  var f = vec4<f32>(0.0, 0.0, 1.0, 0.0);
  if (SCL[i].w < 0.5 && m > 0.0) { f = bilerp_flow(cg); }
  let dsp = f.xy * m;
  let moved = p.xyz + vec3<f32>(dsp.x * size.x * aspect, -dsp.y * size.y, 0.0);
  // Shape, mouth and hands come from the guide; the photo adds its fine detail where the
  // tracked surface still matches (confidence f.z).
  let gcol = bilerp_guide(cg + dsp * gdim);
  let photo = COL[i].rgb;
  let fin = mix(photo, gcol.rgb + f.z * (photo - LOW[i].rgb), m);
  let c4 = cam.view * vec4<f32>(moved, 1.0);
  let z = -c4.z;                       // camera looks down -z
  if (z < cam.near || z > cam.far) { return; }
  let c = vec3<f32>(c4.x, c4.y, z);
  // 3D covariance in camera space.
  let s = SCL[i].xyz;
  let R = quat_mat(ROT[i]);
  let M = mat3x3<f32>(R[0] * s.x, R[1] * s.y, R[2] * s.z);
  let V = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
  let F = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, -1.0));
  let T = F * V * M;
  let S3 = T * transpose(T);
  // Perspective Jacobian (u = fx x/z + w/2, v = h/2 - fy y/z).
  let j0 = vec3<f32>(cam.fx / z, 0.0, -cam.fx * c.x / (z * z));
  let j1 = vec3<f32>(0.0, -cam.fy / z, cam.fy * c.y / (z * z));
  let a = dot(j0, S3 * j0) + 0.1;
  let b = dot(j0, S3 * j1);
  let d = dot(j1, S3 * j1) + 0.1;
  let mid = 0.5 * (a + d);
  let rad = sqrt(max(mid * mid - (a * d - b * b), 1e-9));
  let l1 = mid + rad;
  let l2 = max(mid - rad, 1e-6);
  var e1 = vec2<f32>(b, l1 - a);
  if (dot(e1, e1) < 1e-12) { e1 = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), a >= d); }
  e1 = normalize(e1);
  let e2 = vec2<f32>(-e1.y, e1.x);
  let centre = vec2<f32>(cam.fx * c.x / z + 0.5 * cam.w, 0.5 * cam.h - cam.fy * c.y / z);
  let r = 3.0 * sqrt(l1);
  if (centre.x + r < 0.0 || centre.x - r > cam.w || centre.y + r < 0.0 || centre.y - r > cam.h) { return; }
  let slot = atomicAdd(&CNT[0], 1u);   // compaction of the visible set
  PA[slot] = vec4<f32>(centre, e1 * sqrt(l1));
  PB[slot] = vec4<f32>(e2 * sqrt(l2), p.w, bitcast<f32>(i));
  PC[slot] = vec4<f32>(clamp(fin, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  let key = u32(clamp((cam.far - z) / (cam.far - cam.near), 0.0, 1.0) * 65535.0);  // far first
  KEYS[slot] = key;
  atomicAdd(&HIST[key], 1u);
}

@compute @workgroup_size(1)
fn prefix() {
  var sum = 0u;
  for (var k = 0u; k < 65536u; k++) {
    let c = atomicLoad(&HIST[k]);
    atomicStore(&HIST[k], sum);
    sum += c;
  }
  IND[0] = 4u;      // vertexCount
  IND[1] = sum;     // instanceCount = visible Gaussians, computed on the GPU
  IND[2] = 0u;
  IND[3] = 0u;
}

@compute @workgroup_size(256)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= atomicLoad(&CNT[0])) { return; }
  let dst = atomicAdd(&HIST[KEYS[v]], 1u);
  SORTED[dst] = v;
}
