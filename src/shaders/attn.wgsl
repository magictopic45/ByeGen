// Scaled dot-product attention in three passes over a chunk of queries:
//   scores : S[h, q, j] = scale * <Q[q,h], K[k0+j,h]> (+ bias)
//   softmax: in place over j
//   apply  : O[q, h] = sum_j S[h, q, j] * V[k0+j, h]
// The key range [k0, k1) of a query depends on `mode`:
// mode 0: self-attention with conditioning segments: query rows < a see keys [0,a),
//         rows < b see [a,b), other rows see every key.
// mode 1: every query sees every key.
// mode 2: query q sees the `m` keys of its own frame (q / tpf).
struct P { q_stride: u32, q_off: u32, k_stride: u32, k_off: u32, v_off: u32, h: u32, nq: u32, q_row0: u32,
           o_row0: u32, o_stride: u32, nk: u32, mode: u32, a: u32, b: u32, tpf: u32, m: u32,
           scale: f32, flags: u32, bias_sk: u32, q0: u32, qc: u32, kw: u32, dv: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KV: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> AB: array<f32>;
@group(0) @binding(4) var<storage, read_write> S: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<vec4<f32>>;

fn krange(q: u32) -> vec2<u32> {
  let qrow = p.q_row0 + q;
  if (p.mode == 0u) {
    if (qrow < p.a) { return vec2<u32>(0u, p.a); }
    if (qrow < p.b) { return vec2<u32>(p.a, p.b); }
  } else if (p.mode == 2u) {
    let k0 = (q / p.tpf) * p.m;
    return vec2<u32>(k0, k0 + p.m);
  }
  return vec2<u32>(0u, p.nk);
}

@compute @workgroup_size(16, 4, 4)
fn scores(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x; let qi = gid.y; let h = gid.z;
  let q = qi + p.q0;
  if (qi >= p.qc || q >= p.nq || h >= p.h) { return; }
  let kr = krange(q);
  if (j >= kr.y - kr.x) { return; }
  let qb = ((p.q_row0 + q) * p.q_stride + p.q_off) / 4u + h * p.dv;
  let kb = ((kr.x + j) * p.k_stride + p.k_off) / 4u + h * p.dv;
  var s4 = vec4<f32>(0.0);
  for (var i = 0u; i < p.dv; i++) { s4 += Q[qb + i] * KV[kb + i]; }
  var s = (s4.x + s4.y + s4.z + s4.w) * p.scale;
  if ((p.flags & 1u) != 0u) { s += AB[(h * p.nq + q) * p.bias_sk + kr.x + j]; }
  S[(h * p.qc + qi) * p.kw + j] = s;
}

@compute @workgroup_size(16, 4, 1)
fn softmax(@builtin(global_invocation_id) gid: vec3<u32>) {
  let qi = gid.x; let h = gid.y;
  let q = qi + p.q0;
  if (qi >= p.qc || q >= p.nq || h >= p.h) { return; }
  let kr = krange(q);
  let n = kr.y - kr.x;
  let sb = (h * p.qc + qi) * p.kw;
  var mx = -1e30;
  for (var j = 0u; j < n; j++) { mx = max(mx, S[sb + j]); }
  var l = 0.0;
  for (var j = 0u; j < n; j++) { let e = exp(S[sb + j] - mx); S[sb + j] = e; l += e; }
  let inv = 1.0 / l;
  for (var j = 0u; j < n; j++) { S[sb + j] *= inv; }
}

@compute @workgroup_size(8, 8, 4)
fn apply(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = gid.x; let qi = gid.y; let h = gid.z;
  let q = qi + p.q0;
  if (d >= p.dv || qi >= p.qc || q >= p.nq || h >= p.h) { return; }
  let kr = krange(q);
  let n = kr.y - kr.x;
  let sb = (h * p.qc + qi) * p.kw;
  let vb = (kr.x * p.k_stride + p.v_off) / 4u + h * p.dv + d;
  let vs = p.k_stride / 4u;
  var acc = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  var j = 0u;
  for (; j + 1u < n; j += 2u) {
    acc += S[sb + j] * KV[vb + j * vs];
    acc2 += S[sb + j + 1u] * KV[vb + (j + 1u) * vs];
  }
  if (j < n) { acc += S[sb + j] * KV[vb + j * vs]; }
  O[((p.o_row0 + q) * p.o_stride) / 4u + h * p.dv + d] = acc + acc2;
}
