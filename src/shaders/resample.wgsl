// op 0: nearest 2x spatial upsample  X[T,H,W,C] -> Y[T,2H,2W,C]
// op 1: temporal un-shuffle          X[T,H,W,2C] -> Y[2T,H,W,C], Y[2t+s,p,c] = X[t,p,s*C+c]
struct P { t: u32, h: u32, w: u32, c: u32, op: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let r = gid.y + gid.z * 32768u;
  if (c >= p.c) { return; }
  if (p.op == 0u) {
    let ho = p.h * 2u; let wo = p.w * 2u;
    if (r >= p.t * ho * wo) { return; }
    let xo = r % wo; let yo = (r / wo) % ho; let t = r / (wo * ho);
    Y[r * p.c + c] = X[((t * p.h + yo / 2u) * p.w + xo / 2u) * p.c + c];
  } else {
    let hw = p.h * p.w;
    if (r >= 2u * p.t * hw) { return; }
    let pix = r % hw; let t2 = r / hw;
    Y[r * p.c + c] = X[((t2 / 2u) * hw + pix) * 2u * p.c + (t2 % 2u) * p.c + c];
  }
}
