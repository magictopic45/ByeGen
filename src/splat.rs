//! Persistent Gaussian avatar: structure-of-arrays storage buffers, GPU-driven
//! projection / culling / compaction / sort, and a single instanced indirect
//! draw call for the whole avatar (roadmap steps 1-3).

use crate::gpu::{Buf, Gpu};
use eframe::wgpu;
use std::sync::Arc;

const COMPUTE: &str = include_str!("shaders/splat_compute.wgsl");
const DRAW: &str = include_str!("shaders/splat_draw.wgsl");

/// GaussianStorage: persistent GPU buffers, one array per attribute.
pub struct Avatar {
    pub n: usize,
    pub w: usize,
    pub h: usize,
    pos: Buf, // xyz + opacity
    rot: Buf, // quaternion
    scl: Buf, // xyz
    col: Buf, // photo rgb
    low: Buf, // photo low-pass at guide resolution
    pub rect: [f32; 4],
}

/// Box-downsample `[h, w, 3]` to `gw x gh`.
pub fn downsample(rgb: &[f32], w: usize, h: usize, gw: usize, gh: usize) -> Vec<f32> {
    let mut o = vec![0f32; gw * gh * 3];
    for gy in 0..gh {
        for gx in 0..gw {
            let (x0, x1) = (gx * w / gw, ((gx + 1) * w / gw).max(gx * w / gw + 1));
            let (y0, y1) = (gy * h / gh, ((gy + 1) * h / gh).max(gy * h / gh + 1));
            let mut s = [0f32; 3];
            for y in y0..y1 {
                for x in x0..x1 {
                    for c in 0..3 {
                        s[c] += rgb[(y * w + x) * 3 + c];
                    }
                }
            }
            let n = ((x1 - x0) * (y1 - y0)) as f32;
            for c in 0..3 {
                o[(gy * gw + gx) * 3 + c] = s[c] / n;
            }
        }
    }
    o
}

fn upsample(low: &[f32], gw: usize, gh: usize, w: usize, h: usize) -> Vec<f32> {
    let mut o = vec![0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let gx = ((x as f32 + 0.5) / w as f32 * gw as f32 - 0.5).clamp(0.0, gw as f32 - 1.0);
            let gy = ((y as f32 + 0.5) / h as f32 * gh as f32 - 0.5).clamp(0.0, gh as f32 - 1.0);
            let (x0, y0) = (gx as usize, gy as usize);
            let (x1, y1) = ((x0 + 1).min(gw - 1), (y0 + 1).min(gh - 1));
            let (fx, fy) = (gx - x0 as f32, gy - y0 as f32);
            for c in 0..3 {
                let at = |xx: usize, yy: usize| low[(yy * gw + xx) * 3 + c];
                o[(y * w + x) * 3 + c] = (at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx) * (1.0 - fy) + (at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx) * fy;
            }
        }
    }
    o
}

/// `buildGaussianAvatar()`: one Gaussian per pixel of the photo on a plane (no depth
/// estimation yet), plus a coarser static background layer just behind it that fills any
/// gap the moving subject opens. `rect` (x0, y0, x1, y1 in [0, 1]) is the subject
/// rectangle covered by the `gw x gh` neural guide; each Gaussian also stores the photo's
/// low-pass at guide resolution so the renderer can add back only the fine detail.
/// `rgb` is `[h, w, 3]` in [0, 1].
pub fn build_gaussian_avatar(gpu: &Gpu, rgb: &[f32], w: usize, h: usize, gw: usize, gh: usize, rect: [f32; 4]) -> Avatar {
    // Low-pass of the subject rectangle only.
    let (rx0, ry0) = ((rect[0] * w as f32).round() as usize, (rect[1] * h as f32).round() as usize);
    let (rx1, ry1) = (((rect[2] * w as f32).round() as usize).clamp(rx0 + 1, w), ((rect[3] * h as f32).round() as usize).clamp(ry0 + 1, h));
    let (rw, rh) = (rx1 - rx0, ry1 - ry0);
    let mut sub = Vec::with_capacity(rw * rh * 3);
    for y in ry0..ry1 {
        sub.extend_from_slice(&rgb[(y * w + rx0) * 3..(y * w + rx1) * 3]);
    }
    let sub_low = upsample(&downsample(&sub, rw, rh, gw, gh), gw, gh, rw, rh);
    let low_at = |x: usize, y: usize, c: usize| -> f32 {
        if x >= rx0 && x < rx1 && y >= ry0 && y < ry1 { sub_low[((y - ry0) * rw + x - rx0) * 3 + c] } else { rgb[(y * w + x) * 3 + c] }
    };
    let (bw, bh) = (w / 2, h / 2);
    let n = w * h + bw * bh;
    let pitch = 1.0 / h as f32;
    let cap = n * 4;
    let (mut pos, mut rot, mut scl, mut col, mut low) = (Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap));
    for y in 0..h {
        for x in 0..w {
            pos.extend_from_slice(&[(x as f32 + 0.5) * pitch - 0.5 * w as f32 * pitch, 0.5 - (y as f32 + 0.5) * pitch, 0.0, 0.95]);
            rot.extend_from_slice(&[0.0, 0.0, 0.0, 1.0]);
            scl.extend_from_slice(&[0.5 * pitch, 0.5 * pitch, 0.1 * pitch, 0.0]);
            let i = (y * w + x) * 3;
            col.extend_from_slice(&[rgb[i], rgb[i + 1], rgb[i + 2], 1.0]);
            low.extend_from_slice(&[low_at(x, y, 0), low_at(x, y, 1), low_at(x, y, 2), 1.0]);
        }
    }
    let bp = 2.0 * pitch;
    for y in 0..bh {
        for x in 0..bw {
            pos.extend_from_slice(&[(x as f32 + 0.5) * bp - 0.5 * w as f32 * pitch, 0.5 - (y as f32 + 0.5) * bp, -0.02, 1.0]);
            rot.extend_from_slice(&[0.0, 0.0, 0.0, 1.0]);
            scl.extend_from_slice(&[0.8 * bp, 0.8 * bp, 0.1 * bp, 1.0]);
            let i = ((2 * y + 1).min(h - 1) * w + (2 * x + 1).min(w - 1)) * 3;
            col.extend_from_slice(&[rgb[i], rgb[i + 1], rgb[i + 2], 1.0]);
            low.extend_from_slice(&[rgb[i], rgb[i + 1], rgb[i + 2], 1.0]);
        }
    }
    Avatar { n, w, h, rect, pos: gpu.upload_f32(&pos, n, 4), rot: gpu.upload_f32(&rot, n, 4), scl: gpu.upload_f32(&scl, n, 4), col: gpu.upload_f32(&col, n, 4), low: gpu.upload_f32(&low, n, 4) }
}

pub struct Renderer {
    gpu: Arc<Gpu>,
    pub w: u32,
    pub h: u32,
    n: usize,
    grid: (u32, u32),
    rect: [f32; 4],
    guide: std::cell::Cell<(u32, u32)>,
    flow: Buf,
    dcol: Buf,
    cam: wgpu::Buffer,
    ind: Buf,
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    passes: Vec<(wgpu::ComputePipeline, wgpu::BindGroup, u32)>,
    draw: wgpu::RenderPipeline,
    draw_bg: wgpu::BindGroup,
}

fn bind(dev: &wgpu::Device, layout: &wgpu::BindGroupLayout, items: &[(u32, &wgpu::Buffer)]) -> wgpu::BindGroup {
    let entries: Vec<_> = items.iter().map(|(b, buf)| wgpu::BindGroupEntry { binding: *b, resource: buf.as_entire_binding() }).collect();
    dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
}

impl Renderer {
    pub fn new(gpu: Arc<Gpu>, av: &Avatar, w: u32, h: u32) -> Renderer {
        let dev = &gpu.device;
        let n = av.n;
        let cam = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("cam"), size: 128, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let (pa, pb) = (gpu.alloc(n, 4), gpu.alloc(n, 4));
        let (keys, sorted) = (gpu.alloc(n, 1), gpu.alloc(n, 1));
        let (hist, cnt, ind) = (gpu.alloc(65536, 1), gpu.alloc(4, 1), gpu.alloc(4, 1));
        // Motion fields (up to 512x512 guide cells), zero = canonical pose.
        let (flow, dcol, pc) = (gpu.alloc(512 * 512, 4), gpu.alloc(512 * 512, 4), gpu.alloc(n, 4));
        let cmod = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("splat_compute"), source: wgpu::ShaderSource::Wgsl(COMPUTE.into()) });
        let mk = |entry: &str, items: &[(u32, &wgpu::Buffer)], groups: u32| {
            let p = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: None, module: &cmod, entry_point: Some(entry), compilation_options: Default::default(), cache: None });
            let bg = bind(dev, &p.get_bind_group_layout(0), items);
            (p, bg, groups)
        };
        let ng = (n as u32).div_ceil(256);
        let passes = vec![
            mk("clear", &[(7, hist.raw()), (8, cnt.raw())], 256),
            mk("project", &[(0, &cam), (1, av.pos.raw()), (2, av.rot.raw()), (3, av.scl.raw()), (4, pa.raw()), (5, pb.raw()), (6, keys.raw()), (7, hist.raw()), (8, cnt.raw()), (11, flow.raw()), (12, dcol.raw()), (13, pc.raw()), (14, av.col.raw()), (15, av.low.raw())], ng),
            mk("prefix", &[(7, hist.raw()), (10, ind.raw())], 1),
            mk("scatter", &[(6, keys.raw()), (7, hist.raw()), (8, cnt.raw()), (9, sorted.raw())], ng),
        ];
        let dmod = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("splat_draw"), source: wgpu::ShaderSource::Wgsl(DRAW.into()) });
        let fmt = wgpu::TextureFormat::Rgba8Unorm;
        let draw = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gaussians"),
            layout: None,
            vertex: wgpu::VertexState { module: &dmod, entry_point: Some("gaussianVertex"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, ..Default::default() },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &dmod,
                entry_point: Some("gaussianFragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: fmt, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let draw_bg = bind(dev, &draw.get_bind_group_layout(0), &[(0, &cam), (1, pa.raw()), (2, pb.raw()), (3, sorted.raw()), (5, pc.raw())]);
        let tex = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("splat target"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        Renderer { w, h, n, grid: (av.w as u32, av.h as u32), rect: av.rect, guide: std::cell::Cell::new((1, 1)), flow, dcol, cam, ind, tex, view, passes, draw, draw_bg, gpu }
    }

    /// `renderFrame()`: orbit camera at `yaw` radians, distance 2 from the avatar plane.
    /// Four compute dispatches, then ONE indirect instanced draw call.
    pub fn render(&self, yaw: f32) {
        let d = 2.0f32;
        let (s, c) = yaw.sin_cos();
        let mut u = [0f32; 32];
        u[28..32].copy_from_slice(&self.rect);
        u[..16].copy_from_slice(&[c, 0.0, -s, 0.0, 0.0, 1.0, 0.0, 0.0, s, 0.0, c, 0.0, 0.0, 0.0, -d, 1.0]);
        let f = self.h as f32 * d;
        u[16..20].copy_from_slice(&[f, f, self.w as f32, self.h as f32]);
        u[20] = f32::from_bits(self.n as u32);
        u[21] = 0.1;
        u[22] = 10.0;
        let (gw, gh) = self.guide.get();
        for (k, v) in [gw, gh, self.grid.0, self.grid.1].into_iter().enumerate() {
            u[24 + k] = f32::from_bits(v);
        }
        self.gpu.queue.write_buffer(&self.cam, 0, bytemuck::cast_slice(&u));
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        for (p, bg, groups) in &self.passes {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(p);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(*groups, 1, 1);
        }
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &self.view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                ..Default::default()
            });
            rp.set_pipeline(&self.draw);
            rp.set_bind_group(0, &self.draw_bg, &[]);
            rp.draw_indirect(self.ind.raw(), 0); // the single draw call
        }
        self.gpu.queue.submit([enc.finish()]);
    }

    /// Upload the current frame's motion and guide (`[gh*gw*4]` each, see `motion::Tracker`).
    pub fn set_fields(&self, motion: &[f32], guide: &[f32], gw: usize, gh: usize) {
        assert!(gw * gh <= 512 * 512 && motion.len() == gw * gh * 4 && guide.len() == gw * gh * 4);
        self.gpu.write_f32(&self.flow, motion);
        self.gpu.write_f32(&self.dcol, guide);
        self.guide.set((gw as u32, gh as u32));
    }

    /// Static pose: no motion, full detail; the guide is the photo's own low-pass.
    pub fn set_static(&self, photo: &[f32], w: usize, h: usize, gw: usize, gh: usize) {
        let r = self.rect;
        let (x0, y0) = ((r[0] * w as f32).round() as usize, (r[1] * h as f32).round() as usize);
        let (x1, y1) = (((r[2] * w as f32).round() as usize).clamp(x0 + 1, w), ((r[3] * h as f32).round() as usize).clamp(y0 + 1, h));
        let mut sub = Vec::with_capacity((x1 - x0) * (y1 - y0) * 3);
        for y in y0..y1 {
            sub.extend_from_slice(&photo[(y * w + x0) * 3..(y * w + x1) * 3]);
        }
        let low = downsample(&sub, x1 - x0, y1 - y0, gw, gh);
        let guide: Vec<f32> = low.chunks_exact(3).flat_map(|c| [c[0], c[1], c[2], 1.0]).collect();
        let motion: Vec<f32> = (0..gw * gh).flat_map(|_| [0.0, 0.0, 1.0, 0.0]).collect();
        self.set_fields(&motion, &guide, gw, gh);
    }

    /// Visible Gaussian count of the last frame (debug read-back, not part of the render loop).
    pub fn visible(&self) -> u32 {
        self.gpu.read(&self.ind)[1].to_bits()
    }

    /// Export path only: copy the frame to the CPU as RGB8.
    pub fn read_rgb(&self) -> Vec<u8> {
        let bpr = (self.w * 4).div_ceil(256) * 256;
        let buf = self.gpu.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (bpr * self.h) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &self.tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: None } },
            wgpu::Extent3d { width: self.w, height: self.h, depth_or_array_layers: 1 },
        );
        self.gpu.queue.submit([enc.finish()]);
        buf.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
        self.gpu.wait();
        let view = buf.get_mapped_range(..).expect("range");
        let mut out = Vec::with_capacity((self.w * self.h * 3) as usize);
        for y in 0..self.h {
            let row = &view[(y * bpr) as usize..(y * bpr + self.w * 4) as usize];
            for px in row.chunks_exact(4) {
                out.extend_from_slice(&px[..3]);
            }
        }
        out
    }
}
