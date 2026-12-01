//! Minimal WebGPU (wgpu → Metal) compute runtime: buffers, kernel cache, dispatch.

use anyhow::{Context, Result, anyhow};
use eframe::wgpu;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// A GPU buffer seen as a `[rows, cols]` f32 matrix (or raw bytes for packed weights).
#[derive(Clone)]
pub struct Buf {
    inner: Arc<BufInner>,
    pub rows: usize,
    pub cols: usize,
}

struct BufInner {
    b: Option<wgpu::Buffer>,
    pool: Option<Arc<Pool>>,
}

impl Drop for BufInner {
    fn drop(&mut self) {
        if let (Some(b), Some(pool)) = (self.b.take(), self.pool.as_ref()) {
            pool.give(b);
        }
    }
}

impl Buf {
    pub fn raw(&self) -> &wgpu::Buffer {
        self.inner.b.as_ref().unwrap()
    }
    pub fn bytes(&self) -> u64 {
        self.raw().size()
    }
    /// Same storage, different matrix view.
    pub fn view(&self, rows: usize, cols: usize) -> Buf {
        assert!(rows * cols * 4 <= self.bytes() as usize, "view larger than buffer");
        Buf { inner: self.inner.clone(), rows, cols }
    }
}

/// Recycles scratch buffers by size so activations are not re-allocated at every op.
struct Pool {
    free: Mutex<HashMap<u64, Vec<wgpu::Buffer>>>,
    held: AtomicU64,
    limit: u64,
}

impl Pool {
    fn give(&self, b: wgpu::Buffer) {
        let size = b.size();
        if self.held.load(Ordering::Relaxed) + size > self.limit {
            return; // dropped: freed by wgpu
        }
        self.held.fetch_add(size, Ordering::Relaxed);
        self.free.lock().unwrap().entry(size).or_default().push(b);
    }
    fn take(&self, size: u64) -> Option<wgpu::Buffer> {
        let b = self.free.lock().unwrap().get_mut(&size)?.pop()?;
        self.held.fetch_sub(size, Ordering::Relaxed);
        Some(b)
    }
    fn clear(&self) {
        self.free.lock().unwrap().clear();
        self.held.store(0, Ordering::Relaxed);
    }
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    kernels: Mutex<HashMap<String, Arc<wgpu::ComputePipeline>>>,
    pool: Arc<Pool>,
    dummy: Buf,
    pending: Mutex<f64>,
    debt: Mutex<f64>,
    /// Estimated multiply-accumulates submitted to the GPU since start.
    pub macs: AtomicU64,
    /// Target GPU load in percent (duty cycle): 100 = flat out. Leaves headroom for the desktop.
    pub load_target: std::sync::atomic::AtomicU32,
    profile: bool,
    prof: Mutex<HashMap<String, (f64, u64)>>,
}

/// Work (in multiply-accumulates) queued before we wait for the GPU. Keeps every
/// Metal command buffer short, so the UI stays live and the watchdog stays quiet.
pub const SUBMIT_BUDGET: f64 = 6.0e10;

impl Gpu {
    pub fn new() -> Result<Arc<Gpu>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| anyhow!("no WebGPU adapter: {e}"))?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("byegen"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..Default::default()
        }))
        .context("request_device")?;
        device.on_uncaptured_error(Arc::new(|e| {
            eprintln!("[wgpu error] {e}");
        }));
        let pool = Arc::new(Pool { free: Mutex::new(HashMap::new()), held: AtomicU64::new(0), limit: 3 << 30 });
        let dummy_raw = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dummy"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let dummy = Buf { inner: Arc::new(BufInner { b: Some(dummy_raw), pool: None }), rows: 1, cols: 16 };
        Ok(Arc::new(Gpu {
            device,
            queue,
            adapter_name: format!("{} ({:?})", info.name, info.backend),
            kernels: Mutex::new(HashMap::new()),
            pool,
            dummy,
            pending: Mutex::new(0.0),
            debt: Mutex::new(0.0),
            macs: AtomicU64::new(0),
            load_target: std::sync::atomic::AtomicU32::new(75),
            profile: std::env::var("BYEGEN_PROFILE").is_ok(),
            prof: Mutex::new(HashMap::new()),
        }))
    }

    pub fn dummy(&self) -> &Buf {
        &self.dummy
    }

    fn raw_alloc(&self, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        })
    }

    /// Scratch f32 matrix (contents undefined), recycled through the pool when dropped.
    pub fn alloc(&self, rows: usize, cols: usize) -> Buf {
        let size = (((rows * cols * 4).max(16) + 15) & !15) as u64;
        let b = self.pool.take(size).unwrap_or_else(|| self.raw_alloc(size));
        Buf { inner: Arc::new(BufInner { b: Some(b), pool: Some(self.pool.clone()) }), rows, cols }
    }

    pub fn clear_pool(&self) {
        self.pool.clear();
    }

    /// Upload raw bytes (weights straight from the mmap). Not pooled.
    pub fn upload_raw(&self, bytes: &[u8]) -> Buf {
        let size = ((bytes.len().max(16) + 15) & !15) as u64;
        let b = self.raw_alloc(size);
        let whole = bytes.len() & !3;
        // Large uploads go through in slices so the staging memory stays bounded.
        const STEP: usize = 64 << 20;
        let mut off = 0;
        while off < whole {
            let end = (off + STEP).min(whole);
            self.queue.write_buffer(&b, off as u64, &bytes[off..end]);
            off = end;
        }
        if whole < bytes.len() {
            let mut tail = [0u8; 4];
            tail[..bytes.len() - whole].copy_from_slice(&bytes[whole..]);
            self.queue.write_buffer(&b, whole as u64, &tail);
        }
        Buf { inner: Arc::new(BufInner { b: Some(b), pool: None }), rows: 1, cols: bytes.len() / 4 }
    }

    pub fn upload_f32(&self, data: &[f32], rows: usize, cols: usize) -> Buf {
        assert_eq!(data.len(), rows * cols);
        let mut b = self.upload_raw(bytemuck::cast_slice(data));
        b.rows = rows;
        b.cols = cols;
        b
    }

    pub fn write_f32(&self, buf: &Buf, data: &[f32]) {
        self.queue.write_buffer(buf.raw(), 0, bytemuck::cast_slice(data));
    }

    /// Copy `count` rows between matrices that have the same number of columns.
    pub fn copy_rows(&self, src: &Buf, src_row: usize, dst: &Buf, dst_row: usize, count: usize) {
        assert_eq!(src.cols, dst.cols);
        let mut enc = self.device.create_command_encoder(&Default::default());
        let w = (src.cols * 4) as u64;
        enc.copy_buffer_to_buffer(src.raw(), src_row as u64 * w, dst.raw(), dst_row as u64 * w, count as u64 * w);
        self.queue.submit([enc.finish()]);
    }

    pub fn read(&self, buf: &Buf) -> Vec<f32> {
        self.read_rows(buf, 0, buf.rows)
    }

    pub fn read_rows(&self, buf: &Buf, row0: usize, rows: usize) -> Vec<f32> {
        let size = (rows * buf.cols * 4) as u64;
        if size == 0 {
            return vec![];
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf.raw(), (row0 * buf.cols * 4) as u64, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        staging.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
        self.wait();
        let out = {
            let view = staging.get_mapped_range(..).expect("mapped range");
            bytemuck::cast_slice::<u8, f32>(&view).to_vec()
        };
        staging.unmap();
        out
    }

    /// Block until the GPU has finished everything submitted so far.
    pub fn wait(&self) {
        let t0 = Instant::now();
        let _ = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let heavy = std::mem::replace(&mut *self.pending.lock().unwrap(), 0.0) >= SUBMIT_BUDGET * 0.25;
        // Load regulator: idle for a share of the time the GPU was just busy.
        let target = self.load_target.load(Ordering::Relaxed).clamp(10, 100) as f64 / 100.0;
        if heavy && target < 0.995 && !self.profile {
            // Idle time is taken in pauses of ~0.3 s rather than many tiny gaps.
            let mut debt = self.debt.lock().unwrap();
            *debt += t0.elapsed().as_secs_f64() * (1.0 / target - 1.0).min(4.0);
            if *debt >= 0.3 {
                std::thread::sleep(std::time::Duration::from_secs_f64(*debt));
                *debt = 0.0;
            }
        }
    }

    fn kernel(&self, name: &str, src: &str, entry: &str) -> Arc<wgpu::ComputePipeline> {
        if let Some(k) = self.kernels.lock().unwrap().get(name) {
            return k.clone();
        }
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipe = Arc::new(self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        }));
        self.kernels.lock().unwrap().insert(name.to_string(), pipe.clone());
        pipe
    }

    /// Run one compute kernel. Binding 0 is the uniform block built from `params`
    /// (u32 words; floats are passed as bits), bindings 1.. are `bufs` in order.
    /// `macs` is the estimated cost, used to pace submissions.
    pub fn run(&self, name: &str, src: &str, bufs: &[&Buf], params: &[u32], dispatch: [u32; 3], macs: f64) {
        let bindings: Vec<u32> = (1..=bufs.len() as u32).collect();
        self.run_entry(name, src, "main", bufs, &bindings, params, dispatch, macs);
    }

    /// Like [`Gpu::run`] for a named entry point, with explicit binding numbers
    /// (an entry point only binds the buffers it statically uses).
    #[allow(clippy::too_many_arguments)]
    pub fn run_entry(&self, name: &str, src: &str, entry: &str, bufs: &[&Buf], bindings: &[u32], params: &[u32], dispatch: [u32; 3], macs: f64) {
        if dispatch.iter().any(|&d| d == 0) {
            return;
        }
        let t0 = self.profile.then(|| {
            self.wait();
            Instant::now()
        });
        let pipe = self.kernel(name, src, entry);
        let mut p = [0u32; 32];
        p[..params.len()].copy_from_slice(params);
        let ub = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 128,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&ub, 0, bytemuck::cast_slice(&p));
        let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }];
        for (i, b) in bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: bindings[i], resource: b.raw().as_entire_binding() });
        }
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(dispatch[0], dispatch[1], dispatch[2]);
        }
        self.queue.submit([enc.finish()]);
        self.macs.fetch_add(macs as u64, Ordering::Relaxed);
        if let Some(t0) = t0 {
            self.wait();
            let dt = t0.elapsed().as_secs_f64();
            let mut prof = self.prof.lock().unwrap();
            let e = prof.entry(name.to_string()).or_insert((0.0, 0));
            e.0 += dt;
            e.1 += macs as u64;
            return;
        }
        let over = {
            let mut pend = self.pending.lock().unwrap();
            *pend += macs.max(1.0e7);
            *pend >= SUBMIT_BUDGET
        };
        if over {
            self.wait();
        }
    }

    pub fn profile_report(&self) -> String {
        let prof = self.prof.lock().unwrap();
        let mut v: Vec<_> = prof.iter().collect();
        v.sort_by(|a, b| b.1.0.partial_cmp(&a.1.0).unwrap());
        let mut s = String::new();
        for (k, (t, m)) in v {
            s += &format!("  {k:<12} {t:8.2} s  {:8.1} G MAC  {:7.1} G MAC/s\n", *m as f64 / 1e9, *m as f64 / 1e9 / t.max(1e-9));
        }
        s
    }
}

/// Dispatch counts for kernels that index rows as `gid.y + gid.z * 32768`.
pub fn rows_yz(rows: usize, wg_y: usize) -> (u32, u32) {
    let y = rows.min(32768).div_ceil(wg_y) as u32;
    let z = rows.div_ceil(32768) as u32;
    (y, z)
}

/// Real GPU utilization in percent, as reported by the Apple GPU driver (whole device:
/// macOS does not expose a per-core figure).
pub fn device_utilization() -> Option<f32> {
    let out = std::process::Command::new("ioreg").args(["-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"]).output().ok()?;
    let txt = String::from_utf8_lossy(&out.stdout);
    let key = "\"Device Utilization %\"=";
    let i = txt.find(key)? + key.len();
    txt[i..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok()
}
