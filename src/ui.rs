//! BYEGEN 1.0 desktop UI (egui on wgpu/Metal).

use crate::gpu::Gpu;
use crate::i18n::{self, tr, trf};
use crate::pipeline::{self, Event, Job};
use eframe::egui::{self, Color32, RichText, Stroke, Vec2};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const BG: Color32 = Color32::from_rgb(10, 12, 16);
const PANEL: Color32 = Color32::from_rgb(19, 23, 30);
const LINE: Color32 = Color32::from_rgb(42, 50, 64);
const TEXT: Color32 = Color32::from_rgb(214, 220, 230);
const DIM: Color32 = Color32::from_rgb(128, 139, 156);
const BLUE: Color32 = Color32::from_rgb(30, 144, 255);
const BLUE_DIM: Color32 = Color32::from_rgb(18, 70, 130);
/// 12 pastel shades, from the start of a block's work (0 %) to its end (100 %).
const PASTELS: [Color32; 12] = [
    Color32::from_rgb(255, 179, 186), // rose
    Color32::from_rgb(255, 200, 170), // pêche
    Color32::from_rgb(255, 223, 165), // abricot
    Color32::from_rgb(255, 245, 170), // vanille
    Color32::from_rgb(220, 245, 165), // citron vert
    Color32::from_rgb(186, 240, 190), // menthe
    Color32::from_rgb(170, 235, 220), // eau
    Color32::from_rgb(170, 220, 245), // ciel
    Color32::from_rgb(180, 200, 255), // bleuet
    Color32::from_rgb(205, 190, 255), // lavande
    Color32::from_rgb(230, 185, 245), // lilas
    Color32::from_rgb(250, 190, 225), // dragée
];
/// Author links shown on the home screen. Empty = not configured yet (shown, not clickable).
const LINKEDIN_URL: &str = "https://www.linkedin.com/in/metaversegt/";
const PAYPAL_URL: &str = "https://paypal.me/idted";
/// Donation amounts offered on the home screen, in euros (PayPal.Me takes `/<amount>EUR`).
const DONATIONS: [u32; 5] = [5, 10, 20, 50, 100];
const LINKEDIN_BLUE: Color32 = Color32::from_rgb(10, 102, 194);
const PAYPAL_BLUE: Color32 = Color32::from_rgb(0, 112, 186);
/// Champagne gold, reserved for the largest donation.
const CHAMPAGNE: Color32 = Color32::from_rgb(232, 204, 146);
const CHAMPAGNE_INK: Color32 = Color32::from_rgb(52, 38, 10);

/// LinkedIn "in" logo drawn as vector shapes (no image file, crisp at any zoom).
fn linkedin_icon(ui: &mut egui::Ui, size: f32) -> egui::Response {
    let (r, resp) = ui.allocate_exact_size(Vec2::splat(size), egui::Sense::click());
    let p = ui.painter_at(r);
    let k = size / 20.0;
    let at = |x: f32, y: f32| egui::pos2(r.left() + x * k, r.top() + y * k);
    let white = Color32::WHITE;
    p.rect_filled(r, 3.0 * k, LINKEDIN_BLUE);
    p.circle_filled(at(5.2, 5.1), 1.7 * k, white); // dot of the i
    p.rect_filled(egui::Rect::from_min_max(at(3.7, 7.6), at(6.7, 16.2)), 0.0, white);
    p.rect_filled(egui::Rect::from_min_max(at(8.4, 7.6), at(11.3, 16.2)), 0.0, white);
    p.rect_filled(egui::Rect::from_min_max(at(14.3, 11.2), at(17.2, 16.2)), 0.0, white);
    let pts: Vec<egui::Pos2> = (0..=16)
        .map(|i| {
            let t = std::f32::consts::PI * (1.0 + i as f32 / 16.0);
            at(12.8 + 3.0 * t.cos(), 11.2 + 3.0 * t.sin())
        })
        .collect();
    p.add(egui::Shape::line(pts, Stroke::new(2.9 * k, white)));
    resp
}

/// Open a web page in the default browser.
fn open_in_browser(url: &str) {
    if let Err(e) = std::process::Command::new("open").arg(url).spawn() {
        eprintln!("ouverture de {url} impossible : {e}");
    }
}

fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let l = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgb(l(a.r(), b.r()), l(a.g(), b.g()), l(a.b(), b.b()))
}

/// Soft glow around a rounded rectangle: stacked strokes fading outwards.
fn bloom(p: &egui::Painter, r: egui::Rect, radius: f32, color: Color32, strength: f32) {
    if strength <= 0.01 {
        return;
    }
    for k in 1..=7 {
        let f = 1.0 - k as f32 / 8.0;
        let a = (strength * 90.0 * f * f) as u8;
        let c = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), a);
        p.rect_stroke(r.expand(k as f32 * 1.4), radius + k as f32 * 1.4, Stroke::new(1.8, c), egui::StrokeKind::Outside);
    }
}

/// Same easing as the selector, for elements drawn outside its scope.
fn gold_for_note(donation: usize, from: f32, t0: Instant) -> f32 {
    let u = (t0.elapsed().as_secs_f32() / 0.38).min(1.0);
    let e = if u < 0.5 { 4.0 * u * u * u } else { 1.0 - (-2.0 * u + 2.0).powi(3) / 2.0 };
    let pos = from + (donation as f32 - from) * e;
    (pos - (DONATIONS.len() as f32 - 2.0)).clamp(0.0, 1.0)
}

/// Load colour shared by the CPU bars and the GPU curve: blue up to 50 %, orange from
/// about 60 %, red as the load nears saturation. `u` is in [0, 1]. The blue-to-orange
/// blend is kept short because mid-way it would look grey.
fn load_color(u: f32) -> Color32 {
    const ORANGE: Color32 = Color32::from_rgb(255, 150, 50);
    const RED: Color32 = Color32::from_rgb(240, 70, 70);
    if u < 0.75 { mix(BLUE, ORANGE, (u - 0.5) / 0.1) } else { mix(ORANGE, RED, (u - 0.75) / 0.2) }
}

/// One step of a lightly damped spring (eased motion with a slight bounce, ζ ≈ 0.48).
fn spring(state: &mut (f32, f32), target: f32, dt: f32) -> bool {
    let steps = (dt / 0.004).ceil().max(1.0) as usize;
    let h = dt / steps as f32;
    for _ in 0..steps {
        state.1 += (130.0 * (target - state.0) - 11.0 * state.1) * h;
        state.0 += state.1 * h;
    }
    (target - state.0).abs() > 0.002 || state.1.abs() > 0.01
}

fn open_link(ui: &egui::Ui, resp: egui::Response, url: &str, what: &str) {
    if url.is_empty() {
        resp.on_hover_text(trf("link.todo", &[what.to_string()]));
    } else {
        let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(url);
        if resp.clicked() {
            open_in_browser(url);
        }
        let _ = ui;
    }
}

const OK: Color32 = Color32::from_rgb(70, 190, 130);
const ERR: Color32 = Color32::from_rgb(235, 90, 90);

#[derive(Clone, Copy, PartialEq)]
enum SegState {
    Waiting,
    Diffusing,
    Decoding,
    Done,
}

struct Run {
    rx: Receiver<Event>,
    cancel: Arc<AtomicBool>,
    started: Instant,
}

pub struct App {
    logo: Option<egui::TextureHandle>,
    photo: Option<PathBuf>,
    photo_tex: Option<egui::TextureHandle>,
    photo_dims: (u32, u32),
    audio: Option<PathBuf>,
    audio_secs: Option<f32>,
    prompt: String,
    quality: usize,
    seg_choice: usize,
    max_seconds: f32,
    budget_gb: f32,
    gpu_load: u32,
    gaussian: bool,
    donation: usize,
    /// Sliding selector animation: position it left from, and when.
    don_from: f32,
    don_t0: Instant,
    focus: bool,
    guide: usize,
    gpu_util: Arc<Mutex<f32>>,
    util_hist: Vec<f32>,
    gpu: Arc<Mutex<Option<Arc<Gpu>>>>,
    run: Option<Run>,
    stage: String,
    /// When set, the stage line is this translation key (follows the language live).
    stage_key: Option<&'static str>,
    /// Language selector animation.
    lang_from: f32,
    lang_t0: Instant,
    progress: f32,
    logs: Vec<String>,
    plan: Option<(usize, usize, usize, usize, usize)>,
    segs: Vec<SegState>,
    cur_seg: usize,
    cur_step: usize,
    cur_block: usize,
    streamed: [bool; crate::dit::DEPTH],
    /// Denoising passes done by each DiT block in this run.
    passes: [u32; crate::dit::DEPTH],
    streamed_bytes: u64,
    last_stream: Option<(usize, Instant)>,
    frames: Vec<Arc<Vec<u8>>>,
    frame_index: Vec<(usize, usize)>,
    frame_dims: (usize, usize),
    preview: Option<egui::TextureHandle>,
    preview_shown: usize,
    play_t0: Instant,
    result: Option<(PathBuf, f32, usize)>,
    error: Option<String>,
    elapsed: f32,
    sys: sysinfo::System,
    cpu: Vec<f32>,
    /// Displayed bar heights: (position, velocity) of a lightly damped spring per core.
    cpu_anim: Vec<(f32, f32)>,
    /// Displayed GPU load (0-1), same spring.
    gpu_anim: (f32, f32),
    frame_dt: f32,
    last_frame: Instant,
    perf_cores: usize,
    last_cpu: Instant,
    last_macs: (u64, Instant),
    gpu_rate: f32,
    gpu_name: String,
}

// Labels are translation keys (see lang/*.json).
const QUALITIES: [(&str, usize); 3] = [("quality.fast", 432 * 256), ("quality.420", 736 * 416), ("quality.480", 832 * 480)];
const GUIDES: [(&str, usize); 3] = [("guide.160", 160 * 96), ("guide.128", 128 * 96), ("guide.208", 208 * 128)];
const SEG_FRAMES: [(usize, &str); 3] = [(29, "seg.29"), (49, "seg.49"), (93, "seg.93")];

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let ctx = &cc.egui_ctx;
        let mut v = egui::Visuals::dark();
        v.panel_fill = BG;
        v.window_fill = PANEL;
        v.extreme_bg_color = Color32::from_rgb(6, 8, 11);
        v.override_text_color = Some(TEXT);
        v.selection.bg_fill = BLUE_DIM;
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, LINE);
        v.widgets.inactive.bg_fill = Color32::from_rgb(30, 36, 46);
        v.widgets.inactive.weak_bg_fill = Color32::from_rgb(30, 36, 46);
        v.widgets.hovered.bg_fill = Color32::from_rgb(40, 50, 66);
        v.widgets.hovered.weak_bg_fill = Color32::from_rgb(40, 50, 66);
        v.widgets.active.bg_fill = BLUE_DIM;
        v.widgets.active.weak_bg_fill = BLUE_DIM;
        ctx.set_visuals(v);
        ctx.set_zoom_factor(1.25);
        ctx.all_styles_mut(|s| {
            s.spacing.item_spacing = Vec2::new(8.0, 8.0);
            s.spacing.button_padding = Vec2::new(12.0, 7.0);
        });
        let logo = image::load_from_memory(include_bytes!("../images/logo-byegen-10.png")).ok().map(|img| {
            let img = img.resize(660, 220, image::imageops::FilterType::Lanczos3).to_rgba8();
            let ci = egui::ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw());
            ctx.load_texture("logo", ci, egui::TextureOptions::LINEAR)
        });
        let perf_cores = std::process::Command::new("sysctl").args(["-n", "hw.perflevel0.physicalcpu"]).output().ok().and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok()).unwrap_or(0);
        let mut sys = sysinfo::System::new().expect("sysinfo");
        sys.refresh_cpu_usage();
        App {
            logo,
            photo: None,
            photo_tex: None,
            photo_dims: (0, 0),
            audio: None,
            audio_secs: None,
            prompt: pipeline::DEFAULT_PROMPT.to_string(),
            quality: 1,
            seg_choice: 0,
            max_seconds: 5.0,
            budget_gb: 11.0,
            gpu_load: 75,
            gaussian: true,
            donation: 1,
            don_from: 1.0,
            don_t0: Instant::now() - Duration::from_secs(2),
            focus: true,
            guide: 0,
            gpu_util: {
                let u = Arc::new(Mutex::new(0f32));
                let u2 = u.clone();
                std::thread::spawn(move || loop {
                    if let Some(v) = crate::gpu::device_utilization() {
                        *u2.lock().unwrap() = v;
                    }
                    std::thread::sleep(Duration::from_millis(1000));
                });
                u
            },
            util_hist: Vec::new(),
            gpu: Arc::new(Mutex::new(None)),
            run: None,
            stage: String::new(),
            stage_key: Some("stage.ready"),
            lang_from: 0.0,
            lang_t0: Instant::now() - Duration::from_secs(2),
            progress: 0.0,
            logs: Vec::new(),
            plan: None,
            segs: Vec::new(),
            cur_seg: 0,
            cur_step: 0,
            cur_block: 0,
            streamed: [false; crate::dit::DEPTH],
            passes: [0; crate::dit::DEPTH],
            streamed_bytes: 0,
            last_stream: None,
            frames: Vec::new(),
            frame_index: Vec::new(),
            frame_dims: (0, 0),
            preview: None,
            preview_shown: usize::MAX,
            play_t0: Instant::now(),
            result: None,
            error: None,
            elapsed: 0.0,
            sys,
            cpu: Vec::new(),
            cpu_anim: Vec::new(),
            gpu_anim: (0.0, 0.0),
            frame_dt: 0.0,
            last_frame: Instant::now(),
            perf_cores,
            last_cpu: Instant::now(),
            last_macs: (0, Instant::now()),
            gpu_rate: 0.0,
            gpu_name: String::new(),
        }
    }

    fn pick_photo(&mut self, ctx: &egui::Context) {
        let Some(p) = rfd::FileDialog::new().set_title(tr("dialog.photo")).add_filter(tr("dialog.images"), &["png", "jpg", "jpeg", "webp"]).pick_file() else { return };
        match image::open(&p) {
            Ok(img) => {
                self.photo_dims = (img.width(), img.height());
                let t = img.thumbnail(640, 640).to_rgba8();
                let ci = egui::ColorImage::from_rgba_unmultiplied([t.width() as usize, t.height() as usize], t.as_raw());
                self.photo_tex = Some(ctx.load_texture("photo", ci, egui::TextureOptions::LINEAR));
                self.photo = Some(p);
                self.error = None;
            }
            Err(e) => self.error = Some(trf("error.photo", &[e.to_string()])),
        }
    }

    fn pick_audio(&mut self) {
        let Some(p) = rfd::FileDialog::new().set_title(tr("dialog.audio")).add_filter(tr("dialog.audio_filter"), &["wav", "mp3", "m4a", "aac", "flac", "ogg"]).pick_file() else { return };
        match crate::audio::decode(&p) {
            Ok(pcm) => {
                self.audio_secs = Some(pcm.samples.len() as f32 / pcm.channels.max(1) as f32 / pcm.rate as f32);
                self.audio = Some(p);
                self.error = None;
            }
            Err(e) => self.error = Some(trf("error.audio", &[e.to_string()])),
        }
    }

    fn start(&mut self) {
        let (Some(image), Some(audio)) = (self.photo.clone(), self.audio.clone()) else { return };
        let dir = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default().join("Movies/ByeGen");
        let _ = std::fs::create_dir_all(&dir);
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let job = Job {
            weights: crate::default_weights(),
            image,
            audio,
            out: dir.join(format!("byegen-{stamp}.mov")),
            prompt: self.prompt.clone(),
            area: QUALITIES[self.quality].1,
            seg_frames: SEG_FRAMES[self.seg_choice].0,
            max_seconds: self.max_seconds,
            seed: 42,
            budget_gb: self.budget_gb,
            gpu_load: self.gpu_load,
            guide_area: GUIDES[self.guide].1,
            focus: self.focus,
        };
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let (c2, gpu_slot) = (cancel.clone(), self.gpu.clone());
        let gaussian = self.gaussian;
        std::thread::spawn(move || {
            let res = (|| -> anyhow::Result<()> {
                let existing = gpu_slot.lock().unwrap().clone();
                let gpu = match existing {
                    Some(g) => g,
                    None => {
                        let g = Gpu::new()?;
                        *gpu_slot.lock().unwrap() = Some(g.clone());
                        g
                    }
                };
                if gaussian { pipeline::run_gaussian(gpu, &job, &tx, &c2) } else { pipeline::run(gpu, &job, &tx, &c2) }
            })();
            if let Err(e) = res {
                let _ = tx.send(Event::Error(format!("{e:#}")));
            }
        });
        self.run = Some(Run { rx, cancel, started: Instant::now() });
        self.stage_key = Some("stage.gpu_init");
        self.progress = 0.0;
        self.logs.clear();
        self.plan = None;
        self.segs.clear();
        self.frames.clear();
        self.frame_index.clear();
        self.preview_shown = usize::MAX;
        self.result = None;
        self.error = None;
        self.streamed = [false; crate::dit::DEPTH];
        self.passes = [0; crate::dit::DEPTH];
        self.streamed_bytes = 0;
        self.cur_block = 0;
        self.cur_step = 0;
    }

    fn pump(&mut self) {
        let Some(run) = &self.run else { return };
        self.elapsed = run.started.elapsed().as_secs_f32();
        let mut finished = false;
        while let Ok(e) = run.rx.try_recv() {
            match e {
                Event::Decoding { segment } => {
                    if let Some(st) = self.segs.get_mut(segment) {
                        *st = SegState::Decoding;
                    }
                }
                Event::Stage(s) => {
                    self.logs.push(format!("> {s}"));
                    self.stage_key = None;
                    self.stage = s;
                }
                Event::Log(s) => self.logs.push(s),
                Event::Plan { width, height, segments, total_frames, tokens } => {
                    self.plan = Some((width, height, segments, total_frames, tokens));
                    self.segs = vec![SegState::Waiting; segments];
                }
                Event::Stream { block, bytes, .. } => {
                    self.streamed[block] = true;
                    self.streamed_bytes += bytes;
                    self.last_stream = Some((block, Instant::now()));
                }
                Event::Step { segment, step, block, .. } => {
                    if block >= 1 && block <= crate::dit::DEPTH && (segment, step, block) != (self.cur_seg, self.cur_step, self.cur_block) {
                        self.passes[block - 1] += 1;
                    }
                    self.cur_seg = segment;
                    self.cur_step = step;
                    self.cur_block = block;
                    if let Some(st) = self.segs.get_mut(segment) {
                        *st = SegState::Diffusing;
                    }
                }
                Event::Frames { first, count, width, height, rgb, .. } => {
                    self.frame_dims = (width, height);
                    for i in 0..count {
                        self.frame_index.push((self.frames.len(), i));
                    }
                    let _ = first;
                    self.frames.push(rgb);
                }
                Event::SegmentDone { segment, secs } => {
                    if let Some(st) = self.segs.get_mut(segment) {
                        *st = SegState::Done;
                    }
                    self.logs.push(trf("log.segment_done", &[(segment + 1).to_string(), format!("{secs:.0}")]));
                }
                Event::Progress(p) => self.progress = self.progress.max(p),
                Event::Done { path, secs, frames } => {
                    self.stage_key = Some("stage.done");
                    self.result = Some((path, secs, frames));
                    finished = true;
                }
                Event::Error(e) => {
                    self.stage_key = Some("stage.stopped");
                    self.error = Some(e);
                    finished = true;
                }
            }
        }
        if finished {
            self.run = None;
        }
    }

    fn monitor(&mut self) {
        if self.last_cpu.elapsed() >= Duration::from_millis(500) {
            self.sys.refresh_cpu_usage();
            self.cpu = self.sys.cpus().iter().map(|c| c.usage() / 100.0).collect();
            self.last_cpu = Instant::now();
            self.util_hist.push(*self.gpu_util.lock().unwrap());
            if self.util_hist.len() > 120 {
                self.util_hist.remove(0);
            }
            if let Some(g) = self.gpu.lock().unwrap().as_ref() {
                g.load_target.store(self.gpu_load, Ordering::Relaxed);
            }
            if let Some(g) = self.gpu.lock().unwrap().as_ref() {
                let m = g.macs.load(Ordering::Relaxed);
                let dt = self.last_macs.1.elapsed().as_secs_f32().max(1e-3);
                self.gpu_rate = (m - self.last_macs.0) as f32 / dt / 1e9;
                self.last_macs = (m, Instant::now());
                if self.gpu_name.is_empty() {
                    self.gpu_name = g.adapter_name.clone();
                }
            }
        }
    }

    fn update_preview(&mut self, ctx: &egui::Context) {
        let n = self.frame_index.len();
        if n == 0 {
            return;
        }
        let idx = ((self.play_t0.elapsed().as_secs_f64() * pipeline::FPS as f64) as usize) % n;
        if idx == self.preview_shown {
            return;
        }
        let (chunk, i) = self.frame_index[idx];
        let (w, h) = self.frame_dims;
        let fsz = w * h * 3;
        let ci = egui::ColorImage::from_rgb([w, h], &self.frames[chunk][i * fsz..(i + 1) * fsz]);
        match &mut self.preview {
            Some(t) => t.set(ci, egui::TextureOptions::LINEAR),
            None => self.preview = Some(ctx.load_texture("preview", ci, egui::TextureOptions::LINEAR)),
        }
        self.preview_shown = idx;
    }
}

/// Union Jack, drawn as vector shapes.
fn flag_uk(p: &egui::Painter, r: egui::Rect) {
    let p = p.with_clip_rect(r);
    let (white, red) = (Color32::WHITE, Color32::from_rgb(200, 16, 46));
    p.rect_filled(r, 0.0, Color32::from_rgb(1, 33, 105));
    let k = r.height() / 16.0;
    for (a, b) in [(r.left_top(), r.right_bottom()), (r.left_bottom(), r.right_top())] {
        p.line_segment([a, b], Stroke::new(3.4 * k, white));
        p.line_segment([a, b], Stroke::new(1.2 * k, red));
    }
    let c = r.center();
    for (w, col) in [(5.4 * k, white), (3.2 * k, red)] {
        p.line_segment([egui::pos2(r.left(), c.y), egui::pos2(r.right(), c.y)], Stroke::new(w, col));
        p.line_segment([egui::pos2(c.x, r.top()), egui::pos2(c.x, r.bottom())], Stroke::new(w, col));
    }
}

/// French tricolour.
fn flag_fr(p: &egui::Painter, r: egui::Rect) {
    let w = r.width() / 3.0;
    for (i, col) in [Color32::from_rgb(0, 38, 153), Color32::WHITE, Color32::from_rgb(225, 0, 15)].into_iter().enumerate() {
        p.rect_filled(egui::Rect::from_min_size(egui::pos2(r.left() + i as f32 * w, r.top()), Vec2::new(w + 0.5, r.height())), 0.0, col);
    }
}

impl App {
    /// Language selector: two flags on a track, with a highlight that slides (ease-in-out).
    fn lang_selector(&mut self, ui: &mut egui::Ui) {
        let (cell_w, pad, hgt) = (58.0f32, 3.0f32, 26.0f32);
        let (track, resp) = ui.allocate_exact_size(Vec2::new(2.0 * cell_w + 2.0 * pad, hgt), egui::Sense::click());
        let ease = |from: f32, to: f32, t0: Instant| -> (f32, bool) {
            let u = (t0.elapsed().as_secs_f32() / 0.34).min(1.0);
            let e = if u < 0.5 { 4.0 * u * u * u } else { 1.0 - (-2.0 * u + 2.0).powi(3) / 2.0 };
            (from + (to - from) * e, u < 1.0)
        };
        let cur = i18n::get();
        if resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let idx = if pos.x < track.center().x { i18n::UK } else { i18n::FR };
                if idx != cur {
                    self.lang_from = ease(self.lang_from, cur as f32, self.lang_t0).0;
                    self.lang_t0 = Instant::now();
                    i18n::set(idx);
                }
            }
        }
        let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
        let (pos, moving) = ease(self.lang_from, i18n::get() as f32, self.lang_t0);
        if moving {
            ui.ctx().request_repaint();
        }
        let p = ui.painter().clone();
        p.rect_filled(track, 13.0, Color32::from_rgb(20, 25, 33));
        p.rect_stroke(track, 13.0, Stroke::new(1.0, LINE), egui::StrokeKind::Inside);
        let knob = egui::Rect::from_min_size(egui::pos2(track.left() + pad + pos * cell_w, track.top() + pad), Vec2::new(cell_w, hgt - 2.0 * pad));
        p.rect_filled(knob, 10.0, Color32::from_rgb(34, 48, 70));
        p.rect_stroke(knob, 10.0, Stroke::new(1.2, BLUE), egui::StrokeKind::Inside);
        let hover = resp.hover_pos().map(|h| if h.x < track.center().x { 0 } else { 1 });
        for (i, code) in ["UK", "FR"].into_iter().enumerate() {
            let sel = (1.0 - (pos - i as f32).abs()).clamp(0.0, 1.0);
            let cell = egui::Rect::from_min_size(egui::pos2(track.left() + pad + i as f32 * cell_w, track.top()), Vec2::new(cell_w, hgt));
            let flag = egui::Rect::from_center_size(egui::pos2(cell.left() + 19.0, cell.center().y), Vec2::new(21.0, 14.0));
            if i == 0 { flag_uk(&p, flag) } else { flag_fr(&p, flag) }
            // The unselected flag is dimmed.
            let dim = if hover == Some(i) { 0.35 } else { 0.6 } * (1.0 - sel);
            p.rect_filled(flag, 0.0, Color32::from_rgba_unmultiplied(12, 15, 20, (dim * 255.0) as u8));
            p.rect_stroke(flag, 1.0, Stroke::new(0.8, Color32::from_rgba_unmultiplied(255, 255, 255, 40)), egui::StrokeKind::Inside);
            p.text(egui::pos2(cell.left() + 43.0, cell.center().y), egui::Align2::CENTER_CENTER, code, egui::FontId::proportional(11.5), mix(DIM, Color32::WHITE, sel));
        }
    }
}

fn card<R>(ui: &mut egui::Ui, title: &str, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Frame::new().fill(PANEL).stroke(Stroke::new(1.0, LINE)).corner_radius(8).inner_margin(12).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(RichText::new(title).color(DIM).size(12.0));
        add(ui)
    })
    .inner
}

fn fmt_time(s: f32) -> String {
    let s = s.max(0.0) as u32;
    if s >= 3600 {
        trf("time.hm", &[(s / 3600).to_string(), format!("{:02}", s % 3600 / 60)])
    } else if s >= 60 {
        trf("time.ms", &[(s / 60).to_string(), format!("{:02}", s % 60)])
    } else {
        trf("time.s", &[s.to_string()])
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.pump();
        self.monitor();
        self.update_preview(&ctx);
        let running = self.run.is_some();
        ctx.request_repaint_after(Duration::from_millis(if running || !self.frame_index.is_empty() { 40 } else { 400 }));

        egui::Panel::top("head").exact_size(128.0).show(ui, |ui| {
            ui.horizontal_centered(|ui| {
                // Logo, with the language selector just below it.
                ui.vertical(|ui| {
                    ui.add_space(6.0);
                    if let Some(l) = &self.logo {
                        ui.add(egui::Image::from_texture(l).max_height(76.0));
                    } else {
                        ui.heading("BYEGEN 1.0");
                    }
                    ui.add_space(-4.0);
                    ui.horizontal(|ui| {
                        ui.add_space(52.0);
                        self.lang_selector(ui);
                    });
                });
                // ---- identity: who makes BYEGEN --------------------------------------
                ui.add_space(14.0);
                let (bar, _) = ui.allocate_exact_size(Vec2::new(1.0, 58.0), egui::Sense::hover());
                ui.painter().rect_filled(bar, 0.0, LINE);
                ui.add_space(14.0);
                ui.vertical(|ui| {
                    ui.add_space(22.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 9.0;
                        let icon = linkedin_icon(ui, 26.0);
                        open_link(ui, icon, LINKEDIN_URL, "LinkedIn");
                        let name = ui.add(egui::Label::new(RichText::new("Antoine MALLET").size(19.0).strong().color(Color32::WHITE)).sense(egui::Sense::click()));
                        if name.hovered() {
                            let r = name.rect;
                            ui.painter().line_segment([egui::pos2(r.left(), r.bottom() + 1.0), egui::pos2(r.right(), r.bottom() + 1.0)], Stroke::new(1.5, BLUE));
                        }
                        open_link(ui, name, LINKEDIN_URL, "LinkedIn");
                        egui::Frame::new().fill(Color32::from_rgb(16, 44, 76)).stroke(Stroke::new(1.0, Color32::from_rgb(30, 84, 140))).corner_radius(9).inner_margin(egui::Margin::symmetric(8, 2)).show(ui, |ui| {
                            ui.label(RichText::new(tr("author.role")).size(10.5).color(Color32::from_rgb(150, 200, 255)));
                        });
                    });
                    ui.add_space(1.0);
                    ui.label(RichText::new(tr("author.legal")).color(DIM).size(11.0));
                });

                // ---- support: donation selector, right-aligned ---------------------------
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add_space(10.0);
                    ui.allocate_ui_with_layout(Vec2::new(372.0, ui.available_height()), egui::Layout::top_down(egui::Align::Min), |ui| {
                        ui.add_space(14.0);
                        ui.label(RichText::new(tr("donate.title")).color(DIM).size(10.5));
                        ui.add_space(-2.0);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            // Segmented control with a sliding highlight (ease-in-out), which turns
                            // champagne gold with a glowing border on the largest amount.
                            let (chip_w, pad, hgt) = (50.0f32, 3.0f32, 32.0f32);
                            let (track, resp) = ui.allocate_exact_size(Vec2::new(DONATIONS.len() as f32 * chip_w + 2.0 * pad, hgt), egui::Sense::click());
                            let anim = |from: f32, to: f32, t0: Instant| -> (f32, bool) {
                                let u = (t0.elapsed().as_secs_f32() / 0.38).min(1.0);
                                let e = if u < 0.5 { 4.0 * u * u * u } else { 1.0 - (-2.0 * u + 2.0).powi(3) / 2.0 };
                                (from + (to - from) * e, u < 1.0)
                            };
                            if resp.clicked() {
                                if let Some(pos) = resp.interact_pointer_pos() {
                                    let idx = (((pos.x - track.left() - pad) / chip_w).floor().max(0.0) as usize).min(DONATIONS.len() - 1);
                                    if idx != self.donation {
                                        self.don_from = anim(self.don_from, self.donation as f32, self.don_t0).0;
                                        self.don_t0 = Instant::now();
                                        self.donation = idx;
                                    }
                                }
                            }
                            let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                            let (pos, moving) = anim(self.don_from, self.donation as f32, self.don_t0);
                            if moving {
                                ui.ctx().request_repaint();
                            }
                            let last = (DONATIONS.len() - 1) as f32;
                            let gold = (pos - (last - 1.0)).clamp(0.0, 1.0);
                            let p = ui.painter().clone();
                            bloom(&p, track, 14.0, CHAMPAGNE, gold);
                            p.rect_filled(track, 14.0, Color32::from_rgb(20, 25, 33));
                            p.rect_stroke(track, 14.0, Stroke::new(1.0 + gold * 0.6, mix(LINE, CHAMPAGNE, gold)), egui::StrokeKind::Inside);
                            let knob = egui::Rect::from_min_size(egui::pos2(track.left() + pad + pos * chip_w, track.top() + pad), Vec2::new(chip_w, hgt - 2.0 * pad));
                            bloom(&p, knob, 11.0, CHAMPAGNE, gold * 0.6);
                            p.rect_filled(knob, 11.0, mix(BLUE, CHAMPAGNE, gold));
                            let hover_idx = resp.hover_pos().map(|h| ((h.x - track.left() - pad) / chip_w).floor() as i32);
                            for (i, amount) in DONATIONS.iter().enumerate() {
                                let sel = (1.0 - (pos - i as f32).abs()).clamp(0.0, 1.0);
                                let idle = if hover_idx == Some(i as i32) { TEXT } else { DIM };
                                let col = mix(idle, mix(Color32::WHITE, CHAMPAGNE_INK, gold), sel);
                                let c = egui::pos2(track.left() + pad + (i as f32 + 0.5) * chip_w, track.center().y);
                                p.text(c, egui::Align2::CENTER_CENTER, format!("{amount} €"), egui::FontId::proportional(12.5), col);
                            }
                            let don = ui.add(egui::Button::new(RichText::new(tr("donate.button")).strong().size(12.0).color(mix(Color32::WHITE, CHAMPAGNE_INK, gold))).fill(mix(PAYPAL_BLUE, CHAMPAGNE, gold)).corner_radius(14).min_size(Vec2::new(86.0, hgt)));
                            bloom(&p, don.rect, 14.0, CHAMPAGNE, gold);
                            // PayPal.Me opens with the chosen amount pre-filled.
                            open_link(ui, don, &format!("{PAYPAL_URL}/{}EUR", DONATIONS[self.donation]), "PayPal");
                        });
                        let note = if self.donation == DONATIONS.len() - 1 { trf("donate.thanks", &[DONATIONS[self.donation].to_string()]) } else { trf("donate.note", &[DONATIONS[self.donation].to_string()]) };
                        ui.label(RichText::new(note).color(mix(DIM, CHAMPAGNE, gold_for_note(self.donation, self.don_from, self.don_t0))).size(10.5));
                    });
                });
            });
        });

        egui::Panel::left("controls").exact_size(310.0).resizable(false).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.add_space(6.0);
                card(ui, &tr("card.photo"), |ui| {
                    if ui.add_enabled(!running, egui::Button::new(tr("btn.photo")).min_size(Vec2::new(ui.available_width(), 34.0))).clicked() {
                        self.pick_photo(&ctx);
                    }
                    if let (Some(t), Some(p)) = (&self.photo_tex, &self.photo) {
                        ui.add(egui::Image::from_texture(t).max_width(ui.available_width()).max_height(150.0).corner_radius(6));
                        ui.label(RichText::new(format!("{} — {} × {}", p.file_name().unwrap_or_default().to_string_lossy(), self.photo_dims.0, self.photo_dims.1)).color(DIM).size(11.0));
                    }
                });
                card(ui, &tr("card.voice"), |ui| {
                    if ui.add_enabled(!running, egui::Button::new(tr("btn.audio")).min_size(Vec2::new(ui.available_width(), 34.0))).clicked() {
                        self.pick_audio();
                    }
                    if let (Some(p), Some(s)) = (&self.audio, self.audio_secs) {
                        ui.label(RichText::new(format!("{} — {:.1} s", p.file_name().unwrap_or_default().to_string_lossy(), s)).color(DIM).size(11.0));
                    }
                });
                card(ui, &tr("card.generation"), |ui| {
                    ui.add_enabled_ui(!running, |ui| {
                        ui.radio_value(&mut self.gaussian, true, tr("engine.gauss"));
                        ui.radio_value(&mut self.gaussian, false, tr("engine.full"));
                        if self.gaussian {
                            ui.checkbox(&mut self.focus, tr("opt.focus"));
                            egui::ComboBox::from_id_salt("g").width(ui.available_width()).selected_text(trf("opt.guide", &[tr(GUIDES[self.guide].0)])).show_ui(ui, |ui| {
                                for (i, g) in GUIDES.iter().enumerate() {
                                    ui.selectable_value(&mut self.guide, i, tr(g.0));
                                }
                            });
                        }
                        egui::ComboBox::from_id_salt("q").width(ui.available_width()).selected_text(tr(QUALITIES[self.quality].0)).show_ui(ui, |ui| {
                            for (i, q) in QUALITIES.iter().enumerate() {
                                ui.selectable_value(&mut self.quality, i, tr(q.0));
                            }
                        });
                        egui::ComboBox::from_id_salt("s").width(ui.available_width()).selected_text(trf("opt.segment", &[tr(SEG_FRAMES[self.seg_choice].1)])).show_ui(ui, |ui| {
                            for (i, s) in SEG_FRAMES.iter().enumerate() {
                                ui.selectable_value(&mut self.seg_choice, i, tr(s.1));
                            }
                        });
                        ui.add(egui::Slider::new(&mut self.max_seconds, 1.0..=60.0).text(tr("opt.max_seconds")));
                        ui.add(egui::Slider::new(&mut self.budget_gb, 0.5..=13.0).text(tr("opt.budget")));
                    });
                    ui.add(egui::Slider::new(&mut self.gpu_load, 50..=100).text(tr("opt.gpu_load")));
                    ui.add_enabled_ui(!running, |ui| {
                        ui.collapsing(tr("opt.prompt"), |ui| {
                            ui.add(egui::TextEdit::multiline(&mut self.prompt).desired_rows(4).desired_width(f32::INFINITY));
                        });
                    });
                    let ready = self.photo.is_some() && self.audio.is_some();
                    if running {
                        if ui.add(egui::Button::new(RichText::new(tr("btn.stop")).strong()).min_size(Vec2::new(ui.available_width(), 40.0))).clicked() {
                            if let Some(r) = &self.run {
                                r.cancel.store(true, Ordering::Relaxed);
                            }
                            self.stage_key = Some("stage.stopping");
                        }
                    } else {
                        let b = egui::Button::new(RichText::new(tr("btn.run")).strong().color(Color32::WHITE)).fill(if ready { BLUE } else { BLUE_DIM }).min_size(Vec2::new(ui.available_width(), 40.0));
                        if ui.add_enabled(ready, b).clicked() {
                            self.start();
                        }
                        if !ready {
                            ui.label(RichText::new(tr("hint.ready")).color(DIM).size(11.0));
                        }
                    }
                });
            });
        });

        egui::Panel::right("monitor").exact_size(290.0).resizable(false).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.add_space(6.0);
                card(ui, &trf("card.cpu", &[self.cpu.len().to_string()]), |ui| {
                    let n = self.cpu.len().max(1);
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 74.0), egui::Sense::hover());
                    let p = ui.painter_at(rect);
                    let bw = rect.width() / n as f32;
                    let active = self.cpu.iter().filter(|&&u| u > 0.10).count();
                    // Each bar follows its core with a spring: eased motion and a slight bounce.
                    self.cpu_anim.resize(self.cpu.len(), (0.0, 0.0));
                    let dt = self.last_frame.elapsed().as_secs_f32().min(0.1);
                    self.last_frame = Instant::now();
                    self.frame_dt = dt;
                    let mut moving = false;
                    for (a, target) in self.cpu_anim.iter_mut().zip(&self.cpu) {
                        moving |= spring(a, *target, dt);
                    }
                    if moving {
                        ui.ctx().request_repaint();
                    }
                    let shown: Vec<f32> = self.cpu_anim.iter().map(|a| a.0).collect();
                    for (i, u) in shown.iter().enumerate() {
                        let x0 = rect.left() + i as f32 * bw + 1.5;
                        let slot = egui::Rect::from_min_max(egui::pos2(x0, rect.top()), egui::pos2(x0 + bw - 3.0, rect.bottom() - 14.0));
                        p.rect_filled(slot, 2.0, Color32::from_rgb(28, 34, 44));
                        let hgt = slot.height() * u.clamp(0.0, 1.04); // the bounce may overshoot a little
                        let col = load_color(*u);
                        p.rect_filled(egui::Rect::from_min_max(egui::pos2(slot.left(), slot.bottom() - hgt), slot.max), 2.0, col);
                        p.text(egui::pos2(slot.center().x, rect.bottom() - 6.0), egui::Align2::CENTER_CENTER, format!("{}", i + 1), egui::FontId::proportional(8.0), DIM);
                    }
                    ui.label(RichText::new(trf("cpu.note", &[active.to_string(), self.cpu.len().to_string(), self.perf_cores.to_string()])).color(DIM).size(11.0));
                });
                card(ui, &tr("card.gpu"), |ui| {
                    let util = *self.gpu_util.lock().unwrap();
                    // The displayed value follows the measurement with the same spring as the CPU bars.
                    if spring(&mut self.gpu_anim, util / 100.0, self.frame_dt) {
                        ui.ctx().request_repaint();
                    }
                    let live = self.gpu_anim.0.clamp(0.0, 1.03);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("{:.0} %", (live * 100.0).clamp(0.0, 100.0))).size(26.0).strong().color(if live >= 0.05 { load_color(live) } else { DIM }));
                        ui.label(RichText::new(trf("gpu.target", &[self.gpu_load.to_string(), format!("{:.0}", self.gpu_rate)])).color(DIM).size(11.0));
                    });
                    // History with the 50-75 % working band; the curve scrolls smoothly and its
                    // colour follows the load (blue, orange, red).
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 56.0), egui::Sense::hover());
                    let p = ui.painter_at(rect);
                    p.rect_filled(rect, 3.0, Color32::from_rgb(14, 18, 24));
                    let y = |v: f32| rect.bottom() - (rect.height() - 4.0) * v.clamp(0.0, 1.03) - 1.0;
                    p.rect_filled(egui::Rect::from_min_max(egui::pos2(rect.left(), y(0.75)), egui::pos2(rect.right(), y(0.5))), 0.0, Color32::from_rgb(18, 40, 62));
                    let step = rect.width() / 119.0;
                    let frac = (self.last_cpu.elapsed().as_secs_f32() / 0.5).min(1.0);
                    let n = self.util_hist.len();
                    let mut pts: Vec<(egui::Pos2, f32)> = self.util_hist.iter().enumerate().map(|(i, v)| (egui::pos2(rect.right() - ((n - 1 - i) as f32 + frac) * step, y(v / 100.0)), v / 100.0)).collect();
                    pts.push((egui::pos2(rect.right() - 4.0, y(live)), live)); // live, animated head
                    for w in pts.windows(2) {
                        let ((a, va), (b, vb)) = (w[0], w[1]);
                        let c = load_color(0.5 * (va + vb));
                        let fill = Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 34);
                        p.add(egui::Shape::convex_polygon(vec![a, b, egui::pos2(b.x, rect.bottom()), egui::pos2(a.x, rect.bottom())], fill, Stroke::NONE));
                        p.line_segment([a, b], Stroke::new(2.0, c));
                    }
                    if let Some((head, v)) = pts.last() {
                        let c = load_color(*v);
                        for (r, a) in [(7.0, 30u8), (5.0, 60), (3.0, 255)] {
                            p.circle_filled(*head, r, Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a));
                        }
                    }
                    if running {
                        ui.ctx().request_repaint(); // keep the scroll fluid while generating
                    }
                    ui.label(RichText::new(tr("gpu.note")).color(DIM).size(11.0));
                });
                card(ui, &tr("card.blocks"), |ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 86.0), egui::Sense::hover());
                    let p = ui.painter_at(rect);
                    let (cols, rows) = (12, 4);
                    let (cw, chh) = (rect.width() / cols as f32, rect.height() / rows as f32);
                    for b in 0..crate::dit::DEPTH {
                        let r = egui::Rect::from_min_size(egui::pos2(rect.left() + (b % cols) as f32 * cw + 1.5, rect.top() + (b / cols) as f32 * chh + 1.5), Vec2::new(cw - 3.0, chh - 3.0));
                        let computing = running && self.segs.get(self.cur_seg) == Some(&SegState::Diffusing) && b == self.cur_block.min(crate::dit::DEPTH - 1);
                        let fresh = self.last_stream.is_some_and(|(sb, t)| sb == b && t.elapsed() < Duration::from_millis(900));
                        // Colour = how far this block has got through all its passes (12 pastel shades).
                        let total = self.plan.map_or(pipeline::STEPS, |pl| pl.2 * pipeline::STEPS).max(1) as u32;
                        let done = self.passes[b];
                        let col = if done == 0 { Color32::from_rgb(28, 34, 44) } else { PASTELS[((done * 12 / total) as usize).min(11)] };
                        p.rect_filled(r, 3.0, col);
                        if computing {
                            p.rect_stroke(r.expand(1.0), 3.0, Stroke::new(2.0, Color32::WHITE), egui::StrokeKind::Outside);
                        } else if fresh {
                            p.rect_stroke(r.expand(1.0), 3.0, Stroke::new(2.0, OK), egui::StrokeKind::Outside);
                        }
                        p.text(r.center(), egui::Align2::CENTER_CENTER, format!("{}", b + 1), egui::FontId::proportional(9.0), if done > 0 { Color32::from_rgb(40, 44, 56) } else { DIM });
                    }
                    // Legend: the 12 shades, 0 % → 100 %.
                    let (lr, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 10.0), egui::Sense::hover());
                    let lp = ui.painter_at(lr);
                    let sw = lr.width() / 12.0;
                    for (k, c) in PASTELS.iter().enumerate() {
                        lp.rect_filled(egui::Rect::from_min_size(egui::pos2(lr.left() + k as f32 * sw, lr.top()), Vec2::new(sw, lr.height())), 0.0, *c);
                    }
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("0 %").color(DIM).size(10.0));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.label(RichText::new("100 %").color(DIM).size(10.0)));
                    });
                    ui.label(RichText::new(trf("blocks.note", &[format!("{:.1}", self.streamed_bytes as f64 / (1u64 << 30) as f64)])).color(DIM).size(11.0));
                });
                card(ui, &tr("card.log"), |ui| {
                    egui::ScrollArea::vertical().id_salt("log").max_height(220.0).stick_to_bottom(true).show(ui, |ui| {
                        for l in self.logs.iter().rev().take(200).rev() {
                            ui.label(RichText::new(l).size(11.0).color(DIM));
                        }
                    });
                });
            });
        });

        egui::CentralPanel::default().show(ui, |ui| {
            ui.add_space(6.0);
            // Progress
            card(ui, &tr("card.progress"), |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("{:.0} %", self.progress * 100.0)).size(30.0).strong().color(if self.result.is_some() { OK } else { TEXT }));
                    ui.vertical(|ui| {
                        ui.label(RichText::new(self.stage_key.map_or_else(|| self.stage.clone(), tr)).color(TEXT));
                        let mut info = String::new();
                        if running || self.result.is_some() {
                            info += &trf("progress.elapsed", &[fmt_time(self.elapsed)]);
                        }
                        if running && self.progress > 0.02 {
                            info += &trf("progress.remaining", &[fmt_time(self.elapsed / self.progress * (1.0 - self.progress))]);
                        }
                        if let Some((w, h, s, f, t)) = self.plan {
                            info += &trf("progress.plan", &[w.to_string(), h.to_string(), f.to_string(), s.to_string(), t.to_string()]);
                        }
                        ui.label(RichText::new(info).color(DIM).size(11.0));
                    });
                });
                ui.add(egui::ProgressBar::new(self.progress).desired_height(10.0).fill(if self.result.is_some() { OK } else { BLUE }));
                if let Some(e) = &self.error {
                    ui.label(RichText::new(e).color(ERR));
                }
                if let Some((path, secs, frames)) = &self.result {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(trf("result.line", &[frames.to_string(), fmt_time(*secs), path.display().to_string()])).color(DIM).size(11.0));
                        if ui.button(tr("btn.open_video")).clicked() {
                            let _ = std::process::Command::new("open").arg(path).spawn();
                        }
                    });
                }
            });
            // Segments
            if !self.segs.is_empty() {
                card(ui, &tr("card.segments"), |ui| {
                    ui.horizontal_wrapped(|ui| {
                        for (i, st) in self.segs.iter().enumerate() {
                            let (txt, col) = match st {
                                SegState::Waiting => (tr("seg.waiting"), Color32::from_rgb(28, 34, 44)),
                                SegState::Diffusing => (trf("seg.diffusing", &[(self.cur_step + 1).to_string(), pipeline::STEPS.to_string(), self.cur_block.to_string()]), BLUE_DIM),
                                SegState::Decoding => (tr("seg.decoding"), Color32::from_rgb(20, 90, 110)),
                                SegState::Done => (tr("seg.done"), Color32::from_rgb(22, 80, 56)),
                            };
                            egui::Frame::new().fill(col).corner_radius(6).inner_margin(8).show(ui, |ui| {
                                ui.vertical(|ui| {
                                    ui.label(RichText::new(trf("seg.title", &[(i + 1).to_string()])).strong().size(12.0));
                                    ui.label(RichText::new(txt).size(11.0));
                                });
                            });
                        }
                    });
                });
            }
            // Preview
            card(ui, &tr("card.preview"), |ui| {
                let avail = ui.available_size();
                let size = Vec2::new(avail.x, (avail.y - 8.0).max(120.0));
                if let (Some(t), true) = (&self.preview, !self.frame_index.is_empty()) {
                    ui.centered_and_justified(|ui| {
                        ui.add(egui::Image::from_texture(t).fit_to_exact_size(size).corner_radius(6));
                    });
                } else if let Some(t) = &self.photo_tex {
                    ui.centered_and_justified(|ui| {
                        ui.add(egui::Image::from_texture(t).fit_to_exact_size(size).corner_radius(6).tint(Color32::from_gray(110)));
                    });
                } else {
                    ui.allocate_ui(size, |ui| {
                        ui.centered_and_justified(|ui| {
                            ui.label(RichText::new(tr("preview.empty")).color(DIM));
                        });
                    });
                }
            });
        });
    }
}

pub fn launch() -> anyhow::Result<()> {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 800.0]).with_min_inner_size([1080.0, 680.0]).with_title("BYEGEN 1.0"),
        ..Default::default()
    };
    eframe::run_native("BYEGEN 1.0", opts, Box::new(|cc| Ok(Box::new(App::new(cc))))).map_err(|e| anyhow::anyhow!("{e}"))
}
