//! End-to-end generation: photo + speech → talking-avatar video.
//! Components are loaded one after the other (text encoder → audio encoder →
//! VAE → DiT) and the video is produced segment by segment, each segment's
//! frames being streamed to the UI and to the output file as they are decoded.

use crate::audio;
use crate::dit::{BlockEvent, Cond, DEPTH, Dit, LoraMix};
use crate::gpu::Gpu;
use crate::i18n::{tr, trf};
use crate::umt5;
use crate::vae::Vae;
use crate::video::MovWriter;
use anyhow::{Context, Result, bail};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::time::Instant;

pub const FPS: usize = 25;
pub const STEPS: usize = 8;
const COND_FRAMES: usize = 13;
const REF_INDEX: usize = 10;
const SHIFT: f32 = 7.0;
pub const DEFAULT_PROMPT: &str = "A person is talking to the camera with natural facial expressions, lip movements matching the speech, and subtle head and body movements.";

#[derive(Clone)]
pub struct Job {
    pub weights: PathBuf,
    pub image: PathBuf,
    pub audio: PathBuf,
    pub out: PathBuf,
    pub prompt: String,
    /// Target pixel area of a frame (e.g. 432*256).
    pub area: usize,
    /// Frames per segment (4k+1).
    pub seg_frames: usize,
    /// Upper bound on the clip length in seconds (0 = whole audio).
    pub max_seconds: f32,
    pub seed: u64,
    /// GPU memory allowed for resident DiT blocks (layer offloading budget).
    pub budget_gb: f32,
    /// Target GPU load in percent (50-100).
    pub gpu_load: u32,
    /// Gaussian engine: LongCat only renders a low-resolution guide of this pixel area.
    pub guide_area: usize,
    /// Gaussian engine: find the subject first and spend the neural guide on it only.
    pub focus: bool,
}

#[derive(Clone, Debug)]
pub enum Event {
    Stage(String),
    Log(String),
    Plan { width: usize, height: usize, segments: usize, total_frames: usize, tokens: usize },
    /// Layer offloading: a DiT block was streamed SSD → GPU.
    Stream { block: usize, bytes: u64, resident_bytes: u64 },
    Step { segment: usize, step: usize, block: usize, step_secs: f32 },
    /// Decoded frames of a segment (RGB8), ready to display.
    Frames { segment: usize, first: usize, count: usize, width: usize, height: usize, rgb: Arc<Vec<u8>> },
    /// The segment's diffusion is over; its frames are now being decoded.
    Decoding { segment: usize },
    SegmentDone { segment: usize, secs: f32 },
    Progress(f32),
    Done { path: PathBuf, secs: f32, frames: usize },
    Error(String),
}

/// Deterministic Gaussian noise (xoshiro256** + Box-Muller).
struct Noise([u64; 4]);
impl Noise {
    fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut s = [0u64; 4];
        for v in s.iter_mut() {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *v = x ^ (x >> 31);
        }
        Noise(s)
    }
    fn u(&mut self) -> f64 {
        let s = &mut self.0;
        let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        ((r >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self, n: usize) -> Vec<f32> {
        let mut v = Vec::with_capacity(n + 1);
        while v.len() < n {
            let (a, b) = (self.u(), self.u());
            let r = (-2.0 * a.ln()).sqrt();
            v.push((r * (2.0 * std::f64::consts::PI * b).cos()) as f32);
            v.push((r * (2.0 * std::f64::consts::PI * b).sin()) as f32);
        }
        v.truncate(n);
        v
    }
}

/// Distilled 8-step sigma schedule (shifted), with the terminal 0.
fn sigmas() -> Vec<f32> {
    let mut s: Vec<f32> = (0..STEPS).map(|k| (999.0 - 125.0 * k as f32) / 999.0).map(|x| SHIFT * x / (1.0 + (SHIFT - 1.0) * x)).collect();
    s.push(0.0);
    s
}

/// Frame size (multiples of 16) with the image's aspect ratio and about `area` pixels.
pub fn frame_size(img_w: u32, img_h: u32, area: usize) -> (usize, usize) {
    let ratio = img_h as f64 / img_w as f64;
    let h = ((area as f64 * ratio).sqrt() / 16.0).round().max(4.0) as usize * 16;
    let w = ((area as f64 / ratio).sqrt() / 16.0).round().max(4.0) as usize * 16;
    (w, h)
}

/// Resize to cover, centre-crop, to `[H, W, 3]` in [-1, 1].
pub fn load_image(path: &std::path::Path, w: usize, h: usize) -> Result<Vec<f32>> {
    let img = image::open(path).with_context(|| format!("image {}", path.display()))?.to_rgb8();
    let scale = (w as f64 / img.width() as f64).max(h as f64 / img.height() as f64);
    let (rw, rh) = (((img.width() as f64 * scale).round() as u32).max(w as u32), ((img.height() as f64 * scale).round() as u32).max(h as u32));
    let resized = image::imageops::resize(&img, rw, rh, image::imageops::FilterType::CatmullRom);
    let crop = image::imageops::crop_imm(&resized, (rw - w as u32) / 2, (rh - h as u32) / 2, w as u32, h as u32).to_image();
    Ok(crop.as_raw().iter().map(|&v| v as f32 / 127.5 - 1.0).collect())
}

fn to_rgb8(px: &[f32]) -> Vec<u8> {
    px.iter().map(|v| ((v + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8).collect()
}

pub fn run(gpu: Arc<Gpu>, job: &Job, tx: &Sender<Event>, cancel: &AtomicBool) -> Result<()> {
    let t_start = Instant::now();
    gpu.load_target.store(job.gpu_load, Ordering::Relaxed);
    let send = |e: Event| {
        let _ = tx.send(e);
    };
    let alive = || !cancel.load(Ordering::Relaxed);
    let wdir = &job.weights;
    let nf = job.seg_frames;
    assert!(nf % 4 == 1 && nf > COND_FRAMES);

    // ---- inputs and plan -------------------------------------------------------
    send(Event::Stage(tr("p.read")));
    let (iw, ih) = image::image_dimensions(&job.image).with_context(|| format!("image {}", job.image.display()))?;
    let (w, h) = frame_size(iw, ih, job.area);
    let image = load_image(&job.image, w, h)?;
    let pcm = audio::decode(&job.audio)?;
    let mut wav = audio::to_mono_16k(&pcm);
    let audio_secs = wav.len() as f32 / 16000.0;
    let want_secs = if job.max_seconds > 0.0 { audio_secs.min(job.max_seconds) } else { audio_secs };
    let want_frames = ((want_secs * FPS as f32) as usize).max(1);
    let stride = nf - COND_FRAMES;
    let segments = if want_frames <= nf { 1 } else { 1 + (want_frames - nf).div_ceil(stride) };
    let gen_frames = nf + (segments - 1) * stride;
    let out_frames = want_frames.min(gen_frames);
    // The model is driven by the audio of the generated span plus one second (zero padded).
    wav.resize(gen_frames * 16000 / FPS + 16000, 0.0);
    wav.truncate(gen_frames * 16000 / FPS + 16000);
    let (hl, wl) = (h / 8, w / 8);
    let t_lat = 1 + (nf - 1) / 4;
    let tokens = t_lat * (hl / 2) * (wl / 2);
    send(Event::Plan { width: w, height: h, segments, total_frames: out_frames, tokens });
    send(Event::Log(trf("p.plan", &[format!("{audio_secs:.1}"), out_frames.to_string(), format!("{:.2}", out_frames as f32 / FPS as f32), segments.to_string(), nf.to_string(), w.to_string(), h.to_string(), tokens.to_string()])));

    // Progress weights (rough relative costs).
    let total_units = 4.0 + 3.0 + segments as f32 * (STEPS * DEPTH) as f32 * 1.0 + segments as f32 * t_lat as f32 * 6.0;
    let done_units = std::cell::Cell::new(0f32);
    let progress = |add: f32| {
        done_units.set(done_units.get() + add);
        let _ = tx.send(Event::Progress((done_units.get() / total_units).min(1.0)));
    };

    // ---- text encoder (streamed, then released) --------------------------------
    send(Event::Stage(tr("p.text")));
    let ids = umt5::tokenize(&wdir.join("tokenizer/tokenizer.json"), &job.prompt, 512)?;
    let t0 = Instant::now();
    static TEXT_CACHE: std::sync::Mutex<Option<(String, Vec<f32>)>> = std::sync::Mutex::new(None);
    let cached = TEXT_CACHE.lock().unwrap().as_ref().filter(|(p, _)| *p == job.prompt).map(|(_, v)| v.clone());
    let text = match cached {
        Some(v) => v,
        None => {
            let v = umt5::encode(&gpu, &wdir.join("text_encoder"), &ids, &mut |b, n| {
                let _ = tx.send(Event::Progress(4.0 * b as f32 / n as f32 / total_units));
                alive()
            })?;
            *TEXT_CACHE.lock().unwrap() = Some((job.prompt.clone(), v.clone()));
            v
        }
    };
    gpu.clear_pool();
    progress(4.0);
    send(Event::Log(trf("p.text_done", &[ids.len().to_string(), format!("{:.1}", t0.elapsed().as_secs_f32())])));

    // ---- audio encoder -----------------------------------------------------------
    send(Event::Stage(tr("p.voice")));
    let t0 = Instant::now();
    let (feats, feat_frames) = audio::frame_features(&gpu, &wdir.join("audio_encoder"), &wav, FPS, &mut |_, _| alive())?;
    gpu.clear_pool();
    progress(3.0);
    send(Event::Log(trf("p.voice_done", &[feat_frames.to_string(), format!("{:.1}", t0.elapsed().as_secs_f32())])));

    // ---- VAE + DiT ------------------------------------------------------------------
    send(Event::Stage(tr("p.load")));
    let vae = Vae::open(gpu.clone(), &wdir.join("vae"))?;
    let mut dit = Dit::open(gpu.clone(), &wdir.join("dit"), &[wdir.join("lora/dmd_lora.safetensors"), wdir.join("lora/opsd_lora.safetensors")], (job.budget_gb as f64 * (1u64 << 30) as f64) as u64)?;
    let text_buf = dit.embed_text(&text, ids.len());
    drop(text);
    let ref_latent = vae.encode(&image, 1, h, w); // [16, 1, hl, wl]
    let lat_frame = hl * wl;
    let sig = sigmas();
    let mut writer = MovWriter::create(&job.out, w, h, FPS)?;
    let mut prev_tail: Vec<f32> = Vec::new(); // last COND_FRAMES frames of the previous segment

    for seg in 0..segments {
        let t_seg = Instant::now();
        let cont = seg > 0;
        send(Event::Stage(trf("p.diffusion", &[(seg + 1).to_string(), segments.to_string(), STEPS.to_string(), DEPTH.to_string()])));
        let noise = Noise::new(job.seed + seg as u64).normal(16 * t_lat * lat_frame);
        // Latent layout is [16, T, hl, wl]; build the conditioning prefix.
        let (tt, ncl, cond_lat): (usize, usize, Vec<Vec<f32>>) = if !cont {
            (t_lat, 1, vec![ref_latent.clone()])
        } else {
            send(Event::Log(tr("p.reencode")));
            let cl = vae.encode(&prev_tail, COND_FRAMES, h, w); // [16, 4, hl, wl]
            (t_lat + 1, 1 + 1 + (COND_FRAMES - 1) / 4, vec![ref_latent.clone(), cl])
        };
        let n_cond_noise = ncl - cont as usize; // noise frames replaced by clean latents (excluding the reference)
        let mut lat = vec![0f32; 16 * tt * lat_frame];
        for c in 0..16 {
            let mut f = 0;
            for cl in &cond_lat {
                let ct = cl.len() / (16 * lat_frame);
                lat[(c * tt + f) * lat_frame..(c * tt + f + ct) * lat_frame].copy_from_slice(&cl[c * ct * lat_frame..(c + 1) * ct * lat_frame]);
                f += ct;
            }
            let rest = tt - ncl;
            lat[(c * tt + ncl) * lat_frame..(c + 1) * tt * lat_frame].copy_from_slice(&noise[(c * t_lat + n_cond_noise) * lat_frame..(c * t_lat + n_cond_noise + rest) * lat_frame]);
        }
        let win = audio::window(&feats, feat_frames, seg * stride, nf);
        let audio_buf = dit.audio_tokens(&win, nf, cont);
        let cond = Cond { text: &text_buf, audio: &audio_buf, num_cond: ncl, ref_index: cont.then_some(REF_INDEX) };

        for step in 0..STEPS {
            let t_step = Instant::now();
            // Avatar 1.6: DMD LoRA for the first 4 steps, OPSD LoRA for the last 4.
            let mix = LoraMix(vec![if step < 4 { (0, 1.0) } else { (1, 1.0) }]);
            let mut resident = 0u64;
            let pred = {
                let mut cb = |e: BlockEvent| {
                    match e {
                        BlockEvent::Streamed { block, bytes } => {
                            resident += bytes;
                            let _ = tx.send(Event::Stream { block, bytes, resident_bytes: resident });
                        }
                        BlockEvent::Done { block } => {
                            let _ = tx.send(Event::Step { segment: seg, step, block: block + 1, step_secs: t_step.elapsed().as_secs_f32() });
                            let _ = tx.send(Event::Progress(((done_units.get() + (step * DEPTH + block + 1) as f32) / total_units).min(1.0)));
                        }
                    }
                    alive()
                };
                dit.forward(&lat, (tt, hl, wl), sig[step] * 1000.0, &cond, &mix, &mut cb)?
            };
            // Euler step on the noise frames; the model predicts the negative velocity.
            let ds = sig[step + 1] - sig[step];
            for c in 0..16 {
                let a = (c * tt + ncl) * lat_frame;
                let b = (c + 1) * tt * lat_frame;
                for i in a..b {
                    lat[i] -= ds * pred[i];
                }
            }
            send(Event::Log(trf("p.step", &[(seg + 1).to_string(), (step + 1).to_string(), STEPS.to_string(), format!("{:.1}", t_step.elapsed().as_secs_f32())])));
        }
        progress((STEPS * DEPTH) as f32);

        // Drop the reference latent of continuation segments, then decode (streamed).
        send(Event::Decoding { segment: seg });
        send(Event::Stage(trf("p.decode", &[(seg + 1).to_string(), segments.to_string()])));
        let dec: Vec<f32> = if cont {
            let mut d = vec![0f32; 16 * t_lat * lat_frame];
            for c in 0..16 {
                d[c * t_lat * lat_frame..(c + 1) * t_lat * lat_frame].copy_from_slice(&lat[(c * tt + 1) * lat_frame..(c + 1) * tt * lat_frame]);
            }
            d
        } else {
            lat
        };
        let skip = if cont { COND_FRAMES } else { 0 }; // these frames repeat the previous segment
        let fsz = h * w * 3;
        let mut seg_frames: Vec<f32> = Vec::with_capacity(nf * fsz);
        let mut err: Option<anyhow::Error> = None;
        vae.decode(&dec, t_lat, hl, wl, &mut |first, px, count| {
            seg_frames.extend_from_slice(px);
            let lo = first.max(skip);
            let hi = first + count;
            if hi > lo {
                let room = out_frames.saturating_sub(writer.frames());
                let n = (hi - lo).min(room);
                if n > 0 {
                    let rgb = to_rgb8(&px[(lo - first) * fsz..(lo - first + n) * fsz]);
                    if let Err(e) = writer.push_rgb(&rgb, n) {
                        err = Some(e);
                        return false;
                    }
                    let _ = tx.send(Event::Frames { segment: seg, first: writer.frames() - n, count: n, width: w, height: h, rgb: Arc::new(rgb) });
                }
            }
            progress(6.0);
            alive()
        });
        if let Some(e) = err {
            return Err(e);
        }
        if !alive() {
            bail!("{}", tr("p.cancelled"));
        }
        prev_tail = seg_frames[(nf - COND_FRAMES) * fsz..].to_vec();
        gpu.clear_pool();
        send(Event::SegmentDone { segment: seg, secs: t_seg.elapsed().as_secs_f32() });
    }
    dit.evict_all();

    send(Event::Stage(tr("p.finalize")));
    let frames = writer.frames();
    writer.finish(&pcm.samples, pcm.rate, pcm.channels)?;
    send(Event::Progress(1.0));
    send(Event::Done { path: job.out.clone(), secs: t_start.elapsed().as_secs_f32(), frames });
    Ok(())
}

/// Run LongCat on `job` and collect its frames (RGB8) instead of showing them.
/// Progress is mapped into `[p0, p1]`; `label` prefixes the stage names.
fn neural_pass(gpu: &Arc<Gpu>, job: &Job, tx: &Sender<Event>, cancel: &AtomicBool, label: &str, p0: f32, p1: f32, plan: Option<(usize, usize)>) -> Result<(Vec<Arc<Vec<u8>>>, usize, usize)> {
    let (gtx, grx) = std::sync::mpsc::channel::<Event>();
    let mut frames: Vec<Arc<Vec<u8>>> = Vec::new();
    let mut dims = (0usize, 0usize);
    let res = std::thread::scope(|sc| {
        let fwd = sc.spawn(|| {
            for e in grx {
                match e {
                    Event::Frames { width, height, rgb, count, .. } => {
                        dims = (width, height);
                        let fsz = width * height * 3;
                        for i in 0..count {
                            frames.push(Arc::new(rgb[i * fsz..(i + 1) * fsz].to_vec()));
                        }
                    }
                    Event::Progress(p) => {
                        let _ = tx.send(Event::Progress(p0 + p * (p1 - p0)));
                    }
                    Event::Plan { segments, total_frames, tokens, .. } => {
                        if let Some((w, h)) = plan {
                            let _ = tx.send(Event::Plan { width: w, height: h, segments, total_frames, tokens });
                        }
                    }
                    Event::Done { .. } => {}
                    Event::SegmentDone { .. } | Event::Decoding { .. } | Event::Step { .. } | Event::Stream { .. } if plan.is_none() => {}
                    Event::Stage(s) => {
                        let _ = tx.send(Event::Stage(format!("{label} — {s}")));
                    }
                    other => {
                        let _ = tx.send(other);
                    }
                }
            }
        });
        let r = run(gpu.clone(), job, &gtx, cancel);
        drop(gtx);
        fwd.join().ok();
        r
    });
    res?;
    if frames.is_empty() {
        bail!("{}", trf("p.no_frames", &[label.to_string()]));
    }
    Ok((frames, dims.0, dims.1))
}

/// Where is the subject? LongCat re-renders the whole frame and makes a busy background
/// flicker, so raw frame differences light up everywhere. Averaging three windows of
/// frames cancels the flicker and keeps sustained motion (head, mouth, hands); a mild
/// centre prior and the connected region around the strongest motion then give the
/// subject. Returns (x0, y0, x1, y1) in [0, 1], or `None` to keep the whole frame.
fn subject_box(frames: &[Arc<Vec<u8>>], gw: usize, gh: usize) -> Option<[f32; 4]> {
    let n = frames.len();
    if n < 9 {
        return None;
    }
    let np = gw * gh;
    let luma = |f: &[u8], i: usize| 0.299 * f[i * 3] as f32 + 0.587 * f[i * 3 + 1] as f32 + 0.114 * f[i * 3 + 2] as f32;
    let mean = |a: usize, b: usize| -> Vec<f32> { (0..np).map(|i| frames[a..b].iter().map(|f| luma(f, i)).sum::<f32>() / (b - a) as f32).collect() };
    let k = n / 3;
    let (a, b, c) = (mean(1, k), mean(k, 2 * k), mean(2 * k, n));
    let mv: Vec<f32> = (0..np).map(|i| (a[i] - b[i]).abs().max((b[i] - c[i]).abs()).max((a[i] - c[i]).abs())).collect();
    let r = 3isize;
    let mut sm = vec![0f32; np];
    for y in 0..gh as isize {
        for x in 0..gw as isize {
            let (mut s, mut cnt) = (0f32, 0f32);
            for yy in (y - r).max(0)..(y + r + 1).min(gh as isize) {
                for xx in (x - r).max(0)..(x + r + 1).min(gw as isize) {
                    s += mv[yy as usize * gw + xx as usize];
                    cnt += 1.0;
                }
            }
            let u = (x as f32 + 0.5) / gw as f32 - 0.5;
            sm[y as usize * gw + x as usize] = s / cnt * (-(u / 0.35).powi(2)).exp();
        }
    }
    let (pk, mx) = sm.iter().cloned().enumerate().fold((0, 0f32), |m, (i, v)| if v > m.1 { (i, v) } else { m });
    if mx < 4.0 {
        return None;
    }
    let thr = 0.3 * mx;
    let mut seen = vec![false; np];
    let mut stack = vec![pk];
    seen[pk] = true;
    let (mut x0, mut y0, mut x1, mut y1) = (gw, gh, 0usize, 0usize);
    while let Some(i) = stack.pop() {
        let (x, y) = (i % gw, i / gw);
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x + 1);
        y1 = y1.max(y + 1);
        let mut push = |j: usize| {
            if !seen[j] && sm[j] >= thr {
                seen[j] = true;
                stack.push(j);
            }
        };
        if x > 0 { push(i - 1); }
        if x + 1 < gw { push(i + 1); }
        if y > 0 { push(i - gw); }
        if y + 1 < gh { push(i + gw); }
    }
    let (bw, bh) = ((x1 - x0) as f32 / gw as f32, (y1 - y0) as f32 / gh as f32);
    // Margins for gestures beyond what the short probe shows.
    let (px, py) = (0.15 * bw + 0.03, 0.10 * bh + 0.03);
    let r = [(x0 as f32 / gw as f32 - px).max(0.0), (y0 as f32 / gh as f32 - py).max(0.0), (x1 as f32 / gw as f32 + px).min(1.0), (y1 as f32 / gh as f32 + py).min(1.0)];
    if (r[2] - r[0]) * (r[3] - r[1]) > 0.85 {
        return None;
    }
    Some(r)
}

/// Gaussian engine. LongCat produces a low-resolution guide video (a fraction of the
/// compute of a full generation), restricted to the subject when `job.focus` is set;
/// the persistent full-resolution Gaussian avatar built from the photo is then deformed
/// frame by frame to follow the guide and rendered with one draw call per frame.
pub fn run_gaussian(gpu: Arc<Gpu>, job: &Job, tx: &Sender<Event>, cancel: &AtomicBool) -> Result<()> {
    use crate::{motion::Tracker, splat};
    let t_start = Instant::now();
    let (iw, ih) = image::image_dimensions(&job.image).with_context(|| format!("image {}", job.image.display()))?;
    let (w, h) = frame_size(iw, ih, job.area);
    let photo: Vec<f32> = load_image(&job.image, w, h)?.iter().map(|v| (v + 1.0) * 0.5).collect();
    const NEURAL_SHARE: f32 = 0.94;

    // ---- 0. where is the subject? (tiny, short probe) ------------------------------
    let mut rect = [0f32, 0.0, 1.0, 1.0];
    let mut guide_image = job.image.clone();
    let mut p_start = 0.0;
    if job.focus {
        let probe_job = Job { area: 96 * 64, seg_frames: 29, max_seconds: 1.16, out: job.out.with_extension("probe.mov"), ..job.clone() };
        let (pf, pw, ph) = neural_pass(&gpu, &probe_job, tx, cancel, &tr("p.probe"), 0.0, 0.08, None)?;
        let _ = std::fs::remove_file(&probe_job.out);
        p_start = 0.08;
        match subject_box(&pf, pw, ph) {
            Some(r) => {
                // Snap to pixels and write the subject crop: the guide is generated on it alone.
                let (x0, y0) = ((r[0] * w as f32) as usize, (r[1] * h as f32) as usize);
                let (x1, y1) = (((r[2] * w as f32).ceil() as usize).min(w), ((r[3] * h as f32).ceil() as usize).min(h));
                rect = [x0 as f32 / w as f32, y0 as f32 / h as f32, x1 as f32 / w as f32, y1 as f32 / h as f32];
                let mut px = Vec::with_capacity((x1 - x0) * (y1 - y0) * 3);
                for y in y0..y1 {
                    px.extend(photo[(y * w + x0) * 3..(y * w + x1) * 3].iter().map(|v| (v * 255.0).round() as u8));
                }
                guide_image = job.out.with_extension("sujet.png");
                image::RgbImage::from_raw((x1 - x0) as u32, (y1 - y0) as u32, px).unwrap().save(&guide_image)?;
                let _ = tx.send(Event::Log(trf("p.subject_found", &[format!("{:.0}", t_start.elapsed().as_secs_f32()), format!("{:.0}", 100.0 * (rect[2] - rect[0]) * (rect[3] - rect[1])), (x1 - x0).to_string(), (y1 - y0).to_string()])));
            }
            None => {
                let _ = tx.send(Event::Log(tr("p.subject_full")));
            }
        }
    }

    // ---- 1. neural guide (LongCat, low resolution, subject only) -------------------
    // Same pixel density as a full-frame guide: the neural compute scales with the subject's area.
    let rect_area = (rect[2] - rect[0]) * (rect[3] - rect[1]);
    let guide_job = Job { area: ((job.guide_area as f32 * rect_area) as usize).max(64 * 64), image: guide_image.clone(), out: job.out.with_extension("guide.mov"), ..job.clone() };
    let t_guide0 = Instant::now();
    let (guide, gw, gh) = neural_pass(&gpu, &guide_job, tx, cancel, &tr("p.guide"), p_start, NEURAL_SHARE, Some((w, h)))?;
    let _ = tx.send(Event::Log(trf("p.guide_done", &[gw.to_string(), gh.to_string(), guide.len().to_string(), format!("{:.0}", t_guide0.elapsed().as_secs_f32())])));

    // ---- 2. persistent Gaussian avatar, animated by the guide ------------------------
    let _ = tx.send(Event::Stage(trf("p.render", &[w.to_string(), h.to_string()])));
    gpu.clear_pool();
    let t_g = Instant::now();
    let avatar = splat::build_gaussian_avatar(&gpu, &photo, w, h, gw, gh, rect);
    let renderer = splat::Renderer::new(gpu.clone(), &avatar, w as u32, h as u32);
    let mut tracker = Tracker::new(&guide[0], gw, gh);
    let mut writer = MovWriter::create(&job.out, w, h, FPS)?;
    let n = guide.len();
    for (i, g) in guide.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            bail!("{}", tr("p.cancelled"));
        }
        let (motion, guide_px) = tracker.step(g);
        renderer.set_fields(&motion, &guide_px, gw, gh);
        renderer.render(0.0);
        let rgb = renderer.read_rgb();
        writer.push_rgb(&rgb, 1)?;
        let _ = tx.send(Event::Frames { segment: 0, first: i, count: 1, width: w, height: h, rgb: Arc::new(rgb) });
        let _ = tx.send(Event::Progress(NEURAL_SHARE + (1.0 - NEURAL_SHARE) * (i + 1) as f32 / n as f32));
    }
    let ms = t_g.elapsed().as_secs_f32() * 1000.0 / n as f32;
    let _ = tx.send(Event::Log(trf("p.render_done", &[avatar.n.to_string(), n.to_string(), format!("{ms:.1}")])));
    let pcm = audio::decode(&job.audio)?;
    let frames = writer.frames();
    writer.finish(&pcm.samples, pcm.rate, pcm.channels)?;
    let _ = tx.send(Event::Progress(1.0));
    let _ = tx.send(Event::Done { path: job.out.clone(), secs: t_start.elapsed().as_secs_f32(), frames });
    Ok(())
}
