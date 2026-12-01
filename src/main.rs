mod audio;
mod dit;
mod gpu;
mod i18n;
mod motion;
mod ops;
mod pipeline;
mod selftest;
mod splat;
mod ui;
mod umt5;
mod vae;
mod video;
mod weights;

use std::path::PathBuf;

pub fn default_weights() -> PathBuf {
    if let Ok(p) = std::env::var("BYEGEN_WEIGHTS") {
        return PathBuf::from(p);
    }
    // Heavy files live in archives/ (not versioned); weights/ is still accepted.
    let rels = ["archives/weights/LongCat-Video-Avatar-1.6-q4", "weights/LongCat-Video-Avatar-1.6-q4"];
    let mut cands: Vec<PathBuf> = rels.iter().map(PathBuf::from).collect();
    if let Ok(exe) = std::env::current_exe() {
        for a in exe.ancestors().skip(1).take(4) {
            cands.extend(rels.iter().map(|r| a.join(r)));
        }
    }
    cands.iter().find(|p| p.join("dit/config.json").exists()).cloned().unwrap_or_else(|| PathBuf::from(rels[0]))
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    i18n::check().map_err(|e| anyhow::anyhow!("lang files: {e}"))?;
    // Interface language: English by default, `--lang fr` or BYEGEN_LANG=fr for French.
    if arg(&args, "--lang").or_else(|| std::env::var("BYEGEN_LANG").ok()).is_some_and(|l| l.eq_ignore_ascii_case("fr")) {
        i18n::set(i18n::FR);
    }
    match args.get(1).map(String::as_str) {
        Some("selftest") => {
            let gpu = gpu::Gpu::new()?;
            println!("GPU: {}", gpu.adapter_name);
            let ok = selftest::run(&gpu);
            std::process::exit(if ok { 0 } else { 1 });
        }
        Some("bench") => {
            let gpu = gpu::Gpu::new()?;
            println!("GPU: {}", gpu.adapter_name);
            selftest::bench(&gpu);
        }
        Some("vae-test") => {
            // Round-trip an image through the VAE: byegen vae-test <image> <out.png>
            let gpu = gpu::Gpu::new()?;
            let img = image::open(&args[2])?.to_rgb8();
            let (w, h) = ((img.width() as usize / 16 * 16).min(432), (img.height() as usize / 16 * 16).min(432));
            let img = image::imageops::crop_imm(&img, 0, 0, w as u32, h as u32).to_image();
            let px: Vec<f32> = img.as_raw().iter().map(|&v| v as f32 / 127.5 - 1.0).collect();
            let vae = vae::Vae::open(gpu.clone(), &default_weights().join("vae"))?;
            let t0 = std::time::Instant::now();
            let z = vae.encode(&px, 1, h, w);
            println!("encode {:.2}s  latent mean {:.3} rms {:.3}", t0.elapsed().as_secs_f32(), z.iter().sum::<f32>() / z.len() as f32, (z.iter().map(|v| v * v).sum::<f32>() / z.len() as f32).sqrt());
            let t0 = std::time::Instant::now();
            let mut out = Vec::new();
            vae.decode(&z, 1, h / 8, w / 8, &mut |_, f, _| {
                out = f.to_vec();
                true
            });
            println!("decode {:.2}s", t0.elapsed().as_secs_f32());
            let mse = out.iter().zip(&px).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / px.len() as f32;
            println!("reconstruction PSNR {:.1} dB", 10.0 * (4.0 / mse).log10());
            let bytes: Vec<u8> = out.iter().map(|v| ((v + 1.0) * 127.5).clamp(0.0, 255.0) as u8).collect();
            image::RgbImage::from_raw(w as u32, h as u32, bytes).unwrap().save(&args[3])?;
            print!("{}", gpu.profile_report());
        }
        Some("run") => {
            // Headless generation: byegen run --image a.png --audio b.wav [--out o.mov] [--seconds s] [--frames n] [--area px] [--budget gb]
            let gpu = gpu::Gpu::new()?;
            println!("GPU: {}", gpu.adapter_name);
            let job = pipeline::Job {
                weights: default_weights(),
                image: arg(&args, "--image").expect("--image").into(),
                audio: arg(&args, "--audio").expect("--audio").into(),
                out: arg(&args, "--out").unwrap_or("archives/out/byegen-output.mov".into()).into(),
                prompt: arg(&args, "--prompt").unwrap_or(pipeline::DEFAULT_PROMPT.into()),
                area: arg(&args, "--area").map_or(432 * 256, |v| v.parse().unwrap()),
                seg_frames: arg(&args, "--frames").map_or(29, |v| v.parse().unwrap()),
                max_seconds: arg(&args, "--seconds").map_or(0.0, |v| v.parse().unwrap()),
                seed: arg(&args, "--seed").map_or(42, |v| v.parse().unwrap()),
                budget_gb: arg(&args, "--budget").map_or(11.0, |v| v.parse().unwrap()),
                gpu_load: arg(&args, "--load").map_or(75, |v| v.parse().unwrap()),
                guide_area: arg(&args, "--guide-area").map_or(160 * 96, |v| v.parse().unwrap()),
                focus: !args.iter().any(|a| a == "--no-focus"),
            };
            let (tx, rx) = std::sync::mpsc::channel();
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let printer = std::thread::spawn(move || {
                for e in rx {
                    match e {
                        pipeline::Event::Stage(s) => println!("== {s}"),
                        pipeline::Event::Log(s) => println!("   {s}"),
                        pipeline::Event::SegmentDone { segment, secs } => println!("   {}", i18n::trf("log.segment_done", &[(segment + 1).to_string(), format!("{secs:.1}")])),
                        pipeline::Event::Done { path, secs, frames } => println!("== {}", i18n::trf("cli.done", &[path.display().to_string(), frames.to_string(), format!("{secs:.1}")])),
                        _ => {}
                    }
                }
            });
            // --engine gauss (default): Gaussian avatar driven by a low-res LongCat guide; --engine full: LongCat only.
            let gauss = arg(&args, "--engine").is_none_or(|e| e != "full");
            let job = if gauss && arg(&args, "--area").is_none() { pipeline::Job { area: 736 * 416, ..job } } else { job };
            let r = if gauss { pipeline::run_gaussian(gpu.clone(), &job, &tx, &cancel) } else { pipeline::run(gpu.clone(), &job, &tx, &cancel) };
            drop(tx);
            printer.join().ok();
            print!("{}", gpu.profile_report());
            r?;
        }
        Some("splat") => {
            // Gaussian avatar turntable: byegen splat --image a.png [--out o.mov] [--frames 100] [--area px]
            let gpu = gpu::Gpu::new()?;
            let image: PathBuf = arg(&args, "--image").expect("--image").into();
            let (iw, ih) = image::image_dimensions(&image)?;
            let (w, h) = pipeline::frame_size(iw, ih, arg(&args, "--area").map_or(736 * 416, |v| v.parse().unwrap()));
            let photo: Vec<f32> = pipeline::load_image(&image, w, h)?.iter().map(|v| (v + 1.0) * 0.5).collect();
            let t0 = std::time::Instant::now();
            let (gw, gh) = (w / 4, h / 4);
            // --rect x0,y0,x1,y1 : subject rectangle covered by the guide (default: whole frame)
            let rect: [f32; 4] = arg(&args, "--rect").map_or([0.0, 0.0, 1.0, 1.0], |v| {
                let p: Vec<f32> = v.split(',').map(|x| x.parse().unwrap()).collect();
                [p[0], p[1], p[2], p[3]]
            });
            let av = splat::build_gaussian_avatar(&gpu, &photo, w, h, gw, gh, rect);
            let r = splat::Renderer::new(gpu.clone(), &av, w as u32, h as u32);
            r.set_static(&photo, w, h, gw, gh);
            r.render(0.0);
            let front = r.read_rgb();
            println!("{} gaussiennes ({w}x{h}), construction + 1re image {:.2} s, visibles de face: {}", av.n, t0.elapsed().as_secs_f32(), r.visible());
            let mse = front.iter().zip(&photo).map(|(a, b)| (*a as f32 / 255.0 - b).powi(2)).sum::<f32>() / photo.len() as f32;
            println!("fidélité de face vs photo: PSNR {:.1} dB", 10.0 * (1.0 / mse).log10());
            // Dev: re-run only the Gaussian stage on guide frames dumped as PNGs (--guide-frames dir).
            if let Some(dir) = arg(&args, "--guide-frames") {
                let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "png")).collect();
                files.sort();
                let g0 = image::open(&files[0])?.to_rgb8();
                let (gw, gh) = (g0.width() as usize, g0.height() as usize);
                let av = splat::build_gaussian_avatar(&gpu, &photo, w, h, gw, gh, rect);
                let r = splat::Renderer::new(gpu.clone(), &av, w as u32, h as u32);
                let mut tr = motion::Tracker::new(g0.as_raw(), gw, gh);
                let out: PathBuf = arg(&args, "--out").unwrap_or("archives/out/regauss.mov".into()).into();
                let mut mov = video::MovWriter::create(&out, w, h, 25)?;
                for f in &files {
                    let (d, c) = tr.step(image::open(f)?.to_rgb8().as_raw());
                    r.set_fields(&d, &c, gw, gh);
                    r.render(0.0);
                    mov.push_rgb(&r.read_rgb(), 1)?;
                }
                mov.finish(&[], 44100, 1)?;
                println!("vidéo: {}", out.display());
                return Ok(());
            }
            // Frame time of the full GPU loop (4 compute dispatches + 1 draw call), no read-back.
            let nfr: usize = arg(&args, "--frames").map_or(100, |v| v.parse().unwrap());
            let mut times = Vec::new();
            for i in 0..200 {
                let t = std::time::Instant::now();
                r.render(0.45 * (i as f32 * 0.05).sin());
                gpu.wait();
                times.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("temps par image: médiane {:.2} ms, p95 {:.2} ms, p99 {:.2} ms (budget 40 ms) — 1 draw call", times[100], times[190], times[198]);
            let out: PathBuf = arg(&args, "--out").unwrap_or("archives/out/splat.mov".into()).into();
            let mut mov = video::MovWriter::create(&out, w, h, 25)?;
            for i in 0..nfr {
                r.render(0.45 * (i as f32 / nfr as f32 * std::f32::consts::TAU).sin());
                mov.push_rgb(&r.read_rgb(), 1)?;
            }
            mov.finish(&[], 44100, 1)?;
            println!("vidéo: {}", out.display());
        }
        None | Some("--lang") => ui::launch()?,
        _ => println!("usage: byegen [run|selftest|bench|vae-test]  (sans argument : interface graphique)"),
    }
    Ok(())
}
