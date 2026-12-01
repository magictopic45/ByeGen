//! Audio decoding, resampling, Whisper log-mel features and the Whisper-large-v3
//! encoder (streamed layer by layer), producing one feature per video frame.

use crate::gpu::Gpu;
use crate::ops::*;
use crate::weights::Store;
use anyhow::{Context, Result, anyhow, bail};
use rayon::prelude::*;
use rustfft::{FftPlanner, num_complex::Complex};
use std::path::Path;

pub struct Pcm {
    pub rate: u32,
    pub channels: usize,
    /// Interleaved samples in [-1, 1].
    pub samples: Vec<f32>,
}

pub fn decode(path: &Path) -> Result<Pcm> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::errors::Error;
    use symphonia::core::formats::{FormatOptions, TrackType, probe::Hint};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let file = Box::new(std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?);
    let mss = MediaSourceStream::new(file, Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| anyhow!("{}", crate::i18n::trf("e.audio_format", &[e.to_string()])))?;
    let track = format.default_track(TrackType::Audio).ok_or_else(|| anyhow!("{}", crate::i18n::tr("e.no_track")))?;
    let params = track.codec_params.as_ref().and_then(|p| p.audio()).ok_or_else(|| anyhow!("{}", crate::i18n::tr("e.bad_track")))?;
    let mut decoder = symphonia::default::get_codecs().make_audio_decoder(params, &AudioDecoderOptions::default()).map_err(|e| anyhow!("{}", crate::i18n::trf("e.codec", &[e.to_string()])))?;
    let track_id = track.id;
    let mut out = Pcm { rate: 0, channels: 0, samples: Vec::new() };
    let mut buf: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(_) => break,
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(ab) => {
                out.rate = ab.spec().rate();
                out.channels = ab.spec().channels().count();
                buf.resize(ab.samples_interleaved(), 0.0);
                ab.copy_to_slice_interleaved(&mut buf);
                out.samples.extend_from_slice(&buf);
            }
            Err(Error::DecodeError(_)) => (),
            Err(_) => break,
        }
    }
    if out.samples.is_empty() || out.rate == 0 {
        bail!("{}", crate::i18n::tr("e.no_samples"));
    }
    Ok(out)
}

/// Mono, 16 kHz (windowed-sinc resampling, all cores).
pub fn to_mono_16k(pcm: &Pcm) -> Vec<f32> {
    let ch = pcm.channels.max(1);
    let mono: Vec<f32> = pcm.samples.chunks_exact(ch).map(|c| c.iter().sum::<f32>() / ch as f32).collect();
    if pcm.rate == 16000 {
        return mono;
    }
    let ratio = 16000.0 / pcm.rate as f64;
    let n_out = (mono.len() as f64 * ratio) as usize;
    let cutoff = ratio.min(1.0);
    let half = (16.0 / cutoff).ceil() as isize;
    (0..n_out)
        .into_par_iter()
        .map(|i| {
            let pos = i as f64 / ratio;
            let c = pos.floor() as isize;
            let (mut acc, mut wsum) = (0f64, 0f64);
            for j in (c - half + 1)..=(c + half) {
                if j < 0 || j as usize >= mono.len() {
                    continue;
                }
                let d = pos - j as f64;
                let x = d * cutoff;
                let sinc = if x.abs() < 1e-9 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
                let win = 0.5 + 0.5 * (std::f64::consts::PI * d / half as f64).cos();
                let wv = sinc * win;
                acc += wv * mono[j as usize] as f64;
                wsum += wv;
            }
            (acc / wsum.max(1e-9)) as f32
        })
        .collect()
}

const N_FFT: usize = 400;
const HOP: usize = 160;
const N_MELS: usize = 128;
const CHUNK_SAMPLES: usize = 480_000;
const CHUNK_FRAMES: usize = 3000;

fn hz_to_mel(f: f64) -> f64 {
    if f < 1000.0 { 3.0 * f / 200.0 } else { 15.0 + (f / 1000.0).ln() * 27.0 / 6.4f64.ln() }
}
fn mel_to_hz(m: f64) -> f64 {
    if m < 15.0 { 200.0 * m / 3.0 } else { 1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp() }
}

/// Slaney-scale, Slaney-normalised triangular filters `[N_MELS][201]`.
fn mel_filters() -> Vec<Vec<f32>> {
    let bins = N_FFT / 2 + 1;
    let (m0, m1) = (hz_to_mel(0.0), hz_to_mel(8000.0));
    let pts: Vec<f64> = (0..N_MELS + 2).map(|i| mel_to_hz(m0 + (m1 - m0) * i as f64 / (N_MELS + 1) as f64)).collect();
    (0..N_MELS)
        .map(|m| {
            let (l, c, r) = (pts[m], pts[m + 1], pts[m + 2]);
            let enorm = 2.0 / (r - l);
            (0..bins)
                .map(|b| {
                    let f = 8000.0 * b as f64 / (bins - 1) as f64;
                    (((f - l) / (c - l)).min((r - f) / (r - c)).max(0.0) * enorm) as f32
                })
                .collect()
        })
        .collect()
}

/// Whisper-large-v3 log-mel of one 30 s chunk (zero padded): `[128][3000]`.
fn log_mel_chunk(audio: &[f32], filters: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut wav = vec![0f32; CHUNK_SAMPLES];
    wav[..audio.len()].copy_from_slice(audio);
    let pad = N_FFT / 2;
    let at = |i: isize| -> f32 {
        // reflect padding
        let n = CHUNK_SAMPLES as isize;
        let j = if i < 0 { -i } else if i >= n { 2 * n - 2 - i } else { i };
        wav[j as usize]
    };
    let window: Vec<f32> = (0..N_FFT).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos()).collect();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(N_FFT);
    let bins = N_FFT / 2 + 1;
    let power: Vec<Vec<f32>> = (0..CHUNK_FRAMES)
        .into_par_iter()
        .map(|t| {
            let mut buf: Vec<Complex<f32>> = (0..N_FFT).map(|i| Complex::new(at((t * HOP + i) as isize - pad as isize) * window[i], 0.0)).collect();
            fft.process(&mut buf);
            buf[..bins].iter().map(|c| c.norm_sqr()).collect()
        })
        .collect();
    let mut mel: Vec<Vec<f32>> = filters
        .par_iter()
        .map(|f| power.iter().map(|p| f.iter().zip(p).map(|(a, b)| a * b).sum::<f32>().max(1e-10).log10()).collect())
        .collect();
    let mx = mel.iter().flat_map(|r| r.iter().cloned()).fold(f32::MIN, f32::max);
    for r in mel.iter_mut() {
        for v in r.iter_mut() {
            *v = (v.max(mx - 8.0) + 4.0) / 4.0;
        }
    }
    mel
}

const D: usize = 1280;
const HEADS: usize = 20;
const LAYERS: usize = 32;

fn vecb(gpu: &Gpu, st: &Store, name: &str) -> Result<crate::gpu::Buf> {
    let v = st.f32(name)?;
    Ok(gpu.upload_f32(&v, 1, v.len()))
}

/// Encode one mel chunk; returns the 5 pooled feature groups for the first `keep`
/// encoder frames: `[keep][5][1280]` flattened.
fn encode_chunk(gpu: &Gpu, st: &Store, mel: &[Vec<f32>], keep: usize, on_layer: &mut dyn FnMut(usize) -> bool) -> Result<Vec<f32>> {
    let t_mel = CHUNK_FRAMES;
    let t_enc = t_mel / 2;
    // conv1 (k=3, pad 1) as an unfolded linear layer; weight layout is (O, K, I).
    let mut u1 = vec![0f32; t_mel * 3 * N_MELS];
    u1.par_chunks_mut(3 * N_MELS).enumerate().for_each(|(t, row)| {
        for k in 0..3 {
            let tt = t as isize + k as isize - 1;
            if tt < 0 || tt >= t_mel as isize {
                continue;
            }
            for c in 0..N_MELS {
                row[k * N_MELS + c] = mel[c][tt as usize];
            }
        }
    });
    let u1b = gpu.upload_f32(&u1, t_mel, 3 * N_MELS);
    let h1 = gpu.alloc(t_mel, D);
    dlinear(gpu, &prep(gpu, &u1b, 0, 3 * N_MELS, 0, t_mel), &DLin::load(gpu, st, "conv1")?, &h1, 0, 0, false);
    ew(gpu, Ew::GeluErf, &h1, 0, None, t_mel, 0.0);
    // conv2 (k=3, stride 2, pad 1)
    let h1c = gpu.read(&h1);
    let mut u2 = vec![0f32; t_enc * 3 * D];
    u2.par_chunks_mut(3 * D).enumerate().for_each(|(t, row)| {
        for k in 0..3 {
            let tt = 2 * t as isize + k as isize - 1;
            if tt < 0 || tt >= t_mel as isize {
                continue;
            }
            row[k * D..(k + 1) * D].copy_from_slice(&h1c[tt as usize * D..(tt as usize + 1) * D]);
        }
    });
    let u2b = gpu.upload_f32(&u2, t_enc, 3 * D);
    let x = gpu.alloc(t_enc, D);
    dlinear(gpu, &prep(gpu, &u2b, 0, 3 * D, 0, t_enc), &DLin::load(gpu, st, "conv2")?, &x, 0, 0, false);
    ew(gpu, Ew::GeluErf, &x, 0, None, t_enc, 0.0);
    let pos = st.f32("embed_positions.weight")?;
    let posb = gpu.upload_f32(&pos[..t_enc * D], t_enc, D);
    ew(gpu, Ew::AddScaled, &x, 0, Some((&posb, 0)), t_enc, 1.0);

    // Hidden states 0..=32 are pooled as 4 means of 8 plus the last one.
    let mut out = vec![0f32; keep * 5 * D];
    let acc = gpu.alloc(t_enc, D);
    let mut flush = |group: usize, buf: &crate::gpu::Buf| {
        let v = gpu.read_rows(buf, 0, keep);
        for t in 0..keep {
            out[(t * 5 + group) * D..(t * 5 + group + 1) * D].copy_from_slice(&v[t * D..(t + 1) * D]);
        }
    };
    ew(gpu, Ew::Scale, &acc, 0, None, t_enc, 0.0);
    ew(gpu, Ew::AddScaled, &acc, 0, Some((&x, 0)), t_enc, 0.125); // hidden state 0
    let scale = ((D / HEADS) as f32).powf(-0.5);
    for l in 0..LAYERS {
        let p = format!("layers.{l}");
        let (ln1w, ln1b) = (vecb(gpu, st, &format!("{p}.self_attn_layer_norm.weight"))?, vecb(gpu, st, &format!("{p}.self_attn_layer_norm.bias"))?);
        let xn = gpu.alloc(t_enc, D);
        norm(gpu, &x, 0, &xn, 0, t_enc, NormOpts { eps: 1e-5, weight: Some(&ln1w), bias: Some(&ln1b), ..Default::default() });
        let qkv = gpu.alloc(t_enc, 3 * D);
        {
            let pre = prep(gpu, &xn, 0, D, 0, t_enc);
            dlinear(gpu, &pre, &DLin::load(gpu, st, &format!("{p}.self_attn.q_proj"))?, &qkv, 0, 0, false);
            dlinear(gpu, &pre, &DLin::load(gpu, st, &format!("{p}.self_attn.k_proj"))?, &qkv, D, 0, false);
            dlinear(gpu, &pre, &DLin::load(gpu, st, &format!("{p}.self_attn.v_proj"))?, &qkv, 2 * D, 0, false);
        }
        let att = gpu.alloc(t_enc, D);
        attention(gpu, Attn { q: &qkv, q_off: 0, q_row0: 0, nq: t_enc, kv: &qkv, k_off: D, v_off: 2 * D, nk: t_enc, heads: HEADS, d: D / HEADS, scale, mode: AttnMode::All, bias: None, out: &att, o_row0: 0 });
        dlinear(gpu, &prep(gpu, &att, 0, D, 0, t_enc), &DLin::load(gpu, st, &format!("{p}.self_attn.out_proj"))?, &x, 0, 0, true);
        let (ln2w, ln2b) = (vecb(gpu, st, &format!("{p}.final_layer_norm.weight"))?, vecb(gpu, st, &format!("{p}.final_layer_norm.bias"))?);
        norm(gpu, &x, 0, &xn, 0, t_enc, NormOpts { eps: 1e-5, weight: Some(&ln2w), bias: Some(&ln2b), ..Default::default() });
        let f = gpu.alloc(t_enc, 4 * D);
        dlinear(gpu, &prep(gpu, &xn, 0, D, 0, t_enc), &DLin::load(gpu, st, &format!("{p}.fc1"))?, &f, 0, 0, false);
        ew(gpu, Ew::GeluErf, &f, 0, None, t_enc, 0.0);
        dlinear(gpu, &prep(gpu, &f, 0, 4 * D, 0, t_enc), &DLin::load(gpu, st, &format!("{p}.fc2"))?, &x, 0, 0, true);
        gpu.wait();
        // x is now hidden state l+1
        let hs = l + 1;
        if hs == LAYERS {
            flush(3, &acc);
            flush(4, &x);
        } else {
            if hs % 8 == 0 {
                flush(hs / 8 - 1, &acc);
                ew(gpu, Ew::Scale, &acc, 0, None, t_enc, 0.0);
            }
            ew(gpu, Ew::AddScaled, &acc, 0, Some((&x, 0)), t_enc, 0.125);
        }
        if !on_layer(l) {
            bail!("{}", crate::i18n::tr("p.cancelled"));
        }
    }
    Ok(out)
}

/// One `[5, 1280]` feature per video frame for the whole audio (16 kHz mono).
/// `on_progress(done_layers, total_layers)`.
pub fn frame_features(gpu: &Gpu, dir: &Path, audio: &[f32], fps: usize, on_progress: &mut dyn FnMut(usize, usize) -> bool) -> Result<(Vec<f32>, usize)> {
    let st = Store::open_dir(dir)?;
    let filters = mel_filters();
    let video_length = audio.len() * fps / 16000;
    let need_enc = video_length * 2; // 50 Hz encoder frames
    let chunks: Vec<&[f32]> = audio.chunks(CHUNK_SAMPLES).collect();
    let total = chunks.len() * LAYERS;
    let mut groups: Vec<f32> = Vec::with_capacity(need_enc * 5 * D);
    for (ci, chunk) in chunks.iter().enumerate() {
        let have = groups.len() / (5 * D);
        if have >= need_enc {
            break;
        }
        let keep = (need_enc - have).min(CHUNK_FRAMES / 2);
        let mel = log_mel_chunk(chunk, &filters);
        let g = encode_chunk(gpu, &st, &mel, keep, &mut |l| on_progress(ci * LAYERS + l + 1, total))?;
        groups.extend_from_slice(&g);
    }
    let t = groups.len() / (5 * D);
    if t == 0 || video_length == 0 {
        bail!("{}", crate::i18n::tr("e.too_short"));
    }
    // Linear interpolation (align-corners) from 50 Hz to the video frame rate.
    let w = 5 * D;
    let mut out = vec![0f32; video_length * w];
    out.par_chunks_mut(w).enumerate().for_each(|(i, row)| {
        let src = if video_length > 1 { i as f64 * (t - 1) as f64 / (video_length - 1) as f64 } else { 0.0 };
        let lo = (src.floor() as usize).min(t - 1);
        let hi = (lo + 1).min(t - 1);
        let fr = (src - lo as f64) as f32;
        for k in 0..w {
            row[k] = groups[lo * w + k] * (1.0 - fr) + groups[hi * w + k] * fr;
        }
    });
    Ok((out, video_length))
}

/// The DiT's audio input for `num_frames` frames from `start`: each frame takes the
/// 5 features centred on it (indices clamped): `[num_frames, 5, 5, 1280]` flattened.
pub fn window(features: &[f32], total: usize, start: usize, num_frames: usize) -> Vec<f32> {
    let w = 5 * D;
    let mut out = Vec::with_capacity(num_frames * 5 * w);
    for f in start..start + num_frames {
        for o in -2i64..=2 {
            let idx = (f as i64 + o).clamp(0, total as i64 - 1) as usize;
            out.extend_from_slice(&features[idx * w..(idx + 1) * w]);
        }
    }
    out
}
