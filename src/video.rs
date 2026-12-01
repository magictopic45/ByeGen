//! Streaming QuickTime (.mov) writer in pure Rust: Motion-JPEG video + 16-bit PCM audio.
//! Frames are appended as they are decoded; the index (`moov`) is written at the end.

use anyhow::Result;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

pub struct MovWriter {
    f: BufWriter<File>,
    w: u32,
    h: u32,
    fps: u32,
    mdat_start: u64,
    pos: u64,
    frame_offsets: Vec<u32>,
    frame_sizes: Vec<u32>,
}

fn atom(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(body.len() + 8);
    v.extend_from_slice(&(body.len() as u32 + 8).to_be_bytes());
    v.extend_from_slice(kind);
    v.extend_from_slice(body);
    v
}
fn u32b(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_be_bytes());
}
fn u16b(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_be_bytes());
}
const MATRIX: [u32; 9] = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x4000_0000];

impl MovWriter {
    pub fn create(path: &Path, w: usize, h: usize, fps: usize) -> Result<MovWriter> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let mut f = BufWriter::new(File::create(path)?);
        let mut ftyp = Vec::new();
        ftyp.extend_from_slice(b"qt  ");
        u32b(&mut ftyp, 0x200);
        ftyp.extend_from_slice(b"qt  ");
        let ftyp = atom(b"ftyp", &ftyp);
        f.write_all(&ftyp)?;
        let mdat_start = ftyp.len() as u64;
        f.write_all(&[0, 0, 0, 0])?;
        f.write_all(b"mdat")?;
        Ok(MovWriter { f, w: w as u32, h: h as u32, fps: fps as u32, mdat_start, pos: mdat_start + 8, frame_offsets: vec![], frame_sizes: vec![] })
    }

    pub fn frames(&self) -> usize {
        self.frame_sizes.len()
    }

    /// Append RGB8 frames (`count` frames of w*h*3 bytes); JPEG encoding runs on all cores.
    pub fn push_rgb(&mut self, rgb: &[u8], count: usize) -> Result<()> {
        let fsz = (self.w * self.h * 3) as usize;
        let (w, h) = (self.w, self.h);
        let jpegs: Vec<Vec<u8>> = (0..count)
            .into_par_iter()
            .map(|i| {
                let mut out = Vec::new();
                let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 93);
                enc.encode(&rgb[i * fsz..(i + 1) * fsz], w, h, image::ExtendedColorType::Rgb8).expect("jpeg");
                out
            })
            .collect();
        for j in jpegs {
            self.f.write_all(&j)?;
            self.frame_offsets.push(self.pos as u32);
            self.frame_sizes.push(j.len() as u32);
            self.pos += j.len() as u64;
        }
        Ok(())
    }

    fn trak(&self, id: u32, video: bool, timescale: u32, duration: u32, movie_dur: u32, stsd: Vec<u8>, stbl_rest: Vec<u8>) -> Vec<u8> {
        let mut tkhd = Vec::new();
        u32b(&mut tkhd, 0x0000_000f);
        u32b(&mut tkhd, 0);
        u32b(&mut tkhd, 0);
        u32b(&mut tkhd, id);
        u32b(&mut tkhd, 0);
        u32b(&mut tkhd, movie_dur);
        tkhd.extend_from_slice(&[0; 8]);
        u16b(&mut tkhd, 0);
        u16b(&mut tkhd, 0);
        u16b(&mut tkhd, if video { 0 } else { 0x0100 });
        u16b(&mut tkhd, 0);
        for m in MATRIX {
            u32b(&mut tkhd, m);
        }
        u32b(&mut tkhd, if video { self.w << 16 } else { 0 });
        u32b(&mut tkhd, if video { self.h << 16 } else { 0 });

        let mut mdhd = Vec::new();
        u32b(&mut mdhd, 0);
        u32b(&mut mdhd, 0);
        u32b(&mut mdhd, 0);
        u32b(&mut mdhd, timescale);
        u32b(&mut mdhd, duration);
        u16b(&mut mdhd, 0);
        u16b(&mut mdhd, 0);

        let hdlr = |ctype: &[u8; 4], sub: &[u8; 4], name: &str| {
            let mut v = Vec::new();
            u32b(&mut v, 0);
            v.extend_from_slice(ctype);
            v.extend_from_slice(sub);
            v.extend_from_slice(&[0; 12]);
            v.push(name.len() as u8);
            v.extend_from_slice(name.as_bytes());
            atom(b"hdlr", &v)
        };
        let mut mh = Vec::new();
        if video {
            u32b(&mut mh, 1);
            u16b(&mut mh, 0x40);
            for _ in 0..3 {
                u16b(&mut mh, 0x8000);
            }
        } else {
            u32b(&mut mh, 0);
            u16b(&mut mh, 0);
            u16b(&mut mh, 0);
        }
        let mh = atom(if video { b"vmhd" } else { b"smhd" }, &mh);
        let mut dref = Vec::new();
        u32b(&mut dref, 0);
        u32b(&mut dref, 1);
        dref.extend_from_slice(&atom(b"alis", &[0, 0, 0, 1]));
        let dinf = atom(b"dinf", &atom(b"dref", &dref));
        let mut sd = Vec::new();
        u32b(&mut sd, 0);
        u32b(&mut sd, 1);
        sd.extend_from_slice(&stsd);
        let mut stbl = atom(b"stsd", &sd);
        stbl.extend_from_slice(&stbl_rest);
        let mut minf = mh;
        minf.extend_from_slice(&hdlr(b"dhlr", b"alis", "DataHandler"));
        minf.extend_from_slice(&dinf);
        minf.extend_from_slice(&atom(b"stbl", &stbl));
        let mut mdia = atom(b"mdhd", &mdhd);
        mdia.extend_from_slice(&hdlr(b"mhlr", if video { b"vide" } else { b"soun" }, if video { "VideoHandler" } else { "SoundHandler" }));
        mdia.extend_from_slice(&atom(b"minf", &minf));
        let mut trak = atom(b"tkhd", &tkhd);
        trak.extend_from_slice(&atom(b"mdia", &mdia));
        atom(b"trak", &trak)
    }

    /// Write the audio track (interleaved f32 PCM, trimmed to the video length) and the index.
    pub fn finish(mut self, audio: &[f32], rate: u32, channels: usize) -> Result<()> {
        let n = self.frame_sizes.len() as u32;
        let ch = channels.max(1);
        let want = (n as u64 * rate as u64 / self.fps as u64) as usize;
        let frames_a = (audio.len() / ch).min(want);
        let audio_off = self.pos as u32;
        let mut pcm = Vec::with_capacity(frames_a * ch * 2);
        for s in &audio[..frames_a * ch] {
            pcm.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
        }
        self.f.write_all(&pcm)?;
        self.pos += pcm.len() as u64;

        let ts = 600u32;
        let movie_dur = n * ts / self.fps;
        let mut mvhd = Vec::new();
        u32b(&mut mvhd, 0);
        u32b(&mut mvhd, 0);
        u32b(&mut mvhd, 0);
        u32b(&mut mvhd, ts);
        u32b(&mut mvhd, movie_dur);
        u32b(&mut mvhd, 0x10000);
        u16b(&mut mvhd, 0x0100);
        mvhd.extend_from_slice(&[0; 10]);
        for m in MATRIX {
            u32b(&mut mvhd, m);
        }
        mvhd.extend_from_slice(&[0; 24]);
        u32b(&mut mvhd, 3);

        // --- video sample table
        let mut e = Vec::new();
        e.extend_from_slice(&[0; 6]);
        u16b(&mut e, 1);
        u16b(&mut e, 0);
        u16b(&mut e, 0);
        e.extend_from_slice(b"appl");
        u32b(&mut e, 0);
        u32b(&mut e, 0x200);
        u16b(&mut e, self.w as u16);
        u16b(&mut e, self.h as u16);
        u32b(&mut e, 0x0048_0000);
        u32b(&mut e, 0x0048_0000);
        u32b(&mut e, 0);
        u16b(&mut e, 1);
        let mut name = [0u8; 32];
        name[0] = 10;
        name[1..11].copy_from_slice(b"Photo JPEG");
        e.extend_from_slice(&name);
        u16b(&mut e, 24);
        u16b(&mut e, 0xffff);
        let vstsd = atom(b"jpeg", &e);
        let mut rest = Vec::new();
        let mut stts = Vec::new();
        u32b(&mut stts, 0);
        u32b(&mut stts, 1);
        u32b(&mut stts, n);
        u32b(&mut stts, 1);
        rest.extend_from_slice(&atom(b"stts", &stts));
        let mut stsc = Vec::new();
        u32b(&mut stsc, 0);
        u32b(&mut stsc, 1);
        u32b(&mut stsc, 1);
        u32b(&mut stsc, 1);
        u32b(&mut stsc, 1);
        rest.extend_from_slice(&atom(b"stsc", &stsc));
        let mut stsz = Vec::new();
        u32b(&mut stsz, 0);
        u32b(&mut stsz, 0);
        u32b(&mut stsz, n);
        for s in &self.frame_sizes {
            u32b(&mut stsz, *s);
        }
        rest.extend_from_slice(&atom(b"stsz", &stsz));
        let mut stco = Vec::new();
        u32b(&mut stco, 0);
        u32b(&mut stco, n);
        for o in &self.frame_offsets {
            u32b(&mut stco, *o);
        }
        rest.extend_from_slice(&atom(b"stco", &stco));
        let vtrak = self.trak(1, true, self.fps, n, movie_dur, vstsd, rest);

        // --- audio sample table
        let mut moov = atom(b"mvhd", &mvhd);
        moov.extend_from_slice(&vtrak);
        if frames_a > 0 {
            let mut e = Vec::new();
            e.extend_from_slice(&[0; 6]);
            u16b(&mut e, 1);
            u16b(&mut e, 0);
            u16b(&mut e, 0);
            u32b(&mut e, 0);
            u16b(&mut e, ch as u16);
            u16b(&mut e, 16);
            u16b(&mut e, 0);
            u16b(&mut e, 0);
            u32b(&mut e, rate << 16);
            let astsd = atom(b"sowt", &e);
            let mut rest = Vec::new();
            let mut stts = Vec::new();
            u32b(&mut stts, 0);
            u32b(&mut stts, 1);
            u32b(&mut stts, frames_a as u32);
            u32b(&mut stts, 1);
            rest.extend_from_slice(&atom(b"stts", &stts));
            let mut stsc = Vec::new();
            u32b(&mut stsc, 0);
            u32b(&mut stsc, 1);
            u32b(&mut stsc, 1);
            u32b(&mut stsc, frames_a as u32);
            u32b(&mut stsc, 1);
            rest.extend_from_slice(&atom(b"stsc", &stsc));
            let mut stsz = Vec::new();
            u32b(&mut stsz, 0);
            u32b(&mut stsz, 1);
            u32b(&mut stsz, frames_a as u32);
            rest.extend_from_slice(&atom(b"stsz", &stsz));
            let mut stco = Vec::new();
            u32b(&mut stco, 0);
            u32b(&mut stco, 1);
            u32b(&mut stco, audio_off);
            rest.extend_from_slice(&atom(b"stco", &stco));
            let adur = (frames_a as u64 * ts as u64 / rate as u64) as u32;
            moov.extend_from_slice(&self.trak(2, false, rate, frames_a as u32, adur.min(movie_dur), astsd, rest));
        }
        self.f.write_all(&atom(b"moov", &moov))?;
        let mdat_size = (self.pos - self.mdat_start) as u32;
        self.f.seek(SeekFrom::Start(self.mdat_start))?;
        self.f.write_all(&mdat_size.to_be_bytes())?;
        self.f.flush()?;
        Ok(())
    }
}
