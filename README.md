<p align="center">
  <img src="images/logo-byegen-10.png" alt="ByeGen 1.0" width="560">
</p>

<h3 align="center">One photo + one voice → a talking avatar video. 100 % local, on your Mac.</h3>

<p align="center">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-2ea44f"></a>
  <img alt="Rust" src="https://img.shields.io/badge/Rust-100%25-dea584?logo=rust&logoColor=white">
  <img alt="WebGPU on Metal" src="https://img.shields.io/badge/WebGPU-Metal-1e90ff">
  <img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-M--series-000000?logo=apple&logoColor=white">
  <img alt="Status" src="https://img.shields.io/badge/status-research%20prototype-orange">
</p>

<p align="center">
  <a href="README.fr.md">Lire en français</a>
</p>

<p align="center">
  <img src="images/screenshot.png" alt="ByeGen interface: photo and voice import, live preview, CPU and GPU load, weight streaming" width="900">
</p>

## First result

<p align="center">
  <a href="images/sample-gaussian.mp4"><img src="images/sample-gaussian.gif" alt="First ByeGen result with the Gaussian engine: an avatar speaking and gesturing" width="640"></a>
</p>

<p align="center">
  <em>First video out of the Gaussian engine: 20 seconds at 448 × 256, made from one photo and one voice
  recording, on a MacBook Pro.<br>
  The preview is silent and shortened. <a href="images/sample-gaussian.mp4">Watch the full video with sound.</a></em>
</p>

The head, the hands and the mouth follow the voice. The picture is still soft and the background still
shimmers a little: that is exactly what the next versions need to fix, and where
[your help](#help-wanted) counts.

## What it does

Give ByeGen a portrait and a voice recording. It produces a video in which the person speaks:
lips, head and gestures are driven by the audio.

- **Runs entirely on your machine.** No account, no cloud, no upload of your photo or your voice.
- **Rust only.** All the heavy maths runs on the GPU through **WebGPU (wgpu) on Metal**, with compute
  kernels written in WGSL. No Python, no MLX, no ffmpeg at run time.
- **Fits in 24 GB.** A 13.6-billion-parameter video model, streamed from the SSD layer by layer.
- **Model**: [LongCat-Video-Avatar 1.6](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6)
  by Meituan, in its 4-bit variant
  ([`mlx-community/LongCat-Video-Avatar-1.6-q4`](https://huggingface.co/mlx-community/LongCat-Video-Avatar-1.6-q4)).

> **Status: research prototype.** It works end to end, but it is slow and the mouth is still soft in the
> fast mode. See [Known limits](#known-limits) before you plan anything around it.

## Quick start

You need a Mac with Apple Silicon, [Rust](https://rustup.rs) 1.85 or newer, and 30 GB of free disk space.
There is no prebuilt download yet: you build it from source.

```bash
git clone https://github.com/magictopic45/ByeGen.git
cd ByeGen
./scripts/download_weights.sh      # 27.5 GB into archives/weights/, resumes if interrupted
cargo build --release
./target/release/byegen            # opens the window
```

In the window: **Import photo**, **Import audio**, then **Run**. The video is written to
`~/Movies/ByeGen/` as a QuickTime `.mov`.

The interface is in English by default; the flags under the logo switch to French.

### Without the window

```bash
./target/release/byegen run --image photo.png --audio voice.mp3 --seconds 5 --out archives/out/demo.mov
```

| Option | Purpose | Default |
|---|---|---|
| `--engine` | `gauss` (Gaussian avatar guided by LongCat) or `full` (LongCat alone) | `gauss` |
| `--seconds` | maximum length to generate | the whole audio |
| `--frames` | frames per LongCat segment (29, 49 or 93) | 29 |
| `--area` | pixel area of an output frame | 736 × 416 in `gauss`, 432 × 256 in `full` |
| `--guide-area` | pixel area of the LongCat guide in `gauss` mode | 160 × 96 |
| `--no-focus` | guide the whole frame instead of the subject only | off |
| `--load` | target GPU load in % (leaves headroom for the rest of the Mac) | 75 |
| `--budget` | GB of network blocks kept on the GPU | 11 |
| `--lang` | interface and log language, `fr` for French | English |
| `--seed`, `--prompt` | random seed, scene description | 42, generic prompt |

## Two engines

**`full`: LongCat alone.** The network generates every frame in full. It is the quality reference, and it
is slow: about 10 minutes of compute per second of video at 416 × 272.

**`gauss`: guided Gaussian avatar (default).**

1. A short, tiny probe finds where the picture moves: the subject. The background is never recomputed
   by the network.
2. LongCat generates a very low-resolution "guide" video of the subject only.
3. The photo becomes a persistent avatar made of Gaussians, at full resolution.
4. For every frame, optical flow computed on all CPU cores moves the Gaussians. Shape and motion (mouth,
   hands) come from the guide; the photo only adds its fine detail where it still matches.
5. The GPU projects, culls, sorts and draws the whole avatar in **a single indirect draw call**, with no
   read-back to the CPU.

| Measured on a MacBook Pro M5 Pro, 24 GB | Result |
|---|---|
| `gauss` engine, 5 s of video, 736 × 416 output, 160 × 96 guide | 664 s in total |
| Gaussian rendering alone | 18 to 21 ms per frame |
| `full` engine, 1.16 s of video at 416 × 272 | 681 s |

The saving from subject-only guidance has not been measured end to end yet.

## How a 13.6 B-parameter model fits in 24 GB

1. **Components in sequence.** The text encoder (umT5-XXL, 11 GB), Whisper, the VAE and the DiT are
   loaded one after the other, each released before the next.
2. **Weight streaming** ("layer offloading"). The `.safetensors` files are memory-mapped. Encoders go to
   the GPU layer by layer; DiT blocks stay on the GPU within a budget, the oldest being evicted and
   reloaded from the SSD.
3. **4-bit weights are never unpacked.** `qlinear.wgsl` multiplies directly on the packed nibbles.
4. **Attention in query slices.** No full attention matrix ever sits in memory.
5. **Video in segments.** The first one starts from the photo, the following ones continue the last
   13 frames; each segment is decoded and written as soon as it is ready.

## Checks

```bash
./target/release/byegen selftest                     # every GPU kernel against a CPU reference
./target/release/byegen bench                        # matrix-multiplication throughput
./target/release/byegen vae-test photo.png out.png   # VAE round trip (PSNR)
./target/release/byegen splat --image photo.png      # static Gaussian avatar: fidelity and frame time
```

`BYEGEN_PROFILE=1` prints the time spent per kernel; `BYEGEN_DEBUG=1` prints activation statistics.

## Code map

| File | Contents |
|---|---|
| `src/gpu.rs` | wgpu device, kernel cache, buffer pool, load regulation |
| `src/shaders/*.wgsl` | kernels: 4-bit and bf16 matmul, attention, norms, causal conv3D, Gaussians |
| `src/ops.rs` | typed wrappers around the kernels |
| `src/weights.rs` | memory-mapped safetensors reader |
| `src/dit.rs` | avatar DiT: 48 blocks, 3D RoPE, run-time DMD/OPSD LoRAs, block streaming |
| `src/vae.rs` | causal Wan 2.1 VAE, chunked encode and decode |
| `src/umt5.rs`, `src/audio.rs` | text encoder; audio decoding, mel, Whisper-large-v3 |
| `src/splat.rs`, `src/motion.rs` | Gaussian avatar and GPU rendering; optical flow and tracking |
| `src/pipeline.rs` | both engines end to end, progress events |
| `src/video.rs` | streaming QuickTime writer |
| `src/ui.rs` | egui interface |
| `src/i18n.rs`, `lang/UK.json`, `lang/FR.json` | interface translations |

## Known limits

- In `gauss` mode the mouth moves with the voice but stays soft: it is only a few pixels wide in the guide.
- The Gaussian avatar is still flat: no depth, so no change of viewpoint.
- No voice separation: give it clean speech, without music.
- One speaker only.
- The initial noise differs from MLX's: with the same seed, the video is not identical to the reference
  implementation, and the network has not been compared number for number against it.
- Output is Motion-JPEG; hardware H.265 encoding (VideoToolbox) is still to do.
- Developed and measured on one machine (M5 Pro, 24 GB). Other Macs are untested.

## Help wanted

ByeGen has gone as far as one person and one laptop could take it in a first version. From here, it is a
community project: I am counting on you to carry it further.

Much of this code was written with AI coding assistants, and that is the fastest way to move it forward.
If you have **Claude Fable 5.2** or **Gemini 4 Neon** credits to spare, or simply enjoy this kind of
problem, pick one of these and run with it:

| Area | What would make the difference |
|---|---|
| **Gaussian rendering** | A sharp mouth and teeth, real depth so the avatar is no longer a flat plane, cleaner motion when hands cross the body. |
| **Background** | A clean cut between subject and background, a background that stays perfectly still, and a convincing fill for what the subject uncovers when it moves. |
| **WebGPU and Metal speed on Apple Silicon** | Faster matrix-multiplication, attention and VAE kernels on ARM chips such as the M5 Pro. Today a guide step takes about 11 seconds; every gain here shortens every video. |

How to contribute:

1. Open an issue to say what you are picking up, so two people do not do the same work.
2. Run `./target/release/byegen selftest` before and after your change: every GPU kernel is checked
   against a CPU reference.
3. Send a pull request with the numbers you measured (time per step, frame time, or a before/after video).

Ideas, bug reports and test results on other Macs are just as welcome as code.

## Support the project

ByeGen is free software, built by [Antoine MALLET](https://www.linkedin.com/in/metaversegt/), CEO of ByeGen.
If it is useful to you, you can support its development:

<p>
  <a href="https://paypal.me/idted/10EUR"><img alt="Donate with PayPal" src="https://img.shields.io/badge/Donate-PayPal-0070ba?logo=paypal&logoColor=white&style=for-the-badge"></a>
  <a href="https://www.linkedin.com/in/metaversegt/"><img alt="LinkedIn" src="https://img.shields.io/badge/LinkedIn-Antoine%20MALLET-0a66c2?style=for-the-badge"></a>
</p>

## Licence and credits

Code © 2026 AMB PRODUCTION, released under the [MIT licence](LICENSE).

ByeGen is an independent Rust/WGSL implementation. Its model code follows the architecture and weight
layout of [longcat-avatar-mlx](https://github.com/xocialize/longcat-avatar-mlx) (MIT) and of
[LongCat-Video](https://github.com/meituan-longcat/LongCat-Video) by the Meituan LongCat Team (MIT).
Model weights are not included and remain under their own licences; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
