# Third-party notices

BYEGEN is an independent Rust/WGSL implementation. Its model code follows the
architecture and weight layout of the projects below, all published under the MIT
licence.

## longcat-avatar-mlx

Apple MLX port of LongCat-Video-Avatar, used as the reference for the network
architecture, the 1.6 LoRA schedule and the 4-bit weight layout.
<https://github.com/xocialize/longcat-avatar-mlx>

```
MIT License

Copyright (c) 2026 xocialize / MVS Collective

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

That project is itself adapted from:

- LongCat-Video by the Meituan LongCat Team (MIT): <https://github.com/meituan-longcat/LongCat-Video>
- the Wan VAE module pattern of Blaizzy/mlx-video (MIT): <https://github.com/Blaizzy/mlx-video>

## Model weights

No weights are included in this repository. `scripts/download_weights.sh` fetches
`mlx-community/LongCat-Video-Avatar-1.6-q4` from Hugging Face (tagged MIT). The
bundle contains several upstream models (LongCat DiT and LoRAs, Wan 2.1 VAE, umT5-XXL
text encoder, Whisper-large-v3 audio encoder); check each one's own licence before
any commercial use.

## Rust crates

Dependencies are listed in `Cargo.toml` and `Cargo.lock`, each under its own licence
(mostly MIT or Apache-2.0).
