# zenav1-aom-encode

Pure-Rust AV1 encoding tested against
[libaom v3.15.3](https://aomedia.googlesource.com/aom/+/refs/tags/v3.15.3). The
encoder implements partition, mode and transform search, quantization, entropy
coding and bitstream packing on the
[`zenav1-aom-dsp`](https://crates.io/crates/zenav1-aom-dsp) kernels. The all-intra (usage=2) key-frame path byte-matches `aomenc` across
`--cpu-used 0..9` on the `self_contained_key_frame` grid and on the 21-axis
configuration-permutation grid (decoded 64×64 CQ32 pattern across `--cpu-used
0..9`, skipping unreachable levels per speed, zero pinned divergences), plus
30/30 on real conformance-decoded content at speed 0 and 58/60 across speeds 1–4
in `encoder_gate_e2e_byte_match.rs` (two `--cpu-used 3` CQ63 near-ties pinned). The encoder uses `#![forbid(unsafe_code)]`,
MSRV `1.89`, and builds as pure Rust with no C toolchain, CMake, or C/NASM
build scripts.

`KeyFramePlanes` accepts tightly packed slices (`new`) or independent per-plane
row strides (`with_strides`, inspected via `strides()`), validating only active
planes when encoding monochrome frames. `EncodeConfig` controls resource limits
(`with_limits`), fallible pre-flight allocation (`with_alloc`), and cooperative
cancellation/progress (`with_stop` and `how-far::Pulse` via `with_pulse`).

`video::LowDelayGoodEncoder` and `video::LookaheadGoodEncoder` accept
fixed-format planar frames in display order and emit AV1 temporal units. They
support one-pass fixed quality and a single tile (`LowDelayGoodEncoder` supports
GOOD speeds 0–3; `LookaheadGoodEncoder` supports GOOD speeds 1–3), with
libaom's fast-decode tuning eligibility checks for speed, frame size, and
sharpness.

Enable `zenpixels` for `encode_planar` / `encode_pixels`, or `zencodec` for
native `EncodeParams` resolution on `KeyFrameConfig` and `GoodVideoConfig` plus
`params::StillConfig` (`zencodec::encode::EncoderConfig` for RGB8, BGR8, and
gray8 sRGB views, using zencodec 0.2 and zenpixels 0.6).

Most consumers want the [`zenav1-aom`](https://crates.io/crates/zenav1-aom) facade.
Status is in [STATUS.md](https://github.com/imazen/zenav1-aom/blob/main/STATUS.md)
and the stills-parity ledger [PARITY.md](https://github.com/imazen/zenav1-aom/blob/main/PARITY.md);
the C→Rust map is in [PORTING.md](https://github.com/imazen/zenav1-aom/blob/main/PORTING.md).

## License

Dual-licensed: `AGPL-3.0-only OR LicenseRef-Imazen-Commercial`. See
[LICENSE-AGPL3](https://github.com/imazen/zenav1-aom/blob/main/LICENSE-AGPL3) and
[LICENSE-COMMERCIAL](https://github.com/imazen/zenav1-aom/blob/main/LICENSE-COMMERCIAL).
Derived from upstream libaom (BSD-2-Clause + AOM Patent License 1.0).
