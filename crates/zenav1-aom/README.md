# zenav1-aom

Pure-Rust AV1 codec tested against [libaom v3.15.3](https://aomedia.googlesource.com/aom/+/refs/tags/v3.15.3).
The facade crate (`0.1.0`, first crates.io release) re-exports the DSP
kernels ([`zenav1-aom-dsp`](https://crates.io/crates/zenav1-aom-dsp)) plus the
feature-gated decoder ([`zenav1-aom-decode`](https://crates.io/crates/zenav1-aom-decode))
and encoder ([`zenav1-aom-encode`](https://crates.io/crates/zenav1-aom-encode)) as a
single dependency. `default-features = false, features = ["decode"]` builds a
decode-only stack.

`#![forbid(unsafe_code)]`, MSRV `1.89`. Pure-Rust crates only — no C toolchain,
CMake, or C/NASM build scripts.

Supports resource limits, fallible allocation, and cooperative
cancellation/progress (`DecodeConfig` / `EncodeConfig` with `enough::Stop` and
`how-far::Pulse`), strided planes with monochrome validation (`KeyFramePlanes`),
and optional `zenpixels` 0.6 / `zencodec` 0.2 / `whereat` / `rayon` integration.

Status, the crate map, and the fresh-box test flow are in the
[project README](https://github.com/imazen/zenav1-aom#readme); the C→Rust
auditability map is in [PORTING.md](https://github.com/imazen/zenav1-aom/blob/main/PORTING.md).

## License

Dual-licensed: `AGPL-3.0-only OR LicenseRef-Imazen-Commercial`. See
[LICENSE-AGPL3](https://github.com/imazen/zenav1-aom/blob/main/LICENSE-AGPL3) and
[LICENSE-COMMERCIAL](https://github.com/imazen/zenav1-aom/blob/main/LICENSE-COMMERCIAL).
Derived from upstream libaom (BSD-2-Clause + AOM Patent License 1.0).
