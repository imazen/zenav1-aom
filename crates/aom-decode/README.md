# zenav1-aom-decode

The AV1 decoder for the pure-Rust, bit-exact
[libaom](https://aomedia.googlesource.com/aom/+/refs/tags/v3.15.3) v3.15.3 port:
the tile reconstruction driver — partition walk, per-leaf mode-info/coeff decode,
intra predict, inverse transform, and the deblock/CDEF/restoration frame walk —
over the [`zenav1-aom-dsp`](https://crates.io/crates/zenav1-aom-dsp) kernels.
Intra decode is bit-identical to C across the AV1 intra conformance scope;
inter-frame decode is in progress. `#![forbid(unsafe_code)]`, MSRV `1.89`, no C
toolchain, CMake, or C/NASM build scripts (pure-Rust crates only).

Configure limits, fallible allocation, and cooperative cancellation/progress via
`DecodeConfig` (`with_limits`, `with_alloc`, `with_stop`, and `how-far::Pulse`
via `with_pulse`). Optional features add `zenpixels` 0.6 zero-copy
`PlanarView` / `cicp()` access and `whereat` source-located `*_at` errors.

Most consumers want the [`zenav1-aom`](https://crates.io/crates/zenav1-aom) facade
(`default-features = false, features = ["decode"]` for a decode-only stack). Status is in
[STATUS.md](https://github.com/imazen/zenav1-aom/blob/main/STATUS.md); the C→Rust
map is in [PORTING.md](https://github.com/imazen/zenav1-aom/blob/main/PORTING.md).

## License

Dual-licensed: `AGPL-3.0-only OR LicenseRef-Imazen-Commercial`. See
[LICENSE-AGPL3](https://github.com/imazen/zenav1-aom/blob/main/LICENSE-AGPL3) and
[LICENSE-COMMERCIAL](https://github.com/imazen/zenav1-aom/blob/main/LICENSE-COMMERCIAL).
Derived from upstream libaom (BSD-2-Clause + AOM Patent License 1.0).
