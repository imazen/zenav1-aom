# zenav1-aom-encode

Pure-Rust AV1 encoding tested against libaom v3.15.3. The encoder implements
partition, mode and transform search, quantization, entropy coding and
bitstream packing on the [`zenav1-aom-dsp`](https://crates.io/crates/zenav1-aom-dsp)
kernels. The all-intra (usage=2) key-frame path byte-matches `aomenc` across
`--cpu-used 0..9`. The encoder forbids unsafe code and builds without a C toolchain.

`video::LowDelayGoodEncoder` accepts fixed-format planar frames in display
order and emits one AV1 temporal unit per call. It supports one-pass fixed
quality, a single tile and translational inter prediction at GOOD speeds 0–3.
The fast-decode option follows libaom's eligibility checks for speed, frame
size and sharpness.

Enable the `zencodec` feature for native `EncodeParams` resolution on
`KeyFrameConfig` and `GoodVideoConfig`. `params::StillConfig` implements
`zencodec::encode::EncoderConfig` for RGB8, BGR8 and gray8 sRGB views and
writes raw AV1 OBUs through the same sample path as `pixels::encode_pixels`.
Checked fidelity accepts integer CQ 1–63 and ALLINTRA lossless. For stills,
`DecodeComplexity::Fast` disables loop restoration and `Fastest` also
disables CDEF when those filters are configured. GOOD video uses libaom's
low-complexity tuning for `Fast` when eligible. `Fastest` disables both
filters and also uses that tuning when eligible.
The adapter uses published zencodec 0.2 and zenpixels 0.6.

Most consumers want the [`zenav1-aom`](https://crates.io/crates/zenav1-aom) facade.
Status is in [STATUS.md](https://github.com/imazen/zenav1-aom/blob/main/STATUS.md)
and the stills-parity ledger [PARITY.md](https://github.com/imazen/zenav1-aom/blob/main/PARITY.md);
the C→Rust map is in [PORTING.md](https://github.com/imazen/zenav1-aom/blob/main/PORTING.md).

## License

Dual-licensed: AGPL-3.0-only OR the Imazen commercial license
(`LicenseRef-Imazen-Commercial`). See
[LICENSE-AGPL3](https://github.com/imazen/zenav1-aom/blob/main/LICENSE-AGPL3) and
[LICENSE-COMMERCIAL](https://github.com/imazen/zenav1-aom/blob/main/LICENSE-COMMERCIAL).
Derived from upstream libaom (BSD-2-Clause + AOM Patent License 1.0).
