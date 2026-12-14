# <img src="https://raw.githubusercontent.com/imazen/zenav1-aom/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zenav1-aom

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenav1-aom/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zenav1-aom/actions/workflows/ci.yml)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zenav1-aom-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zenav1-aom-light.svg">
    <img alt="Imazen Support zenav1-aom spec plate" src="https://www.imazen.io/badges/zenav1-aom.svg">
  </picture>
</a>

Pure-Rust, bit-exact reimplementation of [libaom](https://aomedia.googlesource.com/aom)
(the Alliance for Open Media AV1 reference codec), built module-by-module behind
differential harnesses. Every ported kernel is validated against a pinned C libaom
**v3.15.3** oracle (`b141d9c4`), and landed decode/encode paths are held to
byte-exact bitstream gates — the port is measured against the real exported C
functions, not a transcription of them.

`#![forbid(unsafe_code)]` · MSRV `1.89` · runtime SIMD dispatch via [archmage](https://github.com/imazen/archmage) · `libaom v3.15.3`

## Crates

Four published crates. The facade is the one to depend on; the others are its
building blocks, publishable on their own for consumers who want a narrower slice.

| Crate | What it is |
|---|---|
| **`zenav1-aom`** | Thin facade. Re-exports the DSP kernels plus the feature-gated decoder and encoder as one dependency. Start here. |
| **`zenav1-aom-dsp`** | The consolidated DSP + entropy kernels: transform, quant, txb, cdef, restore, intra, loopfilter, dist, inter, convolve, recon, dispatch, and the MSAC range coder — each a module. |
| **`zenav1-aom-decode`** | The AV1 decoder: partition walk, per-leaf mode-info/coeff decode, intra predict, inverse transform, and the post-filter (deblock/CDEF/restoration) frame walk. |
| **`zenav1-aom-encode`** | The AV1 encoder: RD partition/mode/tx search, forward transform + quantize + entropy coding, and bitstream pack. |

Four more crates are dev-only (`publish = false`) and never ship: `zenav1-aom-sys-ref`
(the C-libaom FFI oracle the differential harnesses diff against), `zenav1-aom-bench`
(the Gate-3 port-vs-C performance harness plus the whole-frame stills-parity gates),
`zenav1-aom-dsp-bench` (port-only DSP kernel benchmarks, no C oracle), and
`zenav1-aom-target` (the dependency-injected zensim-quality target search — a
zero-dependency bisection over qindex whose encode/decode/judge cycle is entirely the
caller's closure; its `zq_census` harness is behind the non-default `census` feature,
which is what keeps the zensim judge out of a default workspace build).

### Install

First crates.io release (`0.1.0`), MSRV `1.89`:

```toml
[dependencies]
# decoder + encoder (default)
zenav1-aom = "0.1.0"
```

The encoder is feature-gated, so a size-sensitive or wasm consumer can build a
decode-only stack — the encoder crate is then never compiled:

```toml
[dependencies]
zenav1-aom = { version = "0.1.0", default-features = false, features = ["decode"] }
```

Depending on any published crate pulls in **no C toolchain, CMake, or
C/NASM build scripts** (pure-Rust crates only) — the C libaom oracle is a
dev-dependency of the harnesses only, never a normal dependency of the shipping
crates.

Both `decode::DecodeConfig` and `encode::key_frame::EncodeConfig` expose
resource limits (`with_limits`), fallible pre-flight allocation (`with_alloc`),
and cooperative cancellation/progress (`with_stop` for `enough::Stop` and
`with_pulse` for `how_far::Pulse`).

### Pixel interfaces

Enable the `zenpixels` feature to pass borrowed `PlanarView` frames to the
still and GOOD video encoders and borrow decoded frames as `PlanarView`.
Planar input supports independent row strides, 8-, 10-, and 12-bit mono,
YCbCr 4:4:4, 4:2:2, and 4:2:0, interleaved chroma such as P010, and planar
RGB. The still encoder also accepts packed gray, RGB, and BGR `PixelView`s.

```rust,ignore
use zenav1_aom::encode::{key_frame::KeyFrameConfig, pixels::encode_planar};

let config = KeyFrameConfig::from_planar(&source, 30)?;
let obu = encode_planar(&source, &config)?;
let decoded = zenav1_aom::decode::frame::decode_frame_obus(&obu)?;
let pixels = decoded.planar_view()?;
```

The adapters preserve integer codes, carry AV1 color and chroma siting, and
reject an input whose declared format disagrees with the configured stream.
Use `FrameDecode::cicp()` for the raw H.273 codes. The slice interface remains
available through `KeyFramePlanes::new`, with `with_strides` (`strides()` getter)
for independent row strides; monochrome encodes validate only the active luma
plane.

## Feature support at a glance

Three tables: what the **shipping encoder API** does, what the **decoder** does,
and where **video** stands. "Bit-exact" always means *byte-identical to the
pinned C libaom v3.15.3 oracle on a named gate*, never "looks right".

Read the first column of the stills-encoder table carefully — it is the one
distinction this project has repeatedly had to re-learn. A feature can be
**ported and byte-gated** while not being reachable from
`aom_encode::key_frame::encode_key_frame`, the self-contained entry point
zenavif calls. Those rows are marked *harness-only*: the port has them, proven
against C, but the shipping API exposes no knob for them yet.

### Stills — encoder (ALLINTRA, KEY frame)

| Feature | In `encode_key_frame` | Bit-exact vs libaom | Gate |
|---|:---:|:---:|---|
| ALLINTRA KEY, `--cpu-used` 0–9 | ✅ default | ✅ | `self_contained_key_frame` (427/427) |
| 8 / 10 / 12-bit | ✅ | ✅ | same |
| 4:2:0 / 4:2:2 / 4:4:4 / monochrome | ✅ | ✅ | same |
| Coded-lossless (`cq 0`) | ✅ | ✅ | same (189 cq-0 cells) + 248/248 exact reconstruction |
| Superblock 64 **and** 128 | ✅ | ✅ | same |
| Single tile + multi-tile (mandatory and requested) | ✅ | ✅ | same |
| Loop-restoration search (Wiener / SGR) | ✅ default on | ✅ | `lr_restoration_gate` (8/8) |
| CDEF search | ✅ opt-in | ✅ speeds 0–9 | `encoder_gate_cdef_*` (14/14 at speed 0) + `self_contained_key_frame` (CDEF on across speeds 0–9; `open_divergences_are_pinned` empty) |
| **Palette** (screen content) | ✅ default on | ✅ | `screen_content_tools_byte_match_real_aomenc` (54/54, matched oracle) |
| **IntraBC** (screen content) | ✅ default on | ✅ | same · ⚠️ declined at coded-lossless (documented divergence, pixels unaffected) |
| Quantization matrices (`--enable-qm`) | ✅ `quality.qm` | ✅ | `self_contained_tools` (every range byte-exact) + `qm_encode_witness` |
| `tune=IQ` / `tune=SSIMULACRA2` bundle | ✅ `apply_tune` | ✅ | `self_contained_tools` (`tune_bundles_byte_match_real_aomenc` 84/84 at speeds 0/3; `tune_bundles_at_fast_presets_decode_and_are_pinned` 8/8 at speeds 6/8; `quality_knobs_byte_match_real_aomenc` 75/75) + `encoder_gate_tune_composite_full_e2e` (54/54, CDEF off) |
| Superres, fixed denominator | ✅ `superres_denom` (CDEF/LR off) | ✅ | `self_contained_tools` (18/18) + `encoder_gate_superres_*` |
| `--deltaq-mode` 2 / 3 / 6, `--delta-lf-mode` | ✅ `quality.deltaq_mode` / `delta_lf` | ⚠️ 3 and 6 at speeds 0–3 yes; mode 2 and the nonrd speeds diverge (pinned, KB-53) | `self_contained_tools` + `deltaq_mode*_e2e` |
| Film-grain table inject | ✅ `film_grain` | ✅ | `self_contained_tools` (10/10) + `film_grain_gate` |
| Partition / intra-tool / tx-control disable knobs (C8–C11) | ✅ `tools` | ✅ 46/48 (`--intra-dct-only` at speed 0 pinned) · `cdf_update_mode=0` REFUSED (KB-53) | `self_contained_tools` + `toggles_rd_close` |
| Screen-tools **trial encode** (`av1_determine_sc_tools_with_encoding`) | ❌ | ❌ unported | scoped in [`PARITY.md`](PARITY.md) C3 |
| Inter / video encode | Low-delay GOOD | — | see the video table |

**One thing the 427/427 does not cover, stated because it took a year to
notice:** that gate's oracle is `shim_encode_av1_kf`, which hardcodes
`--enable-palette=0 --enable-intrabc=0`. It is therefore a parity claim against
a *palette-disabled* libaom, and was blind to both screen-content tools by
construction. They have their own gate with a matched oracle. The general
lesson — **check what the oracle was configured with before reading a parity
count as coverage** — is written up in
[`benchmarks/encoder_screen_tools_2026-09-10.md`](benchmarks/encoder_screen_tools_2026-09-10.md).

### Stills — decoder

| Feature | Supported | Bit-exact vs libaom | Gate |
|---|:---:|:---:|---|
| AV1 intra conformance corpus | ✅ | ✅ | `conformance_corpus`, 235 vectors, byte-identity + golden MD5 |
| 8 / 10-bit (corpus) · 12-bit | ✅ | ✅ | corpus · port-generated (`config_permutations_decode`) |
| 4:2:0 (corpus) · 4:2:2 / 4:4:4 / mono | ✅ | ✅ | corpus · port-generated |
| Superblock 128 · multi-tile · superres | ✅ | ✅ | `real_bitstream` family, `superres_diff` |
| Superres × multi-tile columns | ✅ | ✅ | `superres_tiles_diff`, 44 real streams |
| Quantization matrices · segmentation · lossless | ✅ | ✅ | `real_bitstream` family |
| Palette · IntraBC · `disable_cdf_update` | ✅ | ✅ | `real_bitstream`, `svt_interop_decode_gate` (streams from a *third* encoder) |
| Film-grain synthesis | ✅ | ✅ | `film_grain_diff` |
| Resource limits · cancellation · fallible alloc · fuzz | ✅ | n/a | `cancel_latency` (own gate), `fuzz_sweep`, 45k inputs / 0 panics |

**Scope caveat, measured:** the conformance corpus is a deep sweep of *one*
sequence shape — 233/235 are 4:2:0, all 8- or 10-bit, and **zero** carry
superres, multi-tile, QM, segmentation, `reduced_tx_set`, 4:2:2, 4:4:4 or
12-bit. Those axes are held by the port-generated gates above, not by
conformance. Do not read "the conformance corpus passes" as breadth across the
format.

### Video (inter frames)

Both video encoders take a `video::GoodVideoConfig`. It defaults to GOOD
speed 3, 4:2:0, 30 fps, 128×128 superblocks, CDEF and loop restoration.
Use `with_fast_decode(true)` to request the libaom tuning. It takes effect
at speeds 1–3 with a 608–1080 pixel short edge and sharpness other than 3.

`video::LowDelayGoodEncoder` encodes displayed frames with one-pass fixed
quality and one tile. Fast-decode oracle tests cover GOOD speeds 1–3.
Nine- and 42-frame fixtures exercise reference slot reuse, entropy context
inheritance and a golden-frame update. The encoder also lets callers enable
temporal reference vectors, local warped prediction, OBMC and global motion
before the first frame.

`video::LookaheadGoodEncoder` queues one frame and uses TPL to select frame
quantizers and prune temporal motion vectors in two-frame groups at GOOD
speeds 1–3. Call `finish` to emit the last queued frame. The lookahead oracle
covers nine-frame streams with fast-decode enabled and disabled. Use
`set_keyframe_temporal_filter` to include queued future frames in key-frame
filtering.

Use `set_alt_ref_gop` to configure a fixed interval with hidden alternate
references. The encoder buffers a complete group. Call `finish` until it
returns `Ok(None)` to drain the remaining temporal units. An `encode` call
that returns `Ok(None)` has accepted its input. A failed `encode` or `finish`
can be retried after the error is resolved. The libaom oracle
covers byte-exact packets for one- and two-layer groups on a 13-frame static
clip at GOOD speeds 1–3 with fast-decode on and off. A 13-frame 10-bit moving
clip matches at speeds 1–3 with fast-decode, temporal filtering and regular
compound prediction. All 13 temporal units match with CDEF and restoration
enabled at those same speeds. At speed 3, each filter also matches separately,
and both filters enabled match with a two-layer group or 12-bit input.
The filter-enabled 8-bit portrait fixture matches at speeds 1–3. The oracle
also covers five-frame 10-bit clips at 1280×1080 and 1080×1280 across all three
speeds, with CDEF and restoration enabled.

| Feature | Encode | Decode |
|---|:---:|:---:|
| Zero-MV P frame, single superblock | ✅ byte-exact (`inter_e2e_search`) | ✅ |
| `[KEY, P]` across bd 8/10/12 × 4:2:0/4:2:2/4:4:4/mono | ❌ | ✅ 24/24 cells, 48/48 frames (`highbd_inter_decode_envelope`) |
| Animated multi-frame tracks | Low-delay GOOD | ✅ 8/8 tracks, 40/40 shown frames |
| Nonzero-MV motion compensation | ✅ translation in tested fixtures | ✅ bd8 · ❌ **refused by name** above bd8 (routing to the existing `u16` kernels is landing behind the default-off `experimental-video` feature on `feat/experimental-video` — [`docs/HANDOFF-EXPERIMENTAL-VIDEO.md`](docs/HANDOFF-EXPERIMENTAL-VIDEO.md)) |
| Switchable interpolation-filter rate model | ✅ ported | ✅ |
| Local warped motion | Switchable syntax and affine prediction | partial |
| OBMC | Switchable syntax and overlap prediction | partial |
| Global motion | Model selection and single-reference prediction | partial |
| Compound prediction | Compound skip | partial |
| Two-frame GOP and TPL | Shown frames, GOOD speeds 1–3 | n/a |
| Alternate-reference GOP | Fixed interval, unfiltered alternate references | partial |
| Key-frame temporal filtering | Queued future frames | n/a |
| Rate control beyond fixed-Q | ❌ | n/a |

## Status: early development

This is a work in progress, not yet a drop-in libaom replacement. **Scope: this is
an ALLINTRA (still-picture) port.** Inter-frame decode and encode are live tracks,
not finished work. What holds today, measured against the C oracle (state verified
2026-08-03):

- **Decoder — intra is conformance-clean.** Bit-identical to C across the AV1
  intra conformance scope (the CI-wired `xtask/conformance.py --scope intra`, 235
  vectors: byte-identity + golden per-plane MD5), including the aggressive q62/q63
  quantizer range, 128×128 superblocks (230 of 235 vectors) and film-grain
  synthesis (2 of 235). **Read that scope narrowly.** Every vector's frame 0 was
  parsed (`benchmarks/decoder_corpus_feature_tuples_2026-07-30.tsv`) and the corpus
  is a deep sweep of *one* sequence shape: 233/235 4:2:0 plus 2 monochrome, 8-bit
  (169) or 10-bit (66), and **zero** vectors carrying superres, multi-tile,
  quantization matrices, segmentation, `reduced_tx_set`, `disable_cdf_update`,
  `delta_lf_present`, 4:2:2, 4:4:4 or 12-bit. (Until 2026-08-03 this bullet also
  listed superres and multi-tile as part of the conformance scope; the corpus
  contains neither.) Those axes are held by port-generated gates instead —
  `superres_diff`, `real_bitstream` (SB128 + multi-tile), `film_grain_diff`,
  `disable_cdf_update_diff` and `config_permutations_decode`. The 8-bit path runs
  a dedicated `u8`-plane pipeline (byte-identical to the reference, verified in
  both SIMD and `AOM_FORCE_SCALAR` dispatch) for speed. Inter-frame decode is
  progressing byte-exact through a single-reference feature ladder and several
  real frames.
- **Encoder — ALLINTRA byte-matches `aomenc` on the config and key-frame grids.**
  The all-intra (usage=2), KEY-frame path byte-matches real `aomenc` across
  `--cpu-used 0..9` on the `self_contained_key_frame` grid
  (`open_divergences_are_pinned` empty) and on the **21-axis**
  configuration-permutation grid (`crates/aom-bench/tests/all/config_permutations.rs`:
  16 derived + 5 bootstrap-header axes; `--cpu-used 0..9` sweep on a decoded
  `64×64` conformance pattern at CQ32, skipping unreachable levels per speed,
  with both open-cell lists empty since 2026-08-02). On real
  conformance-decoded content it is `30/30` byte-exact at speed 0 and **58/60
  across speeds 1–4** — including partial-superblock (non-64-aligned) frames
  (with two pinned `--cpu-used 3` CQ63 near-ties tracked in
  `encoder_gate_e2e_byte_match.rs`).
  Non-default stills knobs are byte-exact too: QM, CDEF search, loop-restoration
  search, SB128, multi-tile, film grain, lossless (at every speed), 10/12-bit,
  `tune=IQ`/SSIMULACRA2, the deltaq modes and the toggle set ([`PARITY.md`](PARITY.md)
  section A). Still open, each pinned by a self-promoting gate: the two remaining
  real-content cells (both `--cpu-used 3` at cq63; speed 4 is 12/12), two palette
  128² near-ties, IntraBC's inter var-tx **coefficient** arm — the IntraBC-armed
  bitstream itself became conformant on 2026-08-01 — and the measured-but-
  unlocalized divergences tiered in CLAUDE.md's *Coverage queue*. That queue also
  lists the configuration axes nobody has measured yet, which is where every bug
  closed between 2026-07-30 and 08-03 came from. Inter-frame encode is an early
  skeleton.
- **Performance — the bar is ≤1.5× C, and it is not met.** *Decoder:*
  met at the 4K headline cells (≈1.22× at cq20, ≈1.19× at cq40); 2K and small
  frames still exceed it — 1.66–1.9× at 2K, up to ~2.4× on tiny,
  entropy-dominated cells ([`benchmarks/gate3_peak_wall_2026-07-25.md`](benchmarks/gate3_peak_wall_2026-07-25.md)).
  *Encoder:* **1.94× libaom at 1024×1024, cq27, `--cpu-used 3`** — the preset the
  zenavif integration actually ships — down from 10.66× when the encoder was first
  profiled on 2026-08-02, across ~50 byte-identical levers with Gate 2 holding zero
  pinned cells throughout. **Quote that ratio with its cell AND its speed**: the
  ratio is not flat across the speed axis, and a figure taken at `--cpu-used 6` on
  a different box is not comparable. It is a **CPU-time ratio as well as a wall
  one** (both arms measure 99 % CPU) and both arms are **single-threaded by
  construction**, so the comparison excludes libaom's threading, which is a real
  capability this port does not have.

  The remaining gap is **diffuse**: no class is over 26 % of it, and closing every
  named lever completely would recover ~27 % of what the bar needs
  ([`benchmarks/encoder_lever_map_s3_2026-09-10.md`](benchmarks/encoder_lever_map_s3_2026-09-10.md)).
  The route to 1.5× is halving every class gap — breadth, not a list of symbols.

  **Against the backend it would actually replace**, rather than against the bar:
  measured at the same zenavif config on photographic content, this port is
  **~10× faster than zenavif's current default AV1 backend at +3.01 SSIMULACRA2
  and 0.5 % fewer bytes**, and threading the incumbent recovers ~3 % of that at a
  6 % rate cost
  ([`benchmarks/encoder_vs_default_backend_2026-09-10.md`](benchmarks/encoder_vs_default_backend_2026-09-10.md)).
  Both readings are true and they answer different questions.

Every open item is held by a gate that *asserts the divergence is still present*,
so the moment a fix makes a pinned cell byte-match, its gate fails and the cell is
promoted — the suite can't silently drift, and "done" always means measured on the
real C oracle, never asserted by hand.

[`docs/archive/CONTEXT-HANDOFF.md`](docs/archive/CONTEXT-HANDOFF.md) is the current-state entry point;
[`STATUS.md`](STATUS.md) tracks what has landed module-by-module; [`PARITY.md`](PARITY.md)
is the stills-parity ledger; [`PORTING.md`](PORTING.md) maps each Rust module to the
`upstream/` libaom file(s) it ports and to the differential test that gates it;
[`CLAUDE.md`](CLAUDE.md) holds the Known Bugs ledger and the ranked coverage queue;
[`docs/DIFFERENTIAL_PLAYBOOK.md`](docs/DIFFERENTIAL_PLAYBOOK.md) is how work gets
validated here.

## Building and testing (fresh box)

The C libaom oracle lives in-repo as a pinned git submodule at `upstream/`, and the
test build drives it through cargo — there is no manual oracle-build step:

```sh
git clone --recurse-submodules https://github.com/imazen/zenav1-aom.git
cd zenav1-aom
cargo test          # builds the libaom oracle once, then runs the differential suite
```

The first `cargo test` (or `cargo build -p zenav1-aom-sys-ref`) auto-initializes the
`upstream/` submodule if it is empty and builds libaom once via cmake, in the
deterministic single-thread oracle config ([`reference/BUILD_CONFIG.md`](reference/BUILD_CONFIG.md)),
cached forever after on the submodule SHA. It needs **cmake, nasm, and a C compiler**
on `PATH` — if any is missing the build fails loud with the one-line install
(`sudo apt-get install cmake nasm build-essential`), never a cryptic linker error.
After pulling an oracle update into an existing clone, run
`git submodule update --init upstream` before testing.

[`just`](justfile) wraps the flows. **Before pushing anything, run the landing gate:**

```sh
just gate-landing   # ~15 min: upstream-check, fmt-check, clippy -D warnings, deny,
                    # doc-check, ci-yaml-check, nextest in both dispatch modes
                    # (default + AOM_FORCE_SCALAR=1), census, whereat, api-doc-check
```

Every one of those is also a CI job, so the gate is what CI will say. The pieces:
`just clippy` / `just doc-check` / `just deny` / `just fmt-check` (seconds to a
minute each), `just test-next` and `just test-next-scalar` (the two nextest
workspace passes, ~5 min each), `just api-doc-check` (the public-API snapshots in
`docs/public-api/`, regenerated with `just api-doc` whenever a `pub` item changes),
and `just upstream-check` (the C oracle must be the pinned tree; `just
upstream-instrument` / `upstream-pristine` apply and revert the versioned trace sets
in `docs/upstream-instrumentation/`). `just gate-encode` is the fast encoder-only
pre-check while iterating; `just bench-gate3` is the port-vs-C paired benchmark. The
conventions themselves are in [`CONTRIBUTING.md`](CONTRIBUTING.md); the long-form
loops in [`docs/ITERATION_PLAYBOOK.md`](docs/ITERATION_PLAYBOOK.md).

## License & Support
Dual-licensed (`AGPL-3.0-only OR LicenseRef-Imazen-Commercial`): [AGPL-3.0](https://github.com/imazen/zenav1-aom/blob/main/LICENSE-AGPL3) or [commercial](https://github.com/imazen/zenav1-aom/blob/main/LICENSE-COMMERCIAL).

I've maintained and developed open-source image server software — and the 40+
library ecosystem it depends on — full-time since 2011. Fifteen years of
continual maintenance, backwards compatibility, support, and the (very rare)
security patch. That kind of stability requires sustainable funding, and
dual-licensing is how we make it work without venture capital or rug-pulls.
Support sustainable and secure software; swap patch tuesday for patch leap-year.

[Our open-source products](https://www.imazen.io/open-source)

**Your options:**

- **Startup license** — $1 if your company has under $1M revenue and fewer
  than 5 employees. [Get a key →](https://www.imazen.io/pricing)
- **Commercial subscription** — Governed by the Imazen Site-wide Subscription
  License v1.1 or later. Apache 2.0-like terms, no source-sharing requirement.
  Sliding scale by company size.
  [Pricing & 60-day free trial →](https://www.imazen.io/pricing)
- **AGPL v3** — Free and open. Share your source if you distribute.

See [LICENSE-COMMERCIAL](https://github.com/imazen/zenav1-aom/blob/main/LICENSE-COMMERCIAL) for details.

Upstream C code from [libaom](https://aomedia.googlesource.com/aom) is
BSD-2-Clause with the Alliance for Open Media Patent License 1.0 — see
[`upstream-notices/LICENSE`](upstream-notices/LICENSE) and
[`upstream-notices/PATENTS`](upstream-notices/PATENTS) (the inherited upstream
files, also carried in the `upstream/` submodule); those terms continue to cover
the upstream work this port derives from. libaom is battle-tested, carefully
engineered code — this port stands entirely on that foundation.

### Path to MIT

If someone covers Imazen's 2026 AI + server costs, we'll release this port
under MIT — or under the original upstream license (BSD-2-Clause + AOM
Patent License 1.0). Contact support@imazen.io.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · **zenav1-aom** · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
