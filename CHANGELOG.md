# Changelog

## [Unreleased]

### Fixed
- **`KeyFrameMode::Zenaom` rate-aware screen-content trial (`zenav1-aom-encode`):**
  - Accumulate coded tile bytes during `scm_trial_run_pass` (zero extra compute) and require positive rate-compensated PSNR (`psnr_diff - 6.0 * log2(b1 / b0) >= 0.05 dB`) on top of libaom v3.15's PSNR margin in `scm_trial_determine`. Eliminates rate-inflating false flips on flat anti-aliased illustrations while preserving UI/text and small-patch wins. `KeyFrameMode::LibaomExact` is untouched and remains byte-identical to libaom one-pass.

### Added
- **Dependency-injected perceptual RDO (`zenpsy` feature on `zenav1-aom-encode`):**
  - Added `aom_encode::psy_rdo` (`PsyRdoConfig`, `PsyRdoRequest`, `PsyRdoStats`, `PsyReconFormat`, `PsyRdoError`, `EncodedKeyFrameWithPsy`, `encode_key_frame_with_psy`) against `zenpsy-api 0.1.3`.
  - Supports Tier-2 closed-loop spatial per-16x16 `rdmult` and per-superblock `delta_q` steering, and Tier-3 post-filter CDEF and loop-restoration refinement via `PreparePatchSession`, `try_patch`, and `StagedPatchSession` with bit-exact normative AV1 CDEF (luma + chroma) and Wiener/SGR loop-restoration unit predictors.
  - Defaults to `PsyReconFormat::Auto` driven by `Metric::preferred_input_format()` on 8-bit SDR BT.709 color inputs, tags PQ linear light with `DiffuseWhite::BT2408` and BT.2408 luminance scaling, preserves exact CICP primaries via `Primaries::from_cicp`, forwards `EncodeConfig` stop/pulse cancellation into metric evaluations, and reports per-stage CDEF/LR telemetry.
  - Fuses Tier-2 and Tier-3 encodes via `PostFilterCheckpoint`, skipping one of the `iterations + 2` encode passes while producing output bit-identical to an unfused final pass.

## [0.2.0] - 2026-12-14

Public API surface cleanup across all four publishable crates so default
consumer surfaces expose only supported codec APIs without leaking internal
tile/block/DSP/SIMD types.

#### Changed (Breaking)

- **`zenav1-aom`**: Removed the `zenav1-aom-dsp` dependency and `pub use aom_dsp as dsp;`
  re-export; the facade crate now re-exports only `decode` and `encode`.
- **`zenav1-aom-decode`**: Gated internal tile/frame/geometry helpers
  (`KfTileConfig`, `KfTileDecode`, `InterFrameCfg`, `DecodedBlockKf`,
  `FrameContexts`, `MvRefCell`, `RefFrame`, `ReconPlane`, `TileBoundsKf`,
  `TileBytesKf`, low-level `decode_tile_*` / `decode_frame_tiles_*` / geometry /
  CDF helpers, and `frame::{decode_frame_obus_prefilter*, apply_deblock, apply_cdef,
  apply_superres, superres_upscale_planes, apply_restoration, build_lf_inputs}`)
  behind `#[cfg(feature = "__internals")]`.
- **`zenav1-aom-encode`**: Gated crate-root block/transform/quant/distortion/coeff-coding
  helpers (`QuantParams`, `OptimizeInputs`, `XformQuantScratch`, `encode_block_coeffs*`,
  `encode_coding_block_plane`, `read_coding_block_plane`, `txb_rd_cost`,
  `reconstruct_txb`, `BlockContext*`, `TxTypeContext`, etc.) and `key_frame`
  internal helpers (`KeyFrameConfig::film_grain`, `KeyFrameConfig::derive_tiles`,
  `derive_tile_info`, `derive_sequence_header`, `sequence_header_obu`) behind
  `#[cfg(feature = "__internals")]`, removing `aom_dsp` types from the default
  public API.
- **`zenav1-aom-dsp`**: Removed `LD16`, `LD8`, and `LD8_S16` from `LrPixel`'s
  sealed supertrait so no `archmage` or target-specific intrinsic types are
  reachable from `LrPixel` trait bounds.

#### Documentation

- Updated root `README.md` (`0.2.0`, crates table noting `zenav1-aom-dsp` as an
  internal shared-kernel crate, and high-bit-depth nonzero-MV decode status behind
  `experimental-video`) and `zenav1-aom` / `zenav1-aom-dsp` crate READMEs.

## [0.1.0] - 2026-12-14

Initial crates.io release of `zenav1-aom-dsp`, `zenav1-aom-decode`,
`zenav1-aom-encode`, and `zenav1-aom` (`#![forbid(unsafe_code)]`, MSRV `1.89`,
dual-licensed `AGPL-3.0-only OR LicenseRef-Imazen-Commercial`).

The 2026-09-08 → 2026-12-14 cycle: the encoder became a backend zenavif can select
by default, GOOD video encoding and native `zenpixels`/`zencodec`/`how-far`
integrations landed, the C oracle moved to libaom v3.15.3, and all four
publishable crates were hardened and versioned at `0.1.0`. Bit-exactness against
the pinned libaom oracle holds across the `21`-axis configuration-permutation
grid (decoded `64×64` CQ32 test pattern across `--cpu-used 0..9`, skipping
unreachable levels per speed, zero pinned divergences), the
`self_contained_key_frame` grid across `--cpu-used 0..9`, and real
conformance-decoded content (`30/30` byte-exact at speed 0 and `58/60` across
speeds 1–4, with two pinned `--cpu-used 3` CQ63 cases in
`encoder_gate_e2e_byte_match.rs`).

#### Added

- **Strided source planes** (`KeyFramePlanes::with_strides`,
  `KeyFramePlanes::strides()`): independent per-plane row strides in samples
  for still and GOOD video encodes, with active-plane-only validation for
  monochrome inputs.
- **Cooperative progress and cancellation (`how-far` `Pulse`)**:
  `DecodeConfig::with_pulse` and `EncodeConfig::with_pulse` alongside
  `with_stop`, combining both via `how_far::WithStop`, emitting weighted decode
  and encode stage progress, preserving exact `StopReason`s through
  `LatchedPulse`, and exposing `*_pulse` siblings on post-filter and tile/pack
  entries.
- **`zenpixels` 0.6 and `zencodec` 0.2 integration**: `FrameDecode::planar_view`
  and `FrameDecode::cicp`, `encode_planar` / `encode_pixels` (single-slab and
  banded `PlanarView`/`PixelView`), `KeyFrameConfig::from_planar` / `from_pixels`,
  and `params::StillConfig` (`zencodec::encode::EncoderConfig`) plus native AV1
  decode complexity profile resolution on `KeyFrameConfig` and `GoodVideoConfig`.
- **GOOD video encoders (`aom_encode::video`)**: `LowDelayGoodEncoder`,
  `LookaheadGoodEncoder` (two-frame TPL lookahead, key-frame temporal filtering,
  and fixed alt-ref GOP), and `GoodVideoConfig` with libaom fast-decode tuning.
- **MSRV `1.89` and manifest hardening**: `rust-version = "1.89"`, `zenav1-aom`
  feature forwarding (`decode`, `encode`, `avx512`, `zenpixels`, `zencodec`,
  `whereat`, `rayon`, `experimental-video`), sealed `LrPixel` SIMD hooks, and
  tightened `cargo package` exclude lists.

- `border_pad` (`do_border_pad` kernels: `get_visible_dimensions`,
  `set_pixels_to_frame_edge`, `fill_residue_outside_frame`), gated against the real
  `av1_subtract_block` over 5,760 cases (`3829964`). Not reachable from any encode this
  port produces (`encode_key_frame` refuses non-ALLINTRA usage).
- **Tile threading** (`KeyFrameConfig::threads`, default 1; `0` = auto): phase-1
  tile-row bands over `split_at_mut`, no `unsafe`, byte-identical to serial.
  Against a multithreaded libaom `aomenc`: 1.097x at 4 threads, 0.988x at 8.
  Opt-in `rayon` feature runs the workers on a host-shared pool.
- **Runtime diagnostic traces** (`aom_dsp::trace`): `Trace`/`Focus` kinds,
  `install`/`clear`, an output sink, and the `trace_on!`/`trace_focus!`/`trace_out!`
  site macros. The published crates no longer read environment variables on any
  trace path; `install_from_env()` and the default-off `trace-env` feature map the
  documented `AOM_*` names onto the API for harnesses.
- **`KeyFrameMode::{LibaomExact, Zenaom}`** — the first opt-in deviation from
  libaom (the screen-content trial, margin-gated). `LibaomExact` is the default and
  byte-exact.
- Every harness-only RD/tune/tool knob is reachable from `encode_key_frame`
  (tune IQ/SSIMULACRA2, QM, sharpness, chroma delta-q, delta-q modes, delta-lf,
  adaptive CDEF, the C8–C11 coding-tool toggles, film grain, superres), each
  byte-gated against a matched oracle with a decode round-trip.
- `KeyFrameConfig::estimate()` is speed-, chroma- and thread-aware and bounds the
  measured peak on a 22-cell grid with 1.34x..3.21x slack (KB-69).
- Publication hygiene: `readme`/`keywords`/`categories` on the four published
  crates, a `cargo-deny` policy (licences, advisories, no C toolchain on the
  published path), `.git-blame-ignore-revs`, `rustfmt --check` and `cargo deny`
  CI jobs, and the crates.io publishability scan in `apidoc/`.

#### Changed

- Updated the C reference to libaom v3.15.3 and matched its Wiener solver
  and high-bit-depth partition variance arithmetic in the Rust encoder.
- Upgraded `archmage` and `magetypes` dependencies to `0.9.33`.
- **Pinned C oracle: libaom v3.14.1 → v3.15.1** (`44d0a577`, `ef159f4`; shims and pins
  `49bf89e`). `-DENABLE_APPS=1` is now explicit (v3.15 redefined `ENABLE_EXAMPLES`).
  Workspace result against the new oracle: 1552/1562 before any port change, 1562/1562
  after; the record is `docs/LIBAOM_3_15_DELTA.md`. Decoder: no source change
  (`av1/decoder` has no changed files).
- **Public API surface**: `zenav1-aom-encode` exposes `key_frame` (+ config/error
  types) by default — 258 items, down from ~4,300 — with every implementation
  module behind the default-off `__internals` feature; `zenav1-aom-decode` the same
  pattern; every `pub` type on the `key_frame` surface is `#[non_exhaustive]` with
  constructors/builders. `zenav1-aom-dsp` dropped 53 free functions that had no
  caller outside the crate. Snapshots in `docs/public-api/` are enforced by CI.
- **Encode time** at the shipping cell (1024², cq27, `--cpu-used 3`): 1.94x libaom
  → 1.38x single-threaded, via ~60 byte-identical kernel landings (fused i16
  whole-block transforms, u8 lowbd paths, HOG gradient cache, trellis
  monomorphisation, allocation pooling).
- **Peak memory** at 1024² `--cpu-used 0` on noise content: 222 MB → 66.7 MB
  (`origin/main` before the cycle: 54.5 MB); the pack-replay lever keeps only what
  the pack reads (KB-69).
- The C-oracle instrumentation is versioned (`docs/upstream-instrumentation/`) with
  `just upstream-instrument` / `upstream-pristine`; the landing gate refuses a
  dirty oracle, and the oracle build stamp digests the submodule's working tree.
- `just gate-landing` now runs `upstream-check`, `fmt-check`, both nextest dispatch
  modes, the census, whereat and public-API checks; CI runs the workspace suites
  under nextest and triggers on `perf/**`, `fix/**`, `feat/**`, `integrate/**`,
  `maint/**` pushes as well as `main`.
- The whole tree is `rustfmt`-formatted in one commit (listed in
  `.git-blame-ignore-revs`).

#### Fixed

- Clamped `screen_detect` edge reads under superres and skipped monochrome
  chroma lookahead (`a814524e`).
- Fixed Wasm Wiener loop restoration for both low- and high-bit-depth pixel
  types (`ceda455b`), and vectorized high-bit-depth FP quantization in raster
  order (`0866b759`).
- Preserved native AV1 decode profiles across parameter requests (`be683070`) and
  kept trace sinks/AV1 diagnostics usable after unwind (`ff3546dc`).
- `--cpu-used` 8/9 on flat content at high quantizer: libaom v3.15 caps `mi->tx_size` to
  TX_16X16 for a flat block (`source_variance == 0`) at `base_qindex > 150` on the top/left
  frame edge (`137bcff61e`, not tagged `STATS_CHANGED` upstream). Flat 64x64 cq48/cq63
  moved against a v3.15.1 oracle; `nonrd_flat_edge_tx_cap` restores byte-identity
  (`3aba53e`).
- `get_variance_stats` no longer reproduces v3.14.1's row-aliasing scratch stride
  (v3.15 fixed it) and rounds high-bit-depth results by `2 * (bd - 8)`; affects inter
  frames under tune IQ/SSIMULACRA2 only (`3aba53e`).
- Film-grain noise estimation follows v3.15: NaN-failing solve, `y_corr` guard, error
  snap below 1e-6 (`3aba53e`).
- `aom-sys-ref` declared `av1_model_rd_curvfit` with its v3.14.1 five-argument shape;
  harmless by stack-layout luck, now correct (`389bf3f`).
- Zenaom SCM trial adds libaom v3.15's `ratio_is_large_2` win arm, gated against the
  oracle's own two-pass trial.
- KB-53..KB-68: the remaining byte divergences across the tune bundle, QM,
  `--intra-dct-only`, `--deltaq-mode`, CDEF pick/adaptive, the HBD intra-CNN
  window, `tx_type_map` ordering on SB128, coded-lossless IntraBC conformance,
  and real screen content (`screen_512` byte-identical). 549/549 standalone cells
  and 164/164 codec-corpus images are byte-identical.
- KB-69: the peak-memory estimate under-stated the measured peak by up to 3.2x.
- KB-70: the first aarch64 CI runs surfaced ten harness contracts that assumed
  x86 kernels or `_c`'s undefined-behaviour domain; six fixed on principle, the
  five encode-level `_c`-chain tests assert on the forced-scalar ARM leg until NEON
  oracle shims exist.
- A 32-bit x86 build break (an arch-gated module re-export) and three aarch64-only
  scratch examples that broke every x86-64 `--workspace` build.

#### Known limitations

- Inter (video) decode is a bounded envelope: single reference, lowbd sub-pel,
  zero-MV above bd8. Wider inter support lands behind the `experimental-video`
  feature (`docs/HANDOFF-EXPERIMENTAL-VIDEO.md`).
- Video encoding supports `LowDelayGoodEncoder` at GOOD speeds 0–3 and
  `LookaheadGoodEncoder` at GOOD speeds 1–3 with one-pass fixed quality and
  single-tile output.

### Previous entries


#### Fixed (pre-2026-09-08)

- **Four more un-pollable decode windows, and a cancellation bar that no longer
  gates absolute wall time on hardware the project does not choose** (CLAUDE.md
  KB-48). Removed first, all measured at 4096x4096: the reconstruction crop
  (12.1 ms), the film-grain crop tail (18.1 ms) and the bd8 whole-plane widen
  feeding CDEF (11.5 ms) are now polled per 64-row strip / per MiB — the widen
  was NOT removed by routing CDEF through `cdef_frame_u8`, because that entry's
  own record has it at 6.6 % MORE Ir than delegating. Net: `poll_gap_map`'s
  4096x4096 worst un-pollable stretch **21.98 -> 10.0 ms**,
  `cancel_latency_by_size` p90 **16.97 -> 6.8** and max **23.81 -> 10.3**. What
  remains is `TileKf::new`'s O(frame) setup, which is genuine work and not a
  missing poll. Only then were the three arms' bounds made machine-RELATIVE, at
  the `max(BAR_MS, MAX_TRIPWIRE_FRACTION * own cost)` the file already carried
  for one of them — a flat 20 ms was measured failing on this repo's own CI
  runners while the identical code passed locally. Liveness re-verified under
  the new bound: deleting CDEF's poll gives 143.5 ms against a 39.1 ms bound
  (3.7x), deleting film grain's gives 90.2 ms of a 114 ms stage. The arms are
  `#[ignore]`d in the ordinary suite and run as their own gate
  (`just gate-cancel-latency`, plus a CI step), because wall-clock latency is
  not measurable inside a parallel test pool.

- **`encode_key_frame` refused a tile grid real aomenc accepts** (CLAUDE.md
  KB-47). `derive_tiles` required `rows * cols == 1 << (log2_cols +
  log2_rows)`, which is not true of AV1: `av1_set_tile_info` clamps the
  requested log2 to `tile_log2(1, sb_count)` — a CEILING — while
  `av1_calculate_tile_cols`/`_rows` count loop iterations over the superblocks,
  so an axis whose superblock count is not a power of two makes the two
  disagree. Measured at 200x136 SB64 with `--tile-columns=2 --tile-rows=2`:
  `log2 = (2, 2)` but the grid is **4 x 3 = 12 tiles**, not 16. The log2 pair is
  the `context_update_tile_id` field width; the product is the tile count. Found
  by the new refusal census, gated by an end-to-end cell that requires the REAL
  C decoder to accept the port's 12-tile stream and this port's decoder to
  reconstruct the same pixels.

- **`--deltaq-mode` 2 and 3 at `--cpu-used` >= 8 PANICKED rather than encoding**
  (CLAUDE.md KB-46). At ALLINTRA nonrd speeds the frame goes through
  `encode_nonrd_sb`, whose delta-q is `setup_delta_q_nonrd`
  (`encodeframe.c:598`), not `setup_delta_q` (`:697`). That arm models
  `DELTA_Q_VARIANCE_BOOST` and nothing else, so modes 2 and 3 never consult
  their modulation maps, every superblock quantizes against the frame
  `base_qindex`, `cpi->deltaq_used` stays 0 and `encodeframe.c:2450` clears
  `delta_q_present_flag`. The port derived its per-SB map with `setup_delta_q`
  at every speed and so derived a firing flag where real aomenc writes none —
  which the harness caught as a hard assertion. `setup_delta_q_nonrd` is now
  ported (`aom_encode::allintra_vis`) and both replays route through it at
  speed >= 8: **24/24 cells byte-identical where all 24 previously panicked**,
  across modes {2, 3} x `--cpu-used` {8, 9} x cq {12, 32, 48, 55, 60} plus a
  3x2-superblock shape. Gate: `aom-bench/tests/deltaq_nonrd_speed.rs`. Four
  cq-63 cells remain divergent and are pinned with their measured attribution
  (`NONRD_CQ63_OPEN`), the plain no-delta-q control at the same cells asserted
  byte-exact so the pin cannot be mis-read as a general cq-63 nonrd defect.

- **The per-mi DV grid was 12 ms of un-pollable frame setup at 4096x4096**
  (GitHub #17). `vec![DvNbr::default(); mi_rows * mi_cols]` cannot come from
  `calloc` — `std`'s `IsZero` specialisation covers primitives, `[T; N]` and a
  couple of `Option`s, never a user struct — so 1,048,576 cells x 40 bytes were
  written one element at a time, then written again by the per-block fills.
  Measured on that cell: `mi_dv` **12.0-12.8 ms** of a ~14 ms allocation total,
  against **0.003 ms** for the same bytes as `vec![[0i32; 9]; n]`. The grid now
  stores `DvNbrPacked = [i32; DV_NBR_SLOTS]` and converts at the boundary; the
  `DvGrid` trait already returned `DvNbr` by value, so only `MiDvGrid`'s slice
  type moved. Zeroed memory is a legal grid precisely because
  `DvNbr::default()` is all-zero in every field — asserted, not assumed.
  Cancellation exposure at 4096x4096: `poll_gap_map`'s worst un-pollable stretch
  **21.98 -> 12.37 ms** (bar 20), `cancel_latency_by_size` p90 **16.97 -> 8.02**
  and max **23.81 -> 13.62**; the file goes 1 of 3 arms passing to 3 of 3. Byte-
  inert: workspace 1487/1489 default and 1486/1489 scalar-pinned, failures only
  in that file's timing arms under `nextest`. CLAUDE.md KB-45.

- **A cancel could not be observed before the frame state was allocated.**
  `DecodeConfig::with_stop`'s first poll sat at the tile boundary, after
  `TileKf::new`; both tile-decode entries now poll before it, so a caller can
  abandon a large decode without first committing ~20 MB of grids — and the
  parse (0.02 ms) is no longer charged to the same window as the allocation.

### Added

- **Encoder `AllocMode { Fallible, Infallible }`** (CLAUDE.md KB-52) — the last
  of the six zen cross-cutting contracts the encoder lacked. A pre-flight
  `try_reserve_exact` of `estimate()` bytes returns `KeyFrameError::AllocFailed`
  instead of aborting; default `Fallible`. `AllocFailed` is the one variant
  `is_transient()` calls true, so a router does not blacklist a backend over a
  transient memory shortage. Scope stated rather than implied: one block is
  pre-flighted, not every internal allocation. Adding it made the estimate gate
  VACUOUS — the probe reserves exactly `estimate()` bytes and the counting
  allocator saw them, so `peak >= est` held by construction and every slack read
  1.00x; `measure_peak` now runs `Infallible`.

- **A bd8 encode handed 16-bit samples PANICKED with an arithmetic overflow**
  (CLAUDE.md KB-51), found by a new encoder fuzz sweep on its 59th input. The
  planes are `&[u16]` at every bit depth, so nothing in the type stops a caller
  handing a 16-bit source to a `bit_depth: 8` encode — and
  `highbd_variance64_scalar` squares the residual in `i32` (mirroring libaom's
  own `int` multiply), which is defined only while `|diff| <= 2^bd`. Now refused
  by name as `KeyFrameError::SampleRange`, checked beside the existing
  plane-size checks in one short-circuiting `O(pixels)` pass. The kernel was NOT
  widened: it is a byte-exact transcription and changing it would change the
  bitstream.

- **A stable-path ENCODER fuzz sweep** (`aom-encode/tests/encode_fuzz_sweep.rs`),
  the twin of the decoder's. Randomises the two things a caller controls — the
  config and the three plane buffers — and asserts the entry RETURNS rather than
  panics. **90,000 inputs across six seeds, 0 panics**, ~26,600 of them reaching
  a real encode. Non-vacuity is asserted per class (successful encode, config
  refusal, plane size, sample range), because the sweep's first shape had only
  13 of 600 inputs reach the encoder at all.

- **`KeyFrameError` is now machine-readable**: `category()` (`unsupported` /
  `invalid-input` / `limit-exceeded` / `cancelled` — the four decisions a
  backend router actually has to make), `is_transient()`, and a real
  `core::error::Error` impl. The decoder has had `DecodeError::category` since
  the zen hardening work; the encoder had nothing, so every failure reached a
  consumer as one opaque code.

- **Encoder resource limits and a side-effect-free peak-memory estimate**
  (CLAUDE.md KB-50). `EncodeLimits` on `EncodeConfig` (`max_pixels` /
  `max_width` / `max_height` / `max_memory_bytes`, all `Option`, no implicit
  ceiling) refuses by name before allocating; `KeyFrameConfig::estimate()`
  returns an upper bound a router can decide on without encoding. The estimate
  is keyed on `padded_plane_geometry()` and NOT on `width * height`, because
  the planes are superblock-aligned with a 320-sample stride floor: two cells
  with identical pixel counts measure **27.9 B/px (8320x64)** and **107.5 B/px
  (64x8320)**. Model `1 MiB + 64 B per padded luma sample`, fitted to 16
  measured cells (21.5..51.6 B/sample over a 610,974 B floor) and gated in BOTH
  directions against a counting `GlobalAlloc` — never under the measured peak,
  never more than 6x over it, so "upper bound" cannot decay into `u64::MAX`.

- **Cooperative cancellation for the ENCODER** (CLAUDE.md KB-49). The decoder
  has had a stop token since the zen hardening work; the encoder had none, and
  with screen-content tools on its IntraBC DV search runs ~80 s on a single
  1080p screenshot at `--cpu-used 6` with no way to interrupt it. New
  `aom_encode::key_frame::EncodeConfig` (a struct, so limits and an allocation
  mode can follow without another entry point) and
  `encode_key_frame_with(planes, cfg, opts)`; `pack::pack_tile_stop` /
  `pack_tile_lr_stop` are the `_stop` twins the decode side established, so none
  of the 27 existing `pack_tile*` call sites changed. Polled once per SUPERBLOCK
  ROW of each tile's search — the coarsest unit carrying no state a caller can
  observe, since `INTERNAL_COST_UPD_SBROW` already re-derives the cost tables
  there — plus once per tile before the phase-2 repack. Gated on three
  properties: a never-firing token is byte-inert, a firing one returns
  `KeyFrameError::Cancelled`, and it is observed PARTWAY THROUGH (budgets 0, 1
  and half the polls all stop the encode). Scope, stated: the repack is polled
  per tile rather than per row, and no encoder latency record exists yet.

- **A REFUSAL CENSUS for the standalone still-image entry point**
  (`aom-encode/tests/refusal_census.rs`). The ship goal asks for "no panics or
  refusals on inputs a caller can produce" — a claim about a SET, so it needs a
  sweep rather than a spot check. Every chroma format x bit depth x awkward size
  (1x1, 3x7, 17x5, 65x67, 100x60, 129x128), and every enumerated knob across its
  whole documented range (cq 0..63, `--cpu-used` 0..9, SB64/SB128, five tile
  requests, all four CDEF x loop-restoration combinations), is encoded and
  classified Ok / Refused / Panicked. Current reading: **72/72 format cells and
  90/90 knob cells encode, 0 panics**, and the 8 documented refusals are pinned
  by name in BOTH directions — each must refuse, and the support query must
  refuse whatever the encoder refuses. It found KB-47 on its first run.

- **Differential + reachability search for the `(int)double` cast semantics on the
  `--deltaq-mode=3` wiener chain** (`9b337873`). The three casts at
  `allintra_vis.c:209-210`, `:669` and `:678`/`:509` convert unbounded doubles,
  which is undefined behaviour in C (C11 6.3.1.4), so libaom's answer is
  ISA-dependent: x86-64 `cvttsd2si` returns `INT_MIN` for any out-of-range
  magnitude and for NaN, aarch64 `fcvtzs` saturates with NaN -> 0. Rust's `as`
  is the aarch64 rule, so the port is ARM-exact and x86-64-divergent-in-principle;
  were it to fire, the split is the full clamp (measured port qindex 128 vs
  x86-64 libaom 78 at bd12/base_q128), because `AOMMAX(1, .)` turns C's
  `INT_MIN` into 1. **No port behaviour changes** — the three sites had no
  C-oracle differential at all, and now do. A 72-cell search over real encodes
  found zero reachable overflows (closest 24x under the cliff at `bd12 8x8 q255`)
  and asserts that, so it self-promotes if one ever appears. Full entry:
  `docs/LIBAOM_UPSTREAM_NOTES.md` B2; queue pin `DELTAQ_CAST_UB_OPEN`.
- **`aom_dsp::blocksize` — one derivation of the `common_data.h` block/transform
  geometry, and a test pinning every hand-copy to it.**
  `block_size_wide`/`_high`, `mi_size_wide`/`_high`(+`_log2`),
  `tx_size_wide`/`_high`(+`_unit`), `txsize_to_bsize`, `txsize_sqr_map`,
  `txsize_sqr_up_map`, `max_txsize_rect_lookup` and `sub_tx_size_map` were
  transcribed by hand into whichever module needed them, at whichever element
  type was convenient — **56 copies across 12 files** in the shipping crates
  (counted after the fact by grepping the landed agreement blocks; the
  40f9fc4 commit message's "44" was the earlier, narrower audit count), with
  nothing checking that they agreed. The new module states the geometry once as
  the `(width, height)` pairs the enum names spell and derives the rest by each
  table's `common_data.h` definition; eight unit tests pin the pair lists to the
  `enums.h` construction rule and the derived tables to their defining property;
  a `#[cfg(test)] mod geometry_agreement` beside each copy diffs it entry-for-
  entry via the new `aom_dsp::assert_geometry_agrees!`. Liveness proven by
  mutation, both directions (a flipped copy entry and a flipped canonical pair
  each fail loudly). No production code path changed (40f9fc4).
- **`crates/aom-decode/tests/whereat_entries.rs`** — the default-off `whereat`
  feature's `decode_frame_obus_at` / `decode_frames_at` had never been compiled
  by any test, CI job or bench. Now covered (each `_at` entry vs its non-`_at`
  sibling on a real 5-frame stream, both envelopes, and the located error's
  payload + trace) and wired to run as `just test-whereat` plus a CI step on the
  pure-Rust portability job (bea5619).

### Changed

- **The inverse-QM table exists once, not twice.**
  `crates/aom-decode/src/qm_tables.rs` was byte-identical to
  `crates/aom-dsp/src/quant/qm_inv_tables.rs` — 4,301 lines and 100,320 static
  bytes duplicated because the aom-dsp copy is `pub(crate)`. `aom_decode::qm::
  iqmatrix` now delegates to `aom_dsp::quant::iqmatrix`, so encoder recon and
  decoder dequant provably index the same bytes, and the decode side inherits
  the selector that is swept cell-by-cell against the real C `av1_qm_init`
  (ea41be2).
- Six module/crate doc headers that described an earlier codebase were corrected
  against current source: aom-decode's "KEY frame, intra only / no inter path",
  its "intra block copy and quantization matrices off" and "CDEF/restoration
  stay unapplied" bullets; `aom_dsp::entropy::partition`'s "partition CDF
  primitives" (it is the whole mode-info symbol layer, 7.5k lines);
  `aom_dsp::entropy`'s "Daala range coder"; `aom_dsp`'s finished-migration text;
  and `aom_encode`'s "composition layer: av1_xform_quant" for a 46-module
  crate. `aom_dsp::restore::pick` now records that no encoder path calls it
  (d7b68d9, 4ee0677).

### Removed

- Five provably dead symbols (grep-verified zero references):
  `aom_dsp::entropy::partition::{read_partition_node, read_modes_sb}`,
  `aom_encode::partition::PartNodeParams`, and
  `aom_dsp::quant::{av1_quantize_fp_32x32, av1_quantize_fp_64x64}` (name-only
  wrappers over `av1_quantize_fp_no_qmatrix`, which is the C-diffed entry at all
  three log scales) (bea5619).

### Fixed

- Four-column Paeth, smooth and smooth-V predictors avoid wider-block staging while preserving exact output (`bcf2a44b`).

- Smooth-V intra prediction stores full SIMD vectors directly into output rows, improving the measured ARM 16x16/32x32 kernels (`77fc3265`).

- **`--cq-level 0` (coded-lossless) no longer trips `tx_size_to_depth`'s
  `depth <= MAX_TX_DEPTH` assert** (zenavif#45). `key_frame::count_leaf`
  computed C's `txb_split_count` predicate — `mbmi->tx_size !=
  max_txsize_rect_lookup[bsize]`, which C writes as a plain inequality at BOTH
  of its intra increment sites (`partition_search.c:517`, `:555`) — as
  `tx_size_to_depth(..) != 0`. That paraphrase is only valid where the tx-size
  SYMBOL exists, i.e. under `TX_MODE_SELECT` on a non-lossless block, which is
  the arm C guards the walk with (`:508-510`). A coded-lossless frame has
  `tx_mode == ONLY_4X4` (`select_tx_mode`, `rdopt_utils.h:391-393`), so every
  leaf is `TX_4X4` and a `BLOCK_32X32`/`BLOCK_64X64` leaf walks 3 or 4 steps.
  **The emitted bytes are unchanged** — the walk's only effect was the assert;
  measured on nine `--profile release` repro cells before and after. Two
  corrections to the report: the assert is a `debug_assert!` (live in this
  repo's `test-fast` profile, which inherits `release` with
  `debug-assertions = true`), and a genuine `--release` build neither panicked
  nor hung. `tx_size_to_depth` now also refuses an off-chain `(tx_size, bsize)`
  pair rather than spinning at the `sub_tx_size_map[TX_4X4] == TX_4X4`
  fixpoint — a set on which C's own loop does not terminate either, so parity
  is untouched, and C's `debug_assert` is kept verbatim. CLAUDE.md KB-44.
- **`self_contained_key_frame.rs`'s `split_frame_obu` mis-parsed every cq-0
  stream.** It built its reader cfg at a hardcoded cq 32, and
  `read_uncompressed_header` takes `coded_lossless` / `all_lossless` from the
  caller (`header.rs:3138-3159`); every field after `quantization_params` was
  therefore garbage on a coded-lossless stream. Now a probe pass reads
  `base_qindex` (which precedes all the lossless-gated reads) and re-parses
  with the flags the stream implies.

### Added

- **The coded-lossless (`--cq-level 0`) parity axis, in depth.**
  `self_contained_key_frame_byte_matches_real_aomenc` goes **241/241 → 427/427
  cells byte-identical to real aomenc** (measured 2026-09-04 on the merged
  tree): a new **N** arm sweeps cq 0 over {mono, 4:2:0, 4:2:2, 4:4:4} × bd
  {8, 10, 12} × 5 content classes × `--cpu-used` {0, 9} (plus bd8 at {3, 6})
  and a 13-point size ladder from 1×1 to 258×258 — **186 new cells**, taking
  the gate's cq-0 population to **189** (the three pre-existing cq-0 cells are
  `A_cq0_64x64_420_bd8_tex`, `K2_cq0_59x128_420_bd8_tex_s4` and
  `M_128x128_cq0_s0_cdef0_lr0_sb128`). A new
  `coded_lossless_reconstructs_the_source_exactly` asserts the property C
  cannot arbitrate inside the pre-existing `HBD_OPEN` band: **248/248 cells**
  decode — on the real C decoder AND on `aom-decode` — to the encoder's own
  input, exactly, on every plane. Two self-promoting pins
  (`PIN_cq0_bd10_grad`, `PIN_cq0_bd12_tex`) take `open_divergences_are_pinned`
  to **9 pins**, both measured `TilePayloadOnly` and measured to be the SAME
  band at cq 32 — `HBD_OPEN`, not a lossless finding. Measurements:
  `benchmarks/cq0_lossless_axis_2026-09-03.md`.
- **`decode_cells()` now proves its own keep-list is live.** Every label it
  lists must match a `sweep_cells()` cell or the test fails by name. That
  caught a stale one: `H_128x128_420_bd8_cq12_tex_lr1_s6` predated
  `with_postfilter`'s `_cdef{}_lr{}` label suffix, so the two-decoder pixel
  gate had silently been running 24 cells while listing 25. With the label
  corrected and the five cq-0 cells added it runs **30**.


- **Self-contained KEY-frame encode — no C bootstrap anywhere in the path.**
  `aom_encode::key_frame::encode_key_frame(planes, cfg)` returns a complete AV1
  temporal unit (temporal-delimiter OBU + a PORT-AUTHORED sequence-header OBU +
  `OBU_FRAME`). Until now every encoder path in the repo ran real libaom first
  and parsed its headers (`aom-bench`'s `port_encode(bootstrap: &[u8])`) or
  spliced C's sequence-header bytes verbatim (`avif_parity.rs`), and
  `write_sequence_header_obu` had zero call sites in any `crates/*/src`.
  Everything is derived: `seq_level_idx`/`tier` (`set_bitstream_level_tier`,
  new `aom_encode::seq_level`), profile / bit depth / subsampling / the
  reduced-still-picture framing, `base_qindex`, `allow_screen_content_tools`
  (the ported detector now DRIVES the encode instead of being asserted against
  C's header), the tile grid, the loop-filter levels, and the `tx_mode`
  SELECT→LARGEST flip via a new `key_frame::txb_split_count` over the port's own
  winner trees. **186/186 cells byte-identical to real aomenc** across cq 0..63
  (step 5, plus a 1..19 step-2 low-q arm), {mono, 4:2:0, 4:2:2, 4:4:4} × bd
  {8, 10, 12}, 16×16..512×512, 12 crop/partial-SB sizes including 1×1, and 5
  content classes; both the real C decoder and `aom-decode` decode the port's
  own stream to the pixels real aomenc's stream decodes to. All four
  (CDEF, loop-restoration) combinations are covered, and **`--cpu-used` 0..=9**;
  real aomenc's ALLINTRA default (CDEF **off**, restoration **on** —
  `av1_cx_iface.c:3067`) is byte-gated at every speed; multi-tile is covered where
  `av1_get_tile_limits` mandates it; configurations outside the gated envelope
  (non-ALLINTRA usage, an out-of-range `--cpu-used` or `--cq-level`, a chroma
  format that is not 4:2:0 / 4:2:2 / 4:4:4, mismatched plane sizes) are REFUSED
  by name via `KeyFrameError`. Total: **186/186 cells byte-identical**.
  Gate: `aom-encode/tests/self_contained_key_frame.rs` (6 tests, including a
  measured proof that a stream without the sequence header is rejected by the
  real C decoder, and a mutation proof that both the byte gate and the pixel
  gate can go red).

- **`aom_encode::pack::pack_tile_from_trees_lr`** — the phase-2 pack for a frame
  with CDEF **and** loop restoration on (`--enable-cdef=1
  --enable-restoration=1`), which neither predecessor covered (`pack_tile_from_trees` carried
  only the CDEF strength literals, `pack_tile_lr` only the interleaved per-RU
  restoration params). Additive: `pack_tile_from_trees` now delegates to it
  with `lr: None` and is byte-unchanged, and the LR block is the same one
  `pack_tile_lr` writes, at the same point in the walk
  (`write_modes_sb`, bitstream.c:1625-1645). `encode_key_frame` follows C's
  `cdef_restoration_frame` order: deblock → `av1_cdef_search` →
  `av1_cdef_frame` (apply) → `av1_pick_filter_restoration` on the POST-CDEF
  reconstruction. Gated by the 27 post-filter cells of
  `self_contained_key_frame.rs` (9 per combination).

- **`aom_encode::speed_features::lr_search_sf_allintra`** — moved out of
  `aom-bench` so `key_frame::encode_key_frame` can derive the loop-restoration
  search speed features (`aom-encode` cannot depend on `aom-bench`).
  `aom_bench::lr_search_sf_allintra` delegates to it, so every existing caller
  and gate is unchanged.

- **The encode shell handed the pack a past-the-end tile-bound sentinel.**
  `SbEncodeEnv::tile_row_end` / `tile_col_end` were `1 << 16` instead of C's
  `AOMMIN(tile_end, mi_rows/mi_cols)` clamp (`av1_tile_set_row` / `_col`,
  `tile_common.c`), which changes the search's frame-edge decisions on any
  frame whose superblock grid overhangs its mi grid. Found while wiring
  multi-tile (the per-tile loop stamps the real bounds), and bite-proved by
  reverting the clamp: 131×131, 132×64, 132×128, 132×132, 196×64, 196×196,
  260×260 and 261×261 (textured 4:2:0 cq32 speed 0) ALL diverge from real
  aomenc with the sentinel and are ALL byte-identical with the clamp. Four of
  those eight had been pinned in the gate as "RD near-ties"; they were this,
  and they are now the regression lock on the fix.

- **The standalone encode's tile-count derivation missed `set_tile_info`'s
  stricter column minimum.** `encoder.c:386-390` recomputes it with
  `(max_width_sb << k) <= sb_cols`, one more than `av1_get_tile_limits`' own
  `tile_log2` (`<`). They differ by exactly one when `sb_cols` is an exact
  multiple-by-power-of-two of `max_width_sb` — at SB64 that is a frame whose mi
  width rounds to `sb_cols == 64` (4033..4096 px: two tiles) or `== 128`
  (8192 px: four tiles) — so a 4096-wide frame coded ONE tile where real aomenc
  codes two. Bite-proved by weakening the loop back to `<`: 4033×64, 4096×64
  and 8192×64 diverge, 4032×64 / 4097×64 / 4160×64 / 2048×64 do not. All seven
  are now sweep cells.

- **Multi-tile in the standalone encode**, in the form `av1_get_tile_limits`
  MANDATES it (frames wider than `MAX_TILE_WIDTH`, or larger than
  `MAX_TILE_AREA`). Each tile is packed independently with a fresh frame
  context — C's `write_modes` per-tile reset — and assembled through
  `obu_assemble::assemble_multitile_frame_obu_payload_derived`, which fills in
  `context_update_tile_id` and `tile_size_bytes_minus_1` from the real tile
  sizes. Byte-gated at speeds 0..6 on 4160×64, 4224×128, 4160×192 (two tiles)
  and 8320×64 (three tiles).

- **`--cpu-used` 0..=9 in the standalone encode.** Threads the speed through
  every speed-dependent derivation, including two arms the shell had wrong:
  the loop-filter pick method (`LPF_PICK_FROM_FULL_IMAGE` dual at speed 0..3,
  `..._NON_DUAL` at 4/5, the closed-form `LPF_PICK_FROM_Q` at ≥ 6, and no
  search at all at coded-lossless), and `speed_features.c:2753`, which CLEARS
  the sequence header's `enable_restoration` bit at allintra speed ≥ 5
  regardless of `--enable-restoration`.

- **Two x86-64-only SIGSEGVs in the C oracle shims** (`tpl_model_diff` and
  `wedge_from_buf_diff` had never passed on x86-64 since they landed on
  2026-09-01; both aarch64 legs were always green). Same class: libaom x86
  kernels that use ALIGNED `_mm_store_si128` / `_mm256_store_si256` /
  `_mm256_load_si256` and state the precondition in an `assert` that `-DNDEBUG`
  — mandatory here for ABI agreement — compiles away.
  `aom_convolve_copy_avx2`'s `w == 16` arm needs a 16-byte-aligned
  `dst_stride`, `aom_subtract_block_avx2` needs `diff_stride` a multiple of 16
  int16 units, and `shim/tpl_c_shim.c` used `calloc` (16-byte) where libaom
  allocates the same two transform buffers with `aom_memalign(32, …)`. Fixed by
  pinning the oracle (`aom_{,highbd_}convolve_copy`,
  `av1_build_compound_diffwtd_mask{,_highbd}`, and a shim-local `_c`-only
  `av1_subtract_block`) and matching libaom's own allocation — NOT by narrowing
  the tests' padded strides, which are the only cells that catch a port
  substituting the block width for the stride. See CLAUDE.md KB-43.

### Fixed

- **Screen-content detector was handed the CROP instead of the 8-aligned
  `y_width`/`y_height`.** C's
  `estimate_screen_content_antialiasing_aware` reads
  `cpi->unfiltered_source->y_width` / `->y_height`, which for a
  `YV12_BUFFER_CONFIG` are `(dim + 7) & ~7`, not `y_crop_*`. Both readings feed
  the `area` denominator of the two frame decisions and the 16×16 block-loop
  bound, so on a non-8-aligned crop they differ by up to ~3% of area and flip
  borderline frames. Measured on the new bootstrap-free gate: 258×258, 260×260
  and 262×262 (textured 4:2:0 cq 32) coded `allow_screen_content_tools = 1`
  where real aomenc codes 0; with the aligned size all three agree and 258/262
  became byte-identical end to end. Fixed in both callers
  (`aom-encode/src/key_frame.rs`, `aom-bench/src/lib.rs`) and documented on the
  function; the full `aom-bench` suite is unchanged at 197 passed / 0 failed.

- **The C oracle for `aom_{,highbd_}comp_mask_upsampled_pred` reached a
  broken libaom AVX2 tier** — `linux differential (x86-64)` and
  `linux differential (forced-scalar pin)` had been red on
  `inter_pred_enc_diff::highbd_comp_mask_upsampled_pred_matches_c` for ~63
  consecutive CI runs (first red `aa27d8b8`, 2026-08-31, the commit that added
  the test), while both aarch64 legs were green.
  `aom_highbd_comp_mask_pred_avx2`'s `width == 8` path
  (`upstream/aom_dsp/x86/variance_avx2.c:459`) loads the ODD row's mask from
  `mask + 8` — a hardcoded width — while advancing by `mask_stride << 1`, so at
  `mask_stride != width` every odd row blends against the wrong mask bytes
  (exactly the reported rows-0/2/4/6-identical signature). Its SSE2 tier, its
  NEON tier and its own 8-bit twin all use `mask + mask_stride` and agree with
  `_c`; libaom never hits the arm because every production caller and its own
  test pass `mask_stride == width`. The PORT was correct — it transcribes
  `aom_highbd_comp_mask_pred_c` and the forced-scalar leg (which pins only the
  Rust dispatch) failed identically. Fixed by pinning the oracle:
  `shim/reconinter_enc_shim.c` now compiles libaom's own `reconinter_enc.c`
  with `aom_{,highbd_}upsampled_pred` and `aom_{,highbd_}comp_mask_pred`
  rebound to their `_c` tiers (the `shim/cnn_cscalar.c` technique), and
  `shim/comp_pred_shim.c` routes the two comp-mask upsampled entries to those
  copies instead of the archive's RTCD-dispatched ones.

### Changed

- **`zenav1-aom-target` is a workspace member again — the sibling-repo path
  dep is gone.** The Zq target-search crate landed 2026-08-29 with
  `zensim = { path = "../../../zensim/zensim" }`, a path into a SIBLING
  REPOSITORY. Cargo loads every member manifest for any workspace command, so
  as a member it made the whole workspace unresolvable on any checkout lacking
  that sibling — every CI runner — and it was excluded (with a bare
  `[workspace]` table of its own) as a stopgap. Fixed properly: `zensim` is now
  git-pinned to `main` rev `f7051113` (VERIFIED to expose both
  `custom-profiles` and `feature-regime-v2` and all four APIs the census uses;
  the crates.io index confirms **no published zensim through 0.2.7 has either
  feature**, so a registry dep cannot work), and it plus `png` are **optional
  and default-off** behind a new `census` feature that also gates the
  `zq_census` example. The library itself keeps its zero-dependency
  dependency-injection contract, so `cargo check`/`cargo test --workspace`
  compile it and its 4 unit tests without pulling the judge in at all. The
  `exclude` entry, the crate's own `[workspace]` table, and the two
  `crates/aom-target/{target,Cargo.lock}` `.gitignore` lines that existed only
  because it was a separate workspace are all removed. Resolution verified with
  the sibling `zensim` checkout invisible.

- **Third-party lockfile refreshed within the existing requirements**
  (`c8a8dfb`). `Cargo.lock` only — no manifest requirement moved. 16 packages
  advanced: `libc` 0.2.186 → 0.2.189, `thiserror`/`-impl` 2.0.18 → 2.0.20,
  `serde`/`serde_core`/`serde_derive` 1.0.228 → 1.0.229, `serde_json` 1.0.150 →
  1.0.151, `clap` 4.6.2 → 4.6.6 (plus `clap_builder`, `clap_derive` 4.6.1 →
  4.6.4), `bytemuck` 1.25.1 → 1.25.2, `imgref` 1.12.2 → 1.12.3, `either`
  1.16.0 → 1.18.0, `proc-macro2` 1.0.106 → 1.0.107, `quote` 1.0.46 → 1.0.47 and
  `syn` 2.0.118 → 2.0.119. Nothing entered or left the graph. Every zen-family
  package was held byte-identical (`archmage`/`magetypes` 0.9.27, `enough`
  0.4.4, `whereat` 0.1.5, `zensim`, `zenbench`, and the `zenavif-serialize` git
  rev pin). Afterwards `cargo update --dry-run` reports **0 packages behind**,
  so no manifest requirement is blocking anything and no bump is needed.
  Gated on aarch64-apple-darwin with CI's differential command
  (`cargo test --profile test-fast --workspace --no-fail-fast`): **978 passed,
  0 failed, 53 ignored across 281 test binaries**, including the 64
  byte-identical / identical-to-C assertions against the C libaom oracle.
  CI additionally runs the `AOM_FORCE_SCALAR` forced-scalar-pin leg, which was
  not reproduced locally.

### Fixed

- **CI green again after six red runs — three test-side roots, no library change**
  (`c80b40d1`, `cb76cda9`; KB-42). The published crates' encoder is untouched: all
  three roots were in the differential harnesses and the coverage census. (1) 19 of 19
  `PackCfg` construction sites passed the placeholder `search_tx_mode_is_select: false`
  added in `38a92657`, freezing the SEARCH's tx-size cost table at its frame-init
  snapshot and breaking 23 byte/RD gates; now derived from C's `select_tx_mode`.
  (2) `content_family_census`'s IntraBC row was re-pinned (both floors raised) for the
  reachability gain `735a0a6d` legitimately produced. (3) the nonrd-palette decode gate
  bootstrapped with `--tune-content=screen` without declaring it to the port. Run
  `33325340898` is green on all seven legs.

- **`aom-encode/tests/pack_tile_roundtrip.rs` carried a wrong
  `sub_tx_size_map`** — its tail read `0, 0, 1, 1, 2, 2` (that is
  `txsize_sqr_map`) where the correct values are `5, 6, 7, 8, 9, 10`;
  `sub_tx_size_map[TX_4X16]` is `TX_4X8`, not `TX_4X4`. Five other copies in the
  workspace had it right. In the test's `depth_to_tx_size`, a 4:1 block decoding
  depth >= 1 would have taken the wrong tx size, stamped the wrong txfm context
  and read coefficients at the wrong size — a desync inside the test itself,
  silent until a stream contained that case. The helper now calls the production
  tables instead of transcribing them. Found by the duplication audit above.

- `round_power_of_two` had two different bodies under one name:
  `aom-decode/src/superres.rs` and `aom-encode/src/resize.rs` used
  `(v + (1 << (n - 1))) >> n`, which shifts by -1 at `n == 0`, while the other
  four definitions use libaom's total `(v + ((1 << n) >> 1)) >> n`. Not a live
  defect (all five call sites pass the constant `FILTER_BITS`); unified anyway,
  and the C-oracle superres/resize differentials re-run clean (40f9fc4).

- **A `cancel()` on a 4K decode waited up to 115 ms — the whole post-filter
  pipeline was un-pollable.** `DecodeConfig::with_stop` was documented as
  "polled at SB-row / tile / frame boundaries", which was true and also the
  problem: the last SB-row poll of the last tile is followed by deblock, CDEF,
  superres, loop restoration, crop and film grain, none of which took the
  token. Measured first, on real `aomenc` photographic KEY frames with CDEF on
  (`crates/aom-bench/tests/cancel_latency.rs`, 15 cancel points x 7 reps per
  size): worst `cancel()`→return **115.4 ms at 4096x4096** and 6.8 ms at
  1024x1024, against a 20 ms bar; 44-77 of ~100 cancels per size were not
  observed at all and the decode ran to completion. The deterministic poll-gap
  arm localized it exactly — **118.9 ms of a 192 ms decode came after the final
  poll**, decomposing (once stage-boundary polls were added) into deblock 26.9
  ms + CDEF 87.9 ms + crop 1.6 ms. Fixed by polling at every post-filter stage
  boundary *and* inside the three whole-frame stages: new additive
  `loop_filter_frame_stop` / `loop_filter_frame_u8_stop` (per 32-mi strip),
  `cdef_frame_stop` / `cdef_frame_u8_stop` (per 64-px filter-block row) and
  `loop_restoration_filter_frame_stop` (per plane and per unit row) in
  `aom-dsp`; the historical entries delegate with `None` and are unchanged.
  A fourth stage, **film grain, needed timing separately** — the reference
  encoder emits none, so it is invisible to any stream-driven sweep — and came
  in at **73.8 ms at 4096x4096**, 3.7x the bar as one call; it gets
  `add_film_grain_stop` (poll per 32-luma-row grain subblock row). After, on
  the committed record: worst `cancel()`→return **2.744 ms at 4096x4096** and
  0.401 / 0.153 / 0.066 ms at 1024 / 256 / 64, every cancel observed (0 ran to
  completion), worst inter-poll gap 2.065 ms, worst blind window inside film
  grain 1.630 ms. No throughput cost measured (median natural decode 188.2 →
  189.0 ms at 4096, 11.49 → 11.41 at 1024 — noise in both directions; the
  added work is one predictable branch per polled row, 230 of them on a 189 ms
  frame). Byte-identity re-verified 977/977 workspace tests under BOTH default
  and `AOM_FORCE_SCALAR=1` dispatch, including the C-differential film-grain
  gates and the intra conformance corpus. Record:
  `benchmarks/decode_cancel_latency_2026-08-06.{tsv,pollgap.tsv,meta}`.

- **The cancellation gate asserted a quantity the decoder does not control, and
  three CI legs failed for scheduler noise.** `cancel_latency_by_size` gated the
  *maximum* end-to-end `cancel()`→return time, which contains thread wakeup and
  descheduling; on shared 2-vCPU runners that reported `max 23.425 ms > 20 ms`
  with `p50 3.441 / p90 5.647` on the same 77 samples — a median that is fine
  and a tail 7x it, on a box only ~2x slower than the reference host. The bar is
  unchanged and nothing is `#[ignore]`d; what moved is which term of
  `latency = (A) scheduling + (B) wait-for-next-poll + (C) unwind` each
  assertion owns. (B) is gated at the full 20 ms by `poll_gap_map`, now the
  minimum over 3 traced runs (a deschedule can only *add* to a gap, so the
  minimum estimates the decoder's own spacing while a stage that stopped polling
  inflates every run). (C) — the refusing poll → the call returning, both
  instants taken on the worker thread — is measured and gated for the first
  time (1.39 ms p90 at 4096x4096). End-to-end keeps the 20 ms bar at `p90`, plus
  a machine-scaled tripwire on the max (12.5 % of that host's own natural decode,
  where that beats the flat bar): the regression it must catch is 62 % of the
  decode, the noise it must tolerate was 6.1 %. The three timing arms also take a
  process-wide lock, so `cargo test`'s default parallelism no longer runs a
  4096x4096 film-grain pass while another arm times a thread wakeup. Liveness
  verified — deleting one `s.check()?` (the per-filter-block-row poll in
  `cdef_frame_generic`) fails all three gates (poll gap 89.275 ms, p90 66.848 ms,
  max 91.589 ms vs a 24.931 ms tripwire) and restoring it returns them to green.
  Local numbers unmoved: p99/max 2.71-2.74 ms end-to-end at 4096x4096, worst
  inter-poll gap 2.061-2.071 ms, 0.000 ms tail. Record + reasoning:
  `benchmarks/decode_cancel_latency_2026-08-06.meta` (AMENDMENT 2026-08-07).

- **Two decoder panics that libaom treats as corrupt-frame REJECTIONS, plus the
  two `debug_assert`s that hid the same failure in release builds
  (`harden/decoder-panic-surface`).** `av1_ss_size_lookup` has no valid chroma
  plane size for some luma shapes; libaom's `decode_mbmi_block`
  (decodeframe.c:393-401) returns `AOM_CODEC_CORRUPT_FRAME` there. The port
  `assert_ne!`d instead, justified in a comment by "the roundtrip never
  produces them" — a warrant about our own ENCODER, which says nothing about
  what a crafted bitstream can reach, on a decoder that ships into zenavif's
  untrusted AVIF path, where a panic aborts a caller that cannot catch the
  unwind. `decode_block` and
  the chroma txb loop now `mark_corrupt` and unwind (the deeper one also covers
  the sub-8x8 shapes C's `bsize >= BLOCK_8X8` gate exempts but which still
  index `MAX_TXSIZE_RECT_LOOKUP`: `BLOCK_4X8` at 4:2:2 IS chroma-reference at
  odd `mi_col`). Both `max_uv_txsize`s (aom-decode + the aom-dsp loop filter)
  had a `debug_assert_ne!` that vanished in release, leaving an anonymous
  "index out of bounds" — same bounds check, now a named panic with a
  `# Panics` section. Byte-inert on conformant streams: `decode_partition`
  already turns the only reachable (4:2:2) case away a frame up, and a new test
  pins why — of 88 (bsize, ss) combinations, the 16 `BLOCK_INVALID` entries are
  all in the ss=(1,0)/(0,1) columns. Record:
  `benchmarks/decoder_panic_surface_2026-08-06.{md,meta}`.

- **`corrupt frame header (bit-reader error / out-of-range syntax value)` was
  one message and one category for two different failures.** A short file and a
  corrupt file are not the same thing to a consumer, and `DecodeError` already
  distinguishes `Truncated` from `Malformed`. `ReadBitBuffer` gains
  `mark_syntax_error(field)` beside the overread flag; the three film-grain
  point-count rejections name their field; the frame-header site returns
  `Truncated(..)` for an overread and `Malformed("frame header syntax out of
  range: <field>")` otherwise. Measured live, not asserted: 180 of 182 prefixes
  of a decoding seed report `truncated`, and the committed film-grain POC
  reports `malformed` naming `num_y_points`.

### Changed

- **Panic messages that named no value, no bound and no contract, named**
  (`convolve` "bad filter type", lowbd + highbd `lpf_scalar` "bad width", the
  three bare `unreachable!()` in the intra predictors, two bare `assert!` on
  the Wiener restoration-unit width, six bare precondition asserts in
  `cdef_frame`). Message-only — each arm is reached solely to panic.

### Added

- **The whole reference/GOP + fixed-Q rate-control surface is ported — 71 of
  the 112 C functions in `encode_strategy.c` and `ratectrl.c`, with the other
  41 reasoned out per function and ZERO left unaccounted** (`72f6536`,
  `6752cd5`, `b0fba02`, `c075208`, `a6afcec`, `006df29`, `8d6de8c`). New:
  `aom_encode::{ref_gop, frame_source, ratectrl, ratectrl_rate, ratectrl_init,
  ratectrl_update, ratectrl_pick}` plus
  `crates/aom-sys-ref/shim/{refgop_shim.c, ratectrl_shim.c, rcarchive_shim.c,
  rc_state_params.h}` and seven differential harnesses (56 tests, green on
  aarch64 AND x86_64). Covers: which buffer slots a frame refreshes and which
  buffer each named reference points at (`av1_get_ref_frames`,
  `av1_get_refresh_frame_flags`, `av1_configure_buffer_updates` and their
  statics); the minq lookup tables and the boost-interpolated active-quality
  curves; the rate model's search layer (`av1_estimate_bits_at_q`,
  `av1_rc_regulate_q`, both qindex-by-rate searches); RC initialisation
  (`av1_primary_rc_init`, `av1_rc_init`, `av1_rc_update_framerate`); the
  per-frame state advance (`av1_rc_postencode_update`,
  `av1_rc_update_rate_correction_factors`, `update_buffer_level`); and the
  q-and-bounds dispatcher (`av1_rc_pick_q_and_bounds` and the four statics
  under it). Evidence is tier 1 wherever an exported symbol exists — a second
  shim TU, `rcarchive_shim.c`, deliberately does NOT include `ratectrl.c` so
  those names bind to `libaom.a` — and tier 1c through a verbatim compile of
  `ratectrl.c` for the ~20 file-statics, with the 1c-vs-1 gap MEASURED on the
  functions each file actually tests rather than on a proxy. Four functions
  are tier 4 (C is `static` with no exported caller short of
  `av1_encode_strategy`) and are labelled as such in their module docs.
  Three defects were found by the differentials while building it:
  `p_rc->arf_boost_factor` is `float_t` == **float**, not double, so
  `get_active_best_quality`'s boost multiply is single precision;
  `SEQ_LEVELS` is **28**, not 24 (`SEQ_LEVEL_2_0`..`SEQ_LEVEL_8_3`), which
  moved `av1_primary_rc_init`'s `avg_frame_qindex`; and
  `rc_pick_q_and_bounds` reads `gf_group->frame_type[gf_index]`, NOT
  `cm->current_frame.frame_type`, for `frame_type_qdelta`. A fourth finding is
  recorded rather than fixed: `rc_pick_q_and_bounds_no_stats`'s
  `delta_rate[FIXED_GF_INTERVAL]` is sixteen long with only EIGHT
  initialisers, so half of all leaf frames take a rate factor of 0.0.

- **`av1/encoder/rdopt.c`'s decision layer — the inter RD brain — is ported:
  69 of its 105 functions, in eight modules, all gated against libaom**
  (`9163133`, `fc27f88`, `1f71285`, `9e55561`, `e184722`, `2003403`,
  `4f86e6a`). New:
  `aom_encode::rdopt_{mv,skip,model,single_state,obmc,var_rd,gate,sse}` plus
  `crates/aom-sys-ref/shim/rdopt_shim.c` and eight differential harnesses
  (66 tests, green on aarch64 AND x86_64). Covers the ref-MV/DRL layer, the
  mode/reference skip mask and its master gate, the inter-mode RD model, the
  single-reference state table and compound-skip gate, the OBMC target
  (`calc_target_weighted_pred` + both visitors), the variance-based RD
  adjustment, and the NEWMV compound assembly. **None of it is wired into the
  encoder yet** — it is the decision layer the top-level driver will call.
  The 27 functions NOT ported are named individually with a reason in
  `docs/RDOPT_C_COVERAGE_2026-09-01.md`; do not read a re-run of
  `tools/c_surface_inventory.py` as coverage, because every module cites its C
  function by name in a doc comment and the tool matches names.

- **A new oracle technique for file-`static` C: "tier 1c"** (`9163133`).
  `nm -g upstream/build/libaom.a` reports TEN exported symbols for the whole of
  rdopt.c, so none of its decision helpers has an address a differential could
  take. `shim/rdopt_shim.c` therefore compiles libaom's OWN rdopt.c into the
  shim archive — its ten exports renamed out of the way, built with libaom's
  Release flags — and exposes flat wrappers around the statics. The bodies
  under test are libaom's source, not a transcription of it; same technique and
  justification as the pre-existing `shim/cnn_cscalar.c`. The one gap versus
  tier 1 (that it is a SECOND COMPILATION) is closed by measurement:
  `rdopt_mv_diff::rdopt_shim_tu_agrees_with_archive` drives the shim TU's
  `av1_block_error_c` and `av1_get_horver_correlation_full_c` against the
  ARCHIVE's exported symbols and asserts bit equality, so the tier claim fails
  loudly if it ever stops holding.

- **The stable decoder fuzz sweep was green for the wrong reason, and now
  measures its own reach.** Its mutation ops (bit flips, truncation,
  length-field corruption, splices, insert/delete) leave a mostly-valid
  arithmetic stream, so the symbol decoder stays near the states a real encoder
  produced. Two ops added: a HOSTILE TILE PAYLOAD (keep the headers, replace
  the tail with PRNG bytes, so `OdEcDec` walks arbitrary symbol sequences) and
  PAYLOAD EXTENSION (append PRNG bytes so the range decoder keeps reading past
  the real tile end). `probe()` now classifies every input as decoded /
  deep-err / shallow-err, prints the histogram, and FAILS below
  `MIN_DEEP_REACH_PPM` — a no-panic result over inputs the OBU parser rejected
  is not evidence about the decoder. Measured: 47.8 % deep reach, 10.0 % fully
  decoded (50 208 decoded / 188 550 deep / 261 242 shallow of 500 000), floor
  pinned 5x under that. **0 panics** over the runs recorded in the `.md`.

- **Four hostile-input contract tests** (`tests/fuzz_regression.rs`), all
  anti-vacuous: no committed POC may reach `DecodeError::Internal` (that
  variant means decoder bug, so an attacker-reachable one is a defect — 11 POCs
  checked); the 4:2:2 POC must be a typed `malformed` naming the chroma
  condition; the `BLOCK_INVALID` table shape the new guards' reasoning rests on;
  and `max_uv_txsize`'s named panic.

- **`aom-dsp/tests/inv_txfm_decodable_pairs.rs` — the inverse transform's
  `assert!(cfg.valid, ..)` is proven unreachable from a bitstream, exhaustively
  rather than by argument.** `TXFM_TYPE_LS` has holes (only DCT is defined at
  64 points) and the decoder feeds both `tx_type` and `tx_size` straight from
  the stream, so "can a crafted file reach that assert?" is a real question
  about the untrusted surface. The test enumerates every `(tx_size, is_inter,
  reduced)` state the decoder can be in, takes every `tx_type` that state's
  ext-tx set marks decodable, and requires a kernel: **314 decodable selections,
  all with kernels; 111 of the 304 `(tx_size, tx_type)` pairs have no kernel and
  none is selectable.** The 111 make the constraint bite, so this cannot pass
  vacuously — and a table edit that opens a hole now fails here instead of as a
  decoder panic on a crafted file.

- **The high-bit-depth INTER decode envelope is now gated against the live C
  decoder, and GitHub #8 does not reproduce (KB-40).** #8 reported that
  `colors-animated-12bpc-keyframes-0-2-3.avif` frame 1 — an inter frame —
  decodes to different RGBA than rav1d-safe. New gate
  `aom-bench/tests/highbd_inter_decode_envelope.rs` diffs the port's
  `decode_frames` against **`aom_codec_av1_dx` in-process** rather than against
  the md5 goldens committed beside the animated fixtures: **8/8 tracks, 40/40
  shown frames byte-exact**, including that vector's 12-bit 4:2:2 color track
  (frame 1 included) and its 12-bit monochrome alpha track. The sweep arm
  extends `inter_harness_chunk0`'s bd8-4:2:0-only envelope map onto the axes it
  never covered — real `aomenc` `[KEY, P]` clips at bd {8, 10, 12} x {4:2:0,
  4:2:2, 4:4:4, mono} x cq {20, 60}: **24/24 cells, 48/48 frames byte-exact**,
  so 12-bit intra AND 12-bit zero-MV inter are both inside the byte-exact
  envelope. The third arm pins the honest boundary: nonzero-MV inter above bd8
  is **refused** (`sub/nonzero-pel MC above bd8 not yet supported`), 8/8 cells,
  **0 wrong-pixel cells**. Every number identical under `AOM_FORCE_SCALAR=1`.
  The fixture was re-extracted from the live zenavif vector first and compares
  byte-identical, so a stale fixture is ruled out. Record:
  `benchmarks/highbd_inter_decode_envelope_2026-08-06.{md,tsv,meta}`.
  Additive oracle helper `aom_sys_ref::ref_decode_av1_stream_frame_opt` (returns
  `None` on "fewer shown frames" instead of panicking) so C's shown-frame COUNT
  is derived independently of the port's.

- **Four coverage axes swept, three closed byte-exact, and one new unmodelled
  speed-feature arm found (KB-38).** All four were named-but-unmeasured entries
  in the coverage queue. (1) *partial-SB x high bit depth beyond bd10 4:2:0* —
  7 formats (bd10 {mono, 4:4:4, 4:2:2}, bd12 {4:2:0, mono, 4:4:4, 4:2:2}) x
  KB-23's four sizes x `--cpu-used` {0, 7}, **56/56 byte-exact**
  (`s4cov_partial_sb_axis::partial_sb_high_bitdepth_formats_byte_match`).
  (2) *the >=1080p band at every format KB-36 did not sweep* — 4:4:4 / 4:2:2 /
  monochrome / SB128 / cq5 / cq40 / cq63, each at both 1920x1072 and 1920x1080
  at `--cpu-used 6`, **14/14 byte-exact**. (3) *1440..2160 at speed >= 1* —
  1920x1920 + 2560x1600 x `--cpu-used` 1..9, **18/18 byte-exact**. (4) *crops
  straddling `is_4k_or_larger`* — 2154x2160 vs 2160x2160, **2/2 byte-exact in
  35 s** rather than the queue's estimated 25-30 min, because
  `is_4k_or_larger` is speed-unconditional and speed 5 observes it (the
  estimate had costed the arm at the speed it was *found* at). New gate file
  `aom-bench/tests/s4cov_hd_format_axis.rs`; record
  `benchmarks/s4cov_hd_format_2026-08-04.{tsv,meta}` +
  `benchmarks/s4cov_partial_sb_hbd_2026-08-04.{tsv,meta}`. (f99ac44, f085be4)

- **bd12 x the 480/720 crop straddle — the last cheap residual of KB-28's
  format axis.** 474x480 and 714x720 plus their SB-exact controls at their own
  mi-aligned extents, at `--cpu-used` {0, 7}, **8/8 byte-exact** in 53 s
  (`s4cov_crop_format_axis::crop_straddle_bd12_byte_matches_where_interpretable`).

- **KB-38 — `av1_set_speed_features_qindex_dependent`'s
  `is_1080p_or_larger && base_qindex <= 108` sub-block (speed_features.c:2926-2935)
  is now modelled.** It was omitted under a comment claiming the whole block was
  "all inter-only, and the port carries no field for them" — both halves false:
  the port carries all five fields and four are intra-live, including
  `skip_tx_search`, which `search_tx_type` reads directly (tx_search.c:2362).
  The window is three terms wide (`speed == 0` x `min(w,h) >= 1080` x
  `base_qindex <= 108`), so KB-36's >=1080p grid (`--cpu-used` 1..9) and
  KB-19/KB-22's speed-0 2160p cell (cq32 = qindex 128) each missed a different
  term. **The cells it moves are not closed** — porting it took bd8 1920x1080
  cq24 from -536 B to -726 B without closing it, and a twelfth row diverges
  outside its predicate — so the 12-cell map is recorded as a self-promoting
  pin (`speed0_1080p_band_map_is_pinned`), not as a fix. Unit lock:
  `speed_features::tests::qindex_dependent_speed0_1080p_q108_subarm`. (f085be4)
- **`--deltaq-mode` 2/3 (and the `--delta-lf-mode=1` that rides on them) now
  encode on MULTI-TILE frames — the last T1 refusal reachable by flags (the one
  remaining is blocked on producing an input no encoder emits).** The harness
  refused the combination outright (*"multi-tile x per-SB delta-q is unmodelled
  … — see KB-31"*), and the queue's recorded fix was backwards: C re-seeds
  `xd->current_base_qindex` from the frame `base_qindex` at the top of **every
  tile**, on all three sides (`encode_sb_row`, encodeframe.c:1232-1239;
  `write_modes`, bitstream.c:1745-1751; `decodeframe.c:2948`/`:3023`), so
  `pack_tile`'s per-tile restart was already right and the harness's own
  frame-raster replays — which DERIVE `delta_q_present` and the per-SB delta-lf
  rather than reading them off the bootstrap — were not. One root, replaced by a
  tile-ordered `replay_sb_qindex_tile_order`. Also corrects the queue's
  reachability note: `AV1E_SET_TILE_COLUMNS`/`_ROWS` reach the axis at ANY frame
  size, no 4033 px needed. New gate
  `aom-bench/tests/kb31_deltaq_multitile.rs`: 53 byte-identical cells (the
  size-forced 4096x64 split with both a single-tile and a deltaq-0 control; the
  {1x1, 2x1, 1x2, 2x2} grid matrix x {deltaq 0, 3, 2}; the same grids with
  `--delta-lf-mode=1`) plus 6 port-decoder round-trips and an `--ignored`
  9.55 MP area-forced ROW split. **Honest bound:** no byte-level bite was found
  for the reordering — the pre-fix replay still passes all 53 cells — so this is
  a C-fidelity alignment plus the removal of a refusal, not a demonstrated byte
  fix; the bite is at unit level
  (`replay_resets_the_running_base_at_every_tile`). Two residuals recorded:
  delta-q diverges at `--cpu-used >= 1` **single-tile too** on some content
  (`DELTAQ_SPEED_OPEN`, T4), and asserts at `--cpu-used >= 8` (T2). See KB-39.

- **Lossless (`--cq-level 0`) now encodes byte-identically at every
  `--cpu-used` 0..9 — the last T1 refusal on a default-reachable configuration.**
  Two independent roots. (1) The e2e harness (`aom-bench`) parsed the frame
  header once with `coded_lossless = false` and refused qindex 0 outright, so
  KB-5's 2026-07-16 parity rested entirely on drivers that hardcode
  `speed = 0`; it now mirrors the decoder's two-pass `coded_lossless` probe and
  models `is_loopfilter_used` (encoder.h:4419). (2) The nonrd estimate arm's two
  TX_4X4 `block_yrd` arms were `unimplemented!()` — they are the CODED-LOSSLESS
  arms, because `select_tx_mode` returns `ONLY_4X4` there (rdopt_utils.h:392),
  which `nonrd_leaf_tx_size` had modelled as a constant TX_64X64. Ported from
  `nonrd_opt.c:246-263`: `aom_fdct4x4_lp` + `av1_quantize_lp` (lowbd),
  `aom_fdct4x4` + `av1_quantize_fp` (hbd), both over the normal
  `av1_scan_orders[TX_4X4][DCT_DCT]` pair. **`aom_fdct4x4` turns out to be
  ISA-conditional** — both SIMD tiers are int16-only where `_c` uses
  `tran_high_t`, invisible at a 9-bit residual and real at bd10/bd12 (new
  `docs/LIBAOM_UPSTREAM_NOTES.md` **A6**) — so the hbd arm models the dispatched
  kernel; substituting `_c` diverges 4 of 8 hbd cells. New gates:
  `aom-bench/tests/kb5_lossless_speed_axis.rs` (52 lossless cells, 0 divergences,
  + 10 cq1 controls, with estimate-arm reach asserted) and `aom_fdct4x4{,_lp}` locks against the real
  exported C symbols in both `nonrd_block_yrd_{lp,hbd}_diff.rs`.

- **A committed content census, and a third `winperf` content fitted to what it
  measures
  ([`benchmarks/winperf_content_census_2026-08-03.md`](benchmarks/winperf_content_census_2026-08-03.md)).**
  `winperf`'s two synthetic sources were fitted on *allocator call count* and
  were then quoted for a lever inside the directional intra predictors, where
  `detail` reaches `z1` six times in a whole 1 MP frame — so the Windows band
  was reading a structural zero. `aom_dsp::census` (new, behind a **default-off**
  `census` feature, so timing builds carry no counter) plus
  `crates/aom-bench/examples/content_census.rs` report intra mode family x
  transform size, forward transform type x size, and coded leaf size for any
  content against a reference. `examples/content_fit.rs` used that to fit a new
  `winperf::Content::Photo` over 467 candidates on a pre-declared objective:
  intra-class L1 to the study photograph falls from **47.4 pp** (`detail`) to
  **5.7 pp**, and directional predicted pixels from **0.15 %** to **17.9 %**
  (reference 20.8 %). It does **not** replace `detail` — its allocator traffic
  is 73 % of the reference where `detail`'s is 95 % — so
  `.github/workflows/winperf.yml` gains a `contents` input instead of a fixed
  pair, and `scripts/winperf_prepost_stats.py` (new) reads a `prepost` band with
  the identical copies on each side pooled. With the new content the KB-PERF-4
  lever resolves on `windows-11-arm` at **−0.50 pp against a `detail` control**,
  matching Darwin's −0.49 pp on the same binaries; `windows-latest` x86-64 stays
  unresolvable and now has a measured floor (MDE 0.50-0.86 % at n=24) saying
  why. No coded byte moves; gates 968/968 green.
- **The encoder has been profiled for the first time
  ([`benchmarks/encoder_hotspot_profile_2026-08-02.md`](benchmarks/encoder_hotspot_profile_2026-08-02.md)).**
  Every prior profiling artifact in `benchmarks/` was decode-side. The 10.8x
  matched-preset gap to libaom that `xbench_2026-08-01.md` measured reproduces at
  **10.72x** (9 interleaved invocations per arm, 2.88 % / 5.06 % control spread)
  and is **concentrated, not diffuse**: `cnn_partition::cnn::cnn_predict` is
  74.7 % of the port's whole encode and **81.5 % of the entire gap**, because the
  port recomputes the intra-mode CNN at every 64/32/16/8 node (2558 runs/frame)
  where libaom computes it once per 64x64 and caches (256). Take it out and the
  port is ~3x libaom — confirmed at `cpu-used` 7/8 where the CNN never runs
  (2.69x / 3.45x measured). Ranked levers, per-stage port-vs-libaom absolute-ms
  alignment, an exact allocation census (870 167 allocator calls / 559.7 MB per
  1 MP encode) and a size/speed/quantizer breadth sweep are in the writeup;
  durable summary in `CLAUDE.md` **KB-PERF-1**. Nothing was optimized — this is
  measurement only. New reusable harness: `scripts/eprof_{control,sample,breadth}.sh`,
  `scripts/eprof_{rollup,align,callers}.py`, and
  `crates/aom-bench/examples/eprof_{alloc,cnn_bench}.rs`.

### Changed

- **All files inherited from upstream libaom now live in a subfolder or the
  submodule.** The upstream `LICENSE` (BSD-2-Clause) and `PATENTS` (AOM Patent
  License 1.0) moved from the repo root into
  [`upstream-notices/`](upstream-notices/) (byte-identical to the copies in the
  `upstream/` submodule; a `README` there records provenance). The full libaom C
  tree remains the pinned `upstream/` submodule; the gitignored working copy at
  `reference/libaom/` is untracked. No inherited C source is tracked outside a
  subfolder — the only tracked `.c` files are our own FFI oracle shims under
  `crates/aom-sys-ref/shim/`.

### Fixed

- **The differential oracle raced on libaom's lazy tables, which is what
  SIGSEGV'd `interintra_diff` on the aarch64 runner.** It was recorded as an
  unowned "runner flake"; it was a data race, and it predated every commit that
  was bisected for it. The oracle is built `CONFIG_MULTITHREAD=0`, which selects
  libaom's no-synchronisation `aom_once` (`upstream/aom_ports/aom_once.h:70-80`),
  and `av1_init_wedge_masks` publishes through a table it first `memset`s to
  zero — so a second libtest thread re-NULLs entries the first already published
  and the shim `memcpy`s from NULL. `aom_sys_ref::ref_init` now forces all seven
  of libaom's `aom_once`-guarded initialisers under one Rust `Once`, and the
  nine wrappers that run a real encoder (`av1_initialize_enc` calls six of the
  seven, unguarded) funnel through it. MEASURED on Apple Silicon: 16/400 (4.0%)
  SIGSEGV before, **0/1000 after**; the isolating gate
  `crates/aom-sys-ref/tests/wedge_init_race.rs` went 133/200 (66.5%) → 0/300.
  `shim_ii_wedge_mask` also returns `-1` on a NULL table so any future
  regression panics with a name instead of faulting — with the funnel removed
  but the guard in place, 121/200 and 17/300 failures were **all** named panics
  and none were signal 11. No coded byte moves. `docs/DIFFERENTIAL_PLAYBOOK.md`
  §11 + `docs/LIBAOM_UPSTREAM_NOTES.md` C7.
- **Encoder: `--cpu-used 9` refused to encode ordinary images — the nonrd
  estimate arm could not code a NON-SQUARE leaf (KB-34).** Since KB-32,
  `nonrd_pickmode::nonrd_leaf_tx_size` panicked with a named HANDOFF whenever
  `set_vt_partitioning` stamped a rect leaf, because `max_txsize_lookup` gives
  the square tx of the block's SHORT side and
  `av1_foreach_transformed_block_in_plane` then visits more than one txb. The
  refusal carried a measured claim that only a 12000x9000 frame reached it; a
  2,012-cell sweep found **609 reaching cells and the smallest at 100x100**. The
  predictor is not size or quality but whether the frame has a **partial
  superblock**: 68.9 % of partial-SB rows reach it against 1.7 % of SB-exact
  ones, so 1920x1080, 1280x720 and essentially any non-multiple-of-64 crop are in
  the reaching class. `av1_nonrd_pick_intra_mode` now runs C's real per-txb walk
  (per-txb predict into the recon plane before the next txb reads it, the
  TXB-sized `av1_block_yrd` clamp against the LEAF's `mb_to_*_edge`, and C's
  assign-don't-AND `skippable`), and the frame-edge single-strip rect
  constructor one line behind it got KB-25's poisoned-slot fix. Byte-identical on
  every newly-encodable cell measured, including the encoder profile's
  1024x1024 cq44 cpu-used 9 photograph and **issue #6's 12000x9000 108 MP frame
  (11,520,317 B, delta 0)**, which had been the refusal's own example.
  `kb28_crop_dims::vbp_band_crop_dims_byte_match` goes 28/30 → **30/30**. New
  gate `crates/aom-bench/tests/kb34_nonsquare_nonrd_leaf.rs`; sweep and
  per-root bite proof in `benchmarks/nonsquare_leaf_reach_2026-08-02.{tsv,meta}`
  and `..._bite_2026-08-02.tsv`.

- **Encoder: the nonrd (`--cpu-used` 8/9) estimate arm computed its Hadamard
  coefficients TRANSPOSED (KB-12).** `aom_hadamard_lp_8x8_c` ends with a
  transpose the SIMD tiers get for free (`aom_dsp/avg.c:232-236`, *"Extra
  transpose to match SSE2 behavior"*); the port wrote its intermediate buffer
  straight out, so `hadamard_lp_8x8` produced libaom's output transposed and
  `hadamard_lp_16x16` its per-64-quadrant transpose. Every order-invariant
  consumer — `aom_satd_lp`, `av1_block_error_lp`, the `eob == 0` skippable flag
  — was blind to it, so rate, distortion and skippability were correct and only
  the `eob` drifted, through `eob_cost += get_msb(eob + 1)`. That is why it read
  as a "leaf-mode near-tie" from 2026-07-17: it flipped occasional winners in
  `av1_nonrd_pick_intra_mode`'s four-mode loop and did nothing else. Closes the
  four pinned speed-8 `diag` cells (`encoder_gate_speed8_textured_allintra`
  60/64 → **64/64**), KB-32's entire surviving residual (the cpu8 size ladder
  512²–2048² and the 2176² cpu9 cell, all promoted from shape/bound pins to hard
  byte gates), KB-28's speed-8/9 rows (`vbp_band_crop_dims_byte_match` 18 open →
  0), and both `config_permutations` pin lists
  (`SPEED_OPEN_SINGLETONS` / `SPEED_OPEN_COMBINATIONS` are now **empty at every
  speed 0..9**). `_c` and `_neon` agree bit-for-bit over the reachable 9-bit
  residual domain, so nothing here is ISA-conditional (contrast
  `aom_hadamard_16x16`, KB-20 root #4). New gate:
  `crates/aom-encode/tests/nonrd_block_yrd_lp_diff.rs` — the lowbd twin of the
  hbd differential, locking all five estimate kernels and the `block_yrd_lowbd`
  walk against the exported C symbols. Its absence was the root's root.

- **Encoder: every frame with `min(w,h) >= 480` diverged from real aomenc at
  `--cpu-used >= 4` (KB-26).** The speed≥4 winner-mode two-pass in
  `partition_pick` derived its MODE_EVAL / WINNER_MODE_EVAL transform policies
  from a fresh `SpeedFeatures::set_allintra`, which is framesize-blind by design,
  so the framesize-derived `tx_type_search.prune_tx_type_using_stats`
  (`is_480p_or_larger`, `speed_features.c:261/299`) arrived as 0 for the whole
  luma tx search — while speeds 0..3, which use the caller's resolved policy
  directly, kept it. Fixed by `TxTypeSearchPolicy::carry_frame_level_tx_sf`,
  which carries the frame-level stage-independent tx-search inputs across the
  stage derivation. `s4cov_hd_speed_axis` goes 15/28 → 26/28 byte-exact (the two
  remaining are KB-28's speed-7 refusal) and the 256..640 `--cpu-used=4` size
  ladder goes 4/7 → 7/7. Record:
  `benchmarks/kb26_large_frame_speed4_2026-08-01.tsv`.

- **Test harness: the KB-13 real-content speed≥1 gate mis-reported partial-SB
  frames (196×196) as encoder divergences / "invalid streams".** The harness
  (`attempt_case_content_uv_sep`) walked `floor(mi/16)` superblocks over an
  unpadded `h+4`-row source, silently dropping the partial edge SB (196px = 50
  mi = 3.0625 SBs) and coding a short tile the real C decoder rejects. Given the
  KB-6 `run_case` partial-SB setup — `ceil(mi/16)` SBs over an SB-aligned,
  border-extended source (matching C's `aom_extend_frame_borders`) — the 196²
  cq63 cells byte-match real aomenc (4/12 promoted; the whole gate 41/60 → 45/60)
  and the rest are ordinary valid-stream near-ties. The port **encoder** was
  correct throughout (KB-6 speed-0 30/30); this was a harness-only bug.

- **Encoder intrabc (screen content): DV search + var-tx cost now match libaom to
  the unit at the KB-15 witness leaf mi(40,28)** — three independent roots, each
  localized by a byte-inert instrumented sibling-C dump (0cd64bf):
  1. the DV-search `error_per_bit` used the frame rdmult instead of the per-block
     `x->rdmult` (per-SB `intra_sb_rdmult_modifier` fold) — now
     `av1_set_error_per_bit(env.rdmult)`;
  2. the intrabc pixel search modelled NSTEP (12-point tangent stages) where
     libaom uses NSTEP_8PT (16 stages, 8-point, `tan=radius`) — the diamond is now
     parameterized by an `eight_pt` flag, intrabc passing NSTEP_8PT;
  3. the intrabc var-tx `txfm_partition_cost` was a frame constant instead of the
     per-SB (INTERNAL_COST_UPD_SB) value from the adapting `txfm_partition` CDF —
     `txfm_partition_costs` added to `RealCosts`/`SbEncodeEnv`.
  The port now finds C's exact `dv=(-816,-888)` and flips mi(40,28) to
  PARTITION_VERT matching C. Intrabc-only / per-SB-additive: intra envelope
  byte-inert (aom-encode+aom-bench 340/340). The witness stays PINNED (first-diff
  floor 1120) — the remaining byte-1120 divergence is a separate PACK-side residual.

### QUEUED BREAKING CHANGES

- **`zenav1-aom-decode`: `KfTileDecode.recon/recon_u/recon_v` are now
  `ReconPlane { LowBd(Vec<u8>), HighBd(Vec<u16>) }` instead of `Vec<u16>`**
  (bd8 frames store `u8` planes; `ReconPlane::to_u16()`/`px()` widen
  bit-exactly). `FrameDecode` and `RefFrame` stay `u16` — only consumers
  reading the pre-filter tile planes directly must migrate. (5336e65)

- **`zenav1-aom-decode` public entry points now return `Result<_, DecodeError>`
  instead of `Result<_, String>`.** `decode_frame_obus` / `decode_frames` (and
  the parse helpers) carry a structured, category-bearing `DecodeError` enum
  (implements `core::error::Error`; `pub use` of `DecodeError` + `LimitKind`).
  Consumers matching on the old `String` error must migrate to the enum. (c43440b)

### Added

- **bd8 decode: i16-lane inverse-transform ROW pass** — the five audited DCT
  kernels (idct4/8/16/32/64) run the row pass on `i16x16` lanes for every bd8
  transform with `row_n % 16 == 0`, byte-identical to the scalar port (same
  audited-domain design as the Phase-C columns; iadst/identity + short rows
  stay i32 by audit/design). Measured: narrowed row subset −45.4% Ir, whole
  4K decode −1.26% (cq20) / −1.71% (cq40); see
  `benchmarks/bd8_i16_rows_2026-07-23.md`. Validated 418/418 in default AND
  `AOM_FORCE_SCALAR` dispatch before landing. (9f49ebc)
- **CDEF `cdef_find_dir` per-row slice-add restructure** — the per-pixel
  8-direction scattered adds regrouped into per-row contiguous slice adds
  (byte-identical: wrapping adds commute; gated by the real-C
  `cdef_find_dir_matches_c` differential). Measured: 1570 → 442 Ir/call
  (−71.8%), q32 whole-decode 2.067× → 2.032×; see
  `benchmarks/gate3_filters_2026-07-22.md` fix 3. (ea61406)
- **Gate-3 decode wall baseline committed** — 4K stills decode ≈1.22× C (cq20)
  / ≈1.19× (cq40) after the full bd8 peak-perf series; the ≤1.5× acceptance
  bar is met at the 4K headline cells (2K/small cells 1.66–2.4×, levers
  ranked). Two agreeing runs + measurement caveats:
  `benchmarks/gate3_peak_wall_2026-07-25.{md,meta}`.
- **`zenav1-aom-dsp-bench`** — a seventh workspace member (`publish = false`):
  port-only DSP kernel benchmarks that time the port's own dispatch entry points
  with **no** libaom C-oracle dependency, so they run on every target including
  ones where the oracle cannot be built. (4b92e2b; changelog entry added
  2026-08-03 — the crate had landed with no record here, which is why
  `docs/ARCHITECTURE.md` still said "Six packages".)
- **`docs/archive/CONTEXT-HANDOFF.md` rewritten as the current project handoff** (fresh-box
  setup incl. the mirror-backed submodule and mosaic-vector regeneration, the
  four gates' verified state, live tracks, open pinned cells, jj/marker
  conventions). Removed the consumed `HANDOFF-SCREEN.md` / `HANDOFF-TXSIMD.md`
  (their content lives in CLAUDE.md KB-15/KB-P29 and the landed
  `transform/simd` + STATUS entries; `docs/HANDOFF-TOGGLES.md` stays — it holds the
  live localization notes for the one open toggle cell).

- **bd8 decode Phase C: i16-lane inverse-transform column pass** — the u8
  column pass runs idct4/8/16/32/64 on `i16x16` lanes (16 columns per AVX2
  vector; two-domain design keeps the unclamped butterfly transients in exact
  i32 pairs so it is byte-identical to the scalar port, NOT the libaom lowbd
  saturate-early shape). iadst/identity columns stay i32 (audited not
  i16-safe: `xtask/audit_i16_safety.py`). Measured: DCT columns −57% Ir,
  whole column pass −31.5%, 4K decode −1.3%/−2.6% Ir; see
  `benchmarks/bd8_i16_transform_2026-07-22.md`. (1d29acaf)

- **`zenav1-aom-decode` production-hardening surface** (deliberate API additions
  for the untrusted-input / zenavif decode path):
  - `DecodeConfig` / `DecodeLimits` threaded through `decode_frame_obus_with` /
    `decode_frames_with` / `_prefilter_with` — bounded resource limits for
    untrusted bitstreams. (e25c556)
  - Cooperative cancellation via `enough::Stop`, polled per SB-row / tile /
    frame → `DecodeError::Cancelled`. (e6c7795)
  - Optional `whereat` feature (default OFF) adding `*_at` source-located error
    entries. (edaf579)
  - `AllocMode` fallible-alloc pre-flight (`try_reserve` probe → `AllocFailed`)
    + `max_memory_bytes` enforcement — a byte-preserving allocation ceiling
    against attacker-controlled dimensions. (70b50c6)
  - Malformed-input hardening: frame-dimension allocation ceiling (reject >2^28 px
    before recon alloc) + panic→`Err` conversions found by a structured-random
    fuzz sweep + a stable-toolchain fuzz regression harness. (1b65d61, 88b4de3,
    606813d, 5922c47, bbd7bc4)
  Decode output is byte-identical on valid input (the error type is a rename;
  limits / stop / whereat / alloc all default to unchanged behavior).

### Changed

- **Decoder bd8 lowbd Phase B: the u8 kernels are LIVE** — bd8 frames now
  decode through `predict_intra_u8`, `reconstruct_txb_u8_into`,
  `av1_iwht4x4_add_u8`, u8 intrabc/palette stores (43b7d60), and the salvaged
  `loop_filter_frame_u8` deblock walk (3ca1495, 1ae33ee). CDEF stays on the
  byte-identical widen/narrow delegation by measurement (direct-u8 is +6.61%
  Ir worse); LR/superres/inter-MC/CfL keep delegation (no u8 kernels).
  Output bit-identical at every bit depth (full decode suite, default +
  `AOM_FORCE_SCALAR=1`).

- **Decoder bd8 recon planes are stored as `u8` (`ReconPlane::LowBd`), Phase A
  of the lowbd pipeline** — every kernel still runs the unchanged highbd path
  via byte-identical widen/narrow delegation (no u8 kernel wired yet), so
  decoded output is bit-identical at every bit depth (full decode suite green
  in default + `AOM_FORCE_SCALAR=1`); bd10/12 keep `u16` planes untouched.
  Phase B swaps the delegation arms for the landed `*_u8` kernels. (5336e65)

- **Consolidated the 13 DSP/entropy kernel crates into one `zenav1-aom-dsp`**
  (transform, quant, txb, cdef, restore, intra, loopfilter, dist, inter,
  convolve, recon, dispatch, entropy) — each is now a module, e.g.
  `aom_dsp::transform`, `aom_dsp::entropy`. Shrinks the release surface from 12
  publishable sub-crates to one. Byte-exactness unchanged (pure namespacing —
  only module paths moved); the differential gates stay green. (GitHub #2;
  20324ad, cf0541e, a9a995e, be7586b, c63c3f9, c51fdce, e57c31e)
- **Renamed every crate to the `zenav1-aom-*` prefix** (`zenav1-aom-dsp`,
  `zenav1-aom-decode`, `zenav1-aom-encode`, `zenav1-aom-sys-ref`,
  `zenav1-aom-bench`). Short `[lib] name`s (`aom_dsp`, `aom_decode`, …) are
  retained so interior `use aom_dsp::…` does not churn; only package names, dep
  keys, and CI/justfile `-p` args changed. (GitHub #3 Phase 2; 52be170)
- Publish flags corrected: `zenav1-aom-sys-ref` is now `publish = false` (was
  wrongly publish=default); `zenav1-aom-decode` / `zenav1-aom-encode` are now
  publishable (the facade re-exports them). End state: 4 publishable
  (`zenav1-aom`, `-dsp`, `-decode`, `-encode`) + 2 dev-only (`-sys-ref`,
  `-bench`). (52be170)
- Relicensed to `AGPL-3.0-only OR LicenseRef-Imazen-Commercial` — the standard
  Imazen dual license (LICENSE-AGPL3 + LICENSE-COMMERCIAL added). The inherited
  upstream libaom LICENSE (BSD-2-Clause) and PATENTS (AOM Patent License 1.0)
  live in [`upstream-notices/`](upstream-notices/) (and the `upstream/`
  submodule); they continue to cover the upstream work this port derives from.
  We will release this port under MIT or the original upstream license if
  Imazen's 2026 AI + server costs are covered. (527852efc15a)
- CI: added the org-bar platform matrix — `windows-11-arm`, `macos-15-intel`,
  and `i686-unknown-linux-gnu` (via cross) — as pure-Rust portability jobs
  (invariant A: no C toolchain, no cmake/nasm), while the full C-oracle
  differential suite stays on the linux jobs. Also renamed the CI comment's
  stale `crates/aom-dispatch` ref to `aom_dsp::dispatch`. (GitHub #3 Phase 4;
  fb7e8da)

### Added

- **`zenav1-aom` facade crate** re-exporting `dsp` plus feature-gated `decode` /
  `encode` (both default). `default-features = false, features = ["decode"]`
  builds a decode-only stack (the encoder crate is never compiled) for
  size-sensitive / wasm consumers. (GitHub #2; 52be170)
- Rust-consumer docs for the 4-crate `zenav1-aom-*` structure (GitHub #3
  Phase 3): a rewritten Rust-facing README.md (crate map, install snippet,
  honest early-dev status, fresh-box `--recurse-submodules && cargo test` flow,
  `imazen/zenav1-aom` badges; 5bfa09a); `PORTING.md`, the C→Rust auditability
  map pairing each module with its `upstream/` libaom source + differential gate
  (9d8ddce); and minimal per-crate READMEs for the 4 published crates (e8ec2c1).
  (initial README + this changelog: 527852efc15a)
