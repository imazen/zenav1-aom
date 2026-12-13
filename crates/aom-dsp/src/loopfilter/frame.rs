//! Deblocking frame-application layer — port of libaom v3.14.1
//! `av1/common/av1_loopfilter.c` (the `lpf_opt_level == 0` / non-`_opt` path
//! the single-threaded decoder takes: `loop_filter_rows` →
//! `av1_thread_loop_filter_rows` → `av1_filter_block_plane_vert/horz` →
//! `set_lpf_parameters` → the `aom_lpf_*` kernels in this crate) plus the
//! frame-init tables (`av1_loop_filter_init` + `av1_loop_filter_frame_init`).
//!
//! Semantics found in C (cited against `reference/libaom`):
//! - Ordering (`thread_common.c:467-491 loop_filter_rows`): per 32-mi
//!   (`MAX_MIB_SIZE`) superblock-row strip → per plane → per direction
//!   (ALL vertical edges of the strip first, then ALL horizontal) → per
//!   32-mi superblock column. This strip-interleaved order equals the spec's
//!   whole-frame vert-then-horz order because a filter's footprint never
//!   leaves the two transform units adjacent to its edge (tap extent < the
//!   min tx dim that selected the filter length), and tx units never cross
//!   the 128-px strip boundary.
//! - Per-edge derivation (`av1_loopfilter.c:224-328 set_lpf_parameters`):
//!   an edge is considered only at transform-unit boundaries
//!   (`coord & (tx dim - 1) == 0`, av1_loopfilter.c:260-265), never at the
//!   plane's left/top border (`coord != 0`, :273), and is filtered iff
//!   `(curr_level || pv_lvl) && (!pv_skip_txfm || !curr_skipped || pu_edge)`
//!   (:298-299) — where the skip terms are `skip_txfm && is_inter_block`
//!   (:271,:287-288; always false on an all-intra KEY frame) and `pu_edge`
//!   is a prediction-block boundary of the CURRENT block (:289-295).
//! - Filter length (:300-311): from `min(tx dim log2)` of the two sides —
//!   luma `{4,8,14,14,14}[dim]` (`tx_dim_to_filter_length`, :220), chroma
//!   `dim == 0 ? 4 : 6`.
//! - Level (:269-315): `get_filter_level` (:68-108) per side; the edge uses
//!   the current block's level, falling back to the previous block's when
//!   the current is 0 (:315). Level 0 on both sides ⇒ unfiltered.
//! - The walk advances by the CURRENT position's transform width/height
//!   (`av1_filter_block_plane_vert:1347-1349`), one 4-px line at a time in
//!   the other axis, so a 16-px-tall vertical edge is filtered as four
//!   4-px kernel calls with independently re-derived parameters.
//! - Chroma positions map to the bottom/right mi of the co-located luma
//!   block: `mi_row = ss_y | ((y << ss_y) >> MI_SIZE_LOG2)` (:246-247).
//! - `filter_vert`/`filter_horz` (:906-1110, :1508-1712, `USE_SINGLE` arm)
//!   dispatch on filter_length {4,6,8,14} to the `aom_lpf_*` /
//!   `aom_highbd_lpf_*` kernels with `lfthr[level]`'s mblim/lim/hev_thr.
//!
//! Pixels are `u16` at every bit depth here; bd == 8 runs the highbd kernels
//! with `bd = 8`, which is arithmetically identical to the C lowbd path
//! (`aom_dsp/loopfilter.c:104-134` vs `:602-635`: at shift = bd-8 = 0 the
//! clamps, thresholds and rounding coincide) — and the differential harness
//! proves it, since the C oracle runs the REAL lowbd path for bd-8 frames.
//!
//! Flattening contract: C walks a grid of `MB_MODE_INFO *` where one struct
//! serves a whole coding block. [`LfMi`] duplicates the fields per mi cell;
//! [`LfMi::tx_size`] must hold the PLANE-0 `get_transform_size` result for
//! that cell (`av1_loopfilter.c:196-218` pre-lossless): the block's
//! `tx_size` for intra or skipped-inter cells, the cell's `inter_tx_size`
//! entry for non-skip inter cells. All-intra KEY decoding stamps the block
//! `tx_size` everywhere, which is exact.

use crate::loopfilter::{self, highbd};

pub const MAX_LOOP_FILTER: i32 = 63;
const MI_SIZE_LOG2: u32 = 2;
const MI_SIZE: usize = 4;
/// `MAX_MIB_SIZE` — the strip/SB-column step of the walk, independent of the
/// sequence superblock size (64 or 128).
const MAX_MIB_SIZE: usize = 32;
pub const MAX_SEGMENTS: usize = 8;
const REF_FRAMES: usize = 8;
const MAX_MODE_LF_DELTAS: usize = 2;
/// `FRAME_LF_COUNT`: delta-lf ids (Y vert, Y horz, U, V).
pub const FRAME_LF_COUNT: usize = 4;
const TX_4X4: usize = 0;
const BLOCK_INVALID: u8 = 255;

// ---- conversion tables (av1/common/common_data.h @ v3.14.1) --------------------

/// `tx_size_wide[TX_SIZES_ALL]` (common_data.h:234).
const TX_SIZE_WIDE: [u32; 19] = [
    4, 8, 16, 32, 64, 4, 8, 8, 16, 16, 32, 32, 64, 4, 16, 8, 32, 16, 64,
];
/// `tx_size_high[TX_SIZES_ALL]` (common_data.h:241).
const TX_SIZE_HIGH: [u32; 19] = [
    4, 8, 16, 32, 64, 8, 4, 16, 8, 32, 16, 64, 32, 16, 4, 32, 8, 64, 16,
];
/// `tx_size_wide_unit[TX_SIZES_ALL]` (common_data.h:246).
const TX_SIZE_WIDE_UNIT: [usize; 19] = [1, 2, 4, 8, 16, 1, 2, 2, 4, 4, 8, 8, 16, 1, 4, 2, 8, 4, 16];
/// `tx_size_high_unit[TX_SIZES_ALL]` (common_data.h:251).
const TX_SIZE_HIGH_UNIT: [usize; 19] = [1, 2, 4, 8, 16, 2, 1, 4, 2, 8, 4, 16, 8, 4, 1, 8, 2, 16, 4];
/// `tx_size_wide_unit_log2[TX_SIZES_ALL]` (common_data.h:261).
const TX_SIZE_WIDE_UNIT_LOG2: [u32; 19] = [0, 1, 2, 3, 4, 0, 1, 1, 2, 2, 3, 3, 4, 0, 2, 1, 3, 2, 4];
/// `tx_size_high_unit_log2[TX_SIZES_ALL]` (common_data.h:271).
const TX_SIZE_HIGH_UNIT_LOG2: [u32; 19] = [0, 1, 2, 3, 4, 1, 0, 2, 1, 3, 2, 4, 3, 2, 0, 3, 1, 4, 2];
/// `block_size_wide[BLOCK_SIZES_ALL]` (common_data.h:46).
const BLOCK_SIZE_WIDE: [u32; 22] = [
    4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 64, 64, 64, 128, 128, 4, 16, 8, 32, 16, 64,
];
/// `block_size_high[BLOCK_SIZES_ALL]` (common_data.h:52).
const BLOCK_SIZE_HIGH: [u32; 22] = [
    4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 64, 32, 64, 128, 64, 128, 16, 4, 32, 8, 64, 16,
];
/// `max_txsize_rect_lookup[BLOCK_SIZES_ALL]` (common_data.h:126).
const MAX_TXSIZE_RECT_LOOKUP: [u8; 22] = [
    0, // 4x4    -> TX_4X4
    5, 6, 1, // 4x8 8x4 8x8
    7, 8, 2, // 8x16 16x8 16x16
    9, 10, 3, // 16x32 32x16 32x32
    11, 12, 4, // 32x64 64x32 64x64
    4, 4, 4, // 64x128 128x64 128x128 -> TX_64X64
    13, 14, // 4x16 16x4
    15, 16, // 8x32 32x8
    17, 18, // 16x64 64x16
];
/// `av1_ss_size_lookup[BLOCK_SIZES_ALL][ss_x][ss_y]` (common_data.c:17).
const SS_SIZE_LOOKUP: [[[u8; 2]; 2]; 22] = [
    [[0, 0], [0, 0]],                // 4x4
    [[1, 0], [BLOCK_INVALID, 0]],    // 4x8
    [[2, BLOCK_INVALID], [0, 0]],    // 8x4
    [[3, 2], [1, 0]],                // 8x8
    [[4, 3], [BLOCK_INVALID, 1]],    // 8x16
    [[5, BLOCK_INVALID], [3, 2]],    // 16x8
    [[6, 5], [4, 3]],                // 16x16
    [[7, 6], [BLOCK_INVALID, 4]],    // 16x32
    [[8, BLOCK_INVALID], [6, 5]],    // 32x16
    [[9, 8], [7, 6]],                // 32x32
    [[10, 9], [BLOCK_INVALID, 7]],   // 32x64
    [[11, BLOCK_INVALID], [9, 8]],   // 64x32
    [[12, 11], [10, 9]],             // 64x64
    [[13, 12], [BLOCK_INVALID, 10]], // 64x128
    [[14, BLOCK_INVALID], [12, 11]], // 128x64
    [[15, 14], [13, 12]],            // 128x128
    [[16, 1], [BLOCK_INVALID, 1]],   // 4x16
    [[17, BLOCK_INVALID], [2, 2]],   // 16x4
    [[18, 4], [BLOCK_INVALID, 16]],  // 8x32
    [[19, BLOCK_INVALID], [5, 17]],  // 32x8
    [[20, 7], [BLOCK_INVALID, 18]],  // 16x64
    [[21, BLOCK_INVALID], [8, 19]],  // 64x16
];
/// `mode_lf_lut[MB_MODE_COUNT]` (av1_loopfilter.c:41): maps a prediction mode
/// to the mode-delta index — 0 for all intra + GLOBALMV + GLOBAL_GLOBALMV,
/// 1 for the other inter modes.
pub const MODE_LF_LUT: [u8; 25] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 13 intra modes
    1, 1, 0, 1, // NEARESTMV NEARMV GLOBALMV NEWMV
    1, 1, 1, 1, 1, 1, 0, 1, // compound (GLOBAL_GLOBALMV == 0)
];
/// `tx_dim_to_filter_length[TX_SIZES]` (av1_loopfilter.c:220).
const TX_DIM_TO_FILTER_LENGTH: [u8; 5] = [4, 8, 14, 14, 14];
/// `seg_lvl_lf_lut[MAX_MB_PLANE][2]` (av1_loopfilter.c:31), re-based to the
/// 0..4 LF-feature index (C SEG_LVL id − 1): Y_V, Y_H, U, V.
const SEG_LVL_LF_LUT: [[usize; 2]; 3] = [[0, 1], [2, 2], [3, 3]];
/// `delta_lf_id_lut[MAX_MB_PLANE][2]` (av1_loopfilter.c:37).
const DELTA_LF_ID_LUT: [[usize; 2]; 3] = [[0, 1], [2, 2], [3, 3]];

/// `av1_get_adjusted_tx_size` (blockd.h:1366): 64-dim transforms clamp to 32.
#[inline(always)]
fn adjusted_tx_size(tx: usize) -> usize {
    match tx {
        4 | 12 | 11 => 3, // TX_64X64 / TX_64X32 / TX_32X64 -> TX_32X32
        18 => 10,         // TX_64X16 -> TX_32X16
        17 => 9,          // TX_16X64 -> TX_16X32
        _ => tx,
    }
}

/// `get_plane_block_size` (blockd.h): `av1_ss_size_lookup[bsize][ss_x][ss_y]`.
#[inline(always)]
fn get_plane_block_size(bsize: usize, ss_x: usize, ss_y: usize) -> u8 {
    SS_SIZE_LOOKUP[bsize][ss_x][ss_y]
}

/// `av1_get_max_uv_txsize` (blockd.h:1377).
///
/// # Panics
///
/// Panics when `(bsize, ss_x, ss_y)` maps to `BLOCK_INVALID` — the 4:2:2 (and
/// unreachable 4:4:0) holes in `av1_ss_size_lookup`. That is a CORRUPT-FRAME
/// condition libaom rejects in `decode_mbmi_block` (decodeframe.c:393-401), so
/// a caller driving this from an untrusted bitstream must reject it first. The
/// `debug_assert_ne!` this replaces was compiled out in release builds, where
/// the same input then failed as a bare `MAX_TXSIZE_RECT_LOOKUP` index-out-of-
/// bounds with no indication of what the caller did wrong. Same bounds check,
/// named.
#[inline(always)]
fn max_uv_txsize(bsize: usize, ss_x: usize, ss_y: usize) -> usize {
    let plane_bsize = get_plane_block_size(bsize, ss_x, ss_y);
    let max_rect = match MAX_TXSIZE_RECT_LOOKUP.get(plane_bsize as usize) {
        Some(&t) => t,
        None => panic!(
            "loopfilter max_uv_txsize: luma bsize {bsize} has no valid chroma plane size at \
             subsampling ({ss_x},{ss_y}) — a corrupt-frame condition the caller must reject \
             before filtering"
        ),
    };
    adjusted_tx_size(max_rect as usize)
}

// ---- inputs ---------------------------------------------------------------------

/// Per-mi-cell mode-info facts the filter reads (the flattened `MB_MODE_INFO`
/// projection — see the module doc for the [`LfMi::tx_size`] contract).
#[derive(Clone, Copy, Debug, Default)]
pub struct LfMi {
    /// `mbmi->bsize`.
    pub bsize: u8,
    /// Plane-0 `get_transform_size` result at this cell (pre-lossless).
    pub tx_size: u8,
    /// `mbmi->segment_id`.
    pub segment_id: u8,
    /// `mbmi->ref_frame[0]` (0 = INTRA_FRAME).
    pub ref0: u8,
    /// `mode_lf_lut[mbmi->mode]` (see [`MODE_LF_LUT`]).
    pub mode_lf: u8,
    /// `is_inter_block(mbmi)` — intrabc or `ref_frame[0] > INTRA_FRAME`.
    pub is_inter: bool,
    /// `mbmi->skip_txfm`.
    pub skip_txfm: bool,
    /// `mbmi->delta_lf_from_base` (single-delta mode).
    pub delta_lf_from_base: i8,
    /// `mbmi->delta_lf[FRAME_LF_COUNT]` (multi-delta mode).
    pub delta_lf: [i8; FRAME_LF_COUNT],
}

/// The frame's mi grid of [`LfMi`] cells: `mi[row * stride + col]`, populated
/// for all `mi_rows x mi_cols` (a fully-coded frame — the C `mbmi == NULL`
/// uncoded-tile arm is not modeled).
pub struct LfMiGrid<'a> {
    pub mi: &'a [LfMi],
    pub stride: usize,
    pub mi_rows: i32,
    pub mi_cols: i32,
}

/// Segmentation LF features (`seg_common.h` projected to the 4 LF features):
/// index 0..4 = SEG_LVL_ALT_LF_Y_V, _Y_H, _U, _V (C ids 1..=4).
#[derive(Clone, Copy, Debug, Default)]
pub struct LfSeg {
    pub enabled: bool,
    pub active: [[bool; 4]; MAX_SEGMENTS],
    pub data: [[i32; 4]; MAX_SEGMENTS],
}

impl LfSeg {
    /// `segfeature_active` for an LF feature (0..4).
    fn is_active(&self, segment_id: usize, lf_feature: usize) -> bool {
        self.enabled && self.active[segment_id][lf_feature]
    }
}

/// The frame's loop-filter parameters (`struct loopfilter` +
/// `delta_q_info` flags + `xd->lossless`).
#[derive(Clone, Copy, Debug)]
pub struct LfParams {
    /// `lf.filter_level[2]` (luma vert / horz).
    pub filter_level: [i32; 2],
    pub filter_level_u: i32,
    pub filter_level_v: i32,
    /// `lf.sharpness_level` (0..=7).
    pub sharpness: i32,
    pub mode_ref_delta_enabled: bool,
    /// `lf.ref_deltas[REF_FRAMES]` (`[0]` = INTRA_FRAME).
    pub ref_deltas: [i8; REF_FRAMES],
    /// `lf.mode_deltas[MAX_MODE_LF_DELTAS]`.
    pub mode_deltas: [i8; MAX_MODE_LF_DELTAS],
    /// `delta_q_info.delta_lf_present_flag` / `delta_lf_multi`.
    pub delta_lf_present: bool,
    pub delta_lf_multi: bool,
    /// `xd->lossless[MAX_SEGMENTS]`.
    pub lossless: [bool; MAX_SEGMENTS],
    pub seg: LfSeg,
}

impl Default for LfParams {
    fn default() -> Self {
        Self {
            filter_level: [0, 0],
            filter_level_u: 0,
            filter_level_v: 0,
            sharpness: 0,
            mode_ref_delta_enabled: false,
            ref_deltas: [1, 0, 0, 0, -1, 0, -1, -1],
            mode_deltas: [0, 0],
            delta_lf_present: false,
            delta_lf_multi: false,
            lossless: [false; MAX_SEGMENTS],
            seg: LfSeg::default(),
        }
    }
}

// ---- frame-init tables (av1_loop_filter_init + av1_loop_filter_frame_init) ------

/// `loop_filter_info_n`: per-level thresholds (`(mblim, lim, hev_thr)`, one
/// lane of the C 16-byte vectors) + the precomputed level table
/// `lvl[plane][segment][dir][ref][mode]`.
pub struct LfInfo {
    pub lfthr: [(u8, u8, u8); (MAX_LOOP_FILTER + 1) as usize],
    pub lvl: [[[[[u8; MAX_MODE_LF_DELTAS]; REF_FRAMES]; 2]; MAX_SEGMENTS]; 3],
}

fn clamp_lf(v: i32) -> i32 {
    v.clamp(0, MAX_LOOP_FILTER)
}

/// `av1_loop_filter_init` (hev_thr = lvl >> 4) + `av1_loop_filter_frame_init`
/// (av1_loopfilter.c:110-194): sharpness limits + the seg/ref/mode-resolved
/// level table. Planes whose frame level is zero keep zeroed `lvl` rows
/// (plane 0 zero-level BREAKS out of the plane loop like the C).
pub fn lf_frame_init(p: &LfParams, plane_start: usize, plane_end: usize) -> LfInfo {
    let mut lfi = LfInfo {
        lfthr: [(0, 0, 0); (MAX_LOOP_FILTER + 1) as usize],
        lvl: [[[[[0; MAX_MODE_LF_DELTAS]; REF_FRAMES]; 2]; MAX_SEGMENTS]; 3],
    };
    // update_sharpness (av1_loopfilter.c:47-66) + the hev_thr init (:120-121).
    for lvl in 0..=MAX_LOOP_FILTER {
        let mut block_inside_limit = lvl >> ((p.sharpness > 0) as i32 + (p.sharpness > 4) as i32);
        if p.sharpness > 0 && block_inside_limit > 9 - p.sharpness {
            block_inside_limit = 9 - p.sharpness;
        }
        if block_inside_limit < 1 {
            block_inside_limit = 1;
        }
        lfi.lfthr[lvl as usize] = (
            (2 * (lvl + 2) + block_inside_limit) as u8,
            block_inside_limit as u8,
            (lvl >> 4) as u8,
        );
    }

    let filt_lvl = [p.filter_level[0], p.filter_level_u, p.filter_level_v];
    let filt_lvl_r = [p.filter_level[1], p.filter_level_u, p.filter_level_v];
    for plane in plane_start..plane_end.min(3) {
        if plane == 0 && filt_lvl[0] == 0 && filt_lvl_r[0] == 0 {
            break;
        }
        if (plane == 1 && filt_lvl[1] == 0) || (plane == 2 && filt_lvl[2] == 0) {
            continue;
        }
        for seg_id in 0..MAX_SEGMENTS {
            #[allow(clippy::needless_range_loop)]
            for dir in 0..2 {
                let mut lvl_seg = if dir == 0 {
                    filt_lvl[plane]
                } else {
                    filt_lvl_r[plane]
                };
                let f = SEG_LVL_LF_LUT[plane][dir];
                if p.seg.is_active(seg_id, f) {
                    lvl_seg = clamp_lf(lvl_seg + p.seg.data[seg_id][f]);
                }
                if !p.mode_ref_delta_enabled {
                    for r in 0..REF_FRAMES {
                        for m in 0..MAX_MODE_LF_DELTAS {
                            lfi.lvl[plane][seg_id][dir][r][m] = lvl_seg as u8;
                        }
                    }
                } else {
                    let scale = 1 << (lvl_seg >> 5);
                    lfi.lvl[plane][seg_id][dir][0][0] =
                        clamp_lf(lvl_seg + p.ref_deltas[0] as i32 * scale) as u8;
                    for r in 1..REF_FRAMES {
                        for m in 0..MAX_MODE_LF_DELTAS {
                            let inter_lvl = lvl_seg
                                + p.ref_deltas[r] as i32 * scale
                                + p.mode_deltas[m] as i32 * scale;
                            lfi.lvl[plane][seg_id][dir][r][m] = clamp_lf(inter_lvl) as u8;
                        }
                    }
                }
            }
        }
    }
    lfi
}

// ---- per-edge derivation ---------------------------------------------------------

/// `get_filter_level` (av1_loopfilter.c:68-108).
#[inline(always)]
fn get_filter_level(p: &LfParams, lfi: &LfInfo, dir_idx: usize, plane: usize, mi: &LfMi) -> u8 {
    let segment_id = mi.segment_id as usize;
    if p.delta_lf_present {
        let delta_lf = if p.delta_lf_multi {
            mi.delta_lf[DELTA_LF_ID_LUT[plane][dir_idx]] as i32
        } else {
            mi.delta_lf_from_base as i32
        };
        let base_level = match plane {
            0 => p.filter_level[dir_idx],
            1 => p.filter_level_u,
            _ => p.filter_level_v,
        };
        let mut lvl_seg = clamp_lf(delta_lf + base_level);
        let f = SEG_LVL_LF_LUT[plane][dir_idx];
        if p.seg.is_active(segment_id, f) {
            lvl_seg = clamp_lf(lvl_seg + p.seg.data[segment_id][f]);
        }
        if p.mode_ref_delta_enabled {
            let scale = 1 << (lvl_seg >> 5);
            lvl_seg += p.ref_deltas[mi.ref0 as usize] as i32 * scale;
            if mi.ref0 > 0 {
                lvl_seg += p.mode_deltas[mi.mode_lf as usize] as i32 * scale;
            }
            lvl_seg = clamp_lf(lvl_seg);
        }
        lvl_seg as u8
    } else {
        lfi.lvl[plane][segment_id][dir_idx][mi.ref0 as usize][mi.mode_lf as usize]
    }
}

/// `get_transform_size` (av1_loopfilter.c:196-218), flattened per the
/// [`LfMi::tx_size`] contract.
#[inline(always)]
fn get_transform_size(p: &LfParams, mi: &LfMi, plane: usize, ss_x: usize, ss_y: usize) -> usize {
    if p.lossless[mi.segment_id as usize] {
        return TX_4X4;
    }
    if plane == 0 {
        mi.tx_size as usize
    } else {
        max_uv_txsize(mi.bsize as usize, ss_x, ss_y)
    }
}

const VERT_EDGE: usize = 0;

/// `set_lpf_parameters` (av1_loopfilter.c:224-328) → `(tx_size, filter_length,
/// level)`; `filter_length == 0` means no filtering at this position. `x`/`y`
/// are plane-pixel coordinates; `plane_w`/`plane_h` the plane's CROP dims.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn set_lpf_parameters(
    grid: &LfMiGrid,
    p: &LfParams,
    lfi: &LfInfo,
    edge_dir: usize,
    x: u32,
    y: u32,
    plane: usize,
    ss_x: usize,
    ss_y: usize,
    plane_w: u32,
    plane_h: u32,
) -> (usize, u8, u8) {
    if plane_w <= x || plane_h <= y {
        return (TX_4X4, 0, 0);
    }

    let mi_row = (ss_y as u32 | ((y << ss_y) >> MI_SIZE_LOG2)) as usize;
    let mi_col = (ss_x as u32 | ((x << ss_x) >> MI_SIZE_LOG2)) as usize;
    let idx = mi_row * grid.stride + mi_col;
    let mi = &grid.mi[idx];
    let ts = get_transform_size(p, mi, plane, ss_x, ss_y);

    let coord = if edge_dir == VERT_EDGE { x } else { y };
    let transform_masks = if edge_dir == VERT_EDGE {
        TX_SIZE_WIDE[ts] - 1
    } else {
        TX_SIZE_HIGH[ts] - 1
    };
    if coord & transform_masks != 0 {
        return (ts, 0, 0);
    }

    let curr_level = get_filter_level(p, lfi, edge_dir, plane, mi);
    let curr_skipped = mi.skip_txfm && mi.is_inter;
    let mut level = curr_level;
    let mut filter_length = 0u8;
    if coord != 0 {
        let prev_idx = if edge_dir == VERT_EDGE {
            idx - (1 << ss_x)
        } else {
            idx - (grid.stride << ss_y)
        };
        let mi_prev = &grid.mi[prev_idx];
        let pv_ts = get_transform_size(p, mi_prev, plane, ss_x, ss_y);
        let pv_lvl = get_filter_level(p, lfi, edge_dir, plane, mi_prev);
        let pv_skip_txfm = mi_prev.skip_txfm && mi_prev.is_inter;
        let bsize = get_plane_block_size(mi.bsize as usize, ss_x, ss_y);
        debug_assert_ne!(bsize, BLOCK_INVALID);
        let prediction_masks = if edge_dir == VERT_EDGE {
            BLOCK_SIZE_WIDE[bsize as usize] - 1
        } else {
            BLOCK_SIZE_HIGH[bsize as usize] - 1
        };
        let pu_edge = (coord & prediction_masks) == 0;
        // If both blocks are inter-skipped, only a prediction-block edge is
        // deblocked.
        if (curr_level != 0 || pv_lvl != 0) && (!pv_skip_txfm || !curr_skipped || pu_edge) {
            let dim = if edge_dir == VERT_EDGE {
                TX_SIZE_WIDE_UNIT_LOG2[ts].min(TX_SIZE_WIDE_UNIT_LOG2[pv_ts])
            } else {
                TX_SIZE_HIGH_UNIT_LOG2[ts].min(TX_SIZE_HIGH_UNIT_LOG2[pv_ts])
            } as usize;
            filter_length = if plane != 0 {
                if dim == 0 {
                    4
                } else {
                    6
                }
            } else {
                TX_DIM_TO_FILTER_LENGTH[dim]
            };
            // Use the not-skipped side's level when the current block is
            // skipped but the previous is not.
            level = if curr_level != 0 { curr_level } else { pv_lvl };
        }
    }
    (ts, filter_length, level)
}

/// `set_one_param_for_line_luma` / `set_one_param_for_line_chroma`
/// (av1_loopfilter.c:646-723 / :765-841) — the opt line-fill's per-unit
/// derivation, which differs from [`set_lpf_parameters`] in four ways:
///
/// 1. **No crop early-out** — the opt drivers bound each line to in-crop
///    units (`CEIL_POWER_OF_TWO(dst.width, …)` / the chroma `ROUND_POW2`
///    pair), where the non-opt walk iterates the full mi grid and early-outs.
///    C expresses the guarantee as the asserts at :654/:779.
/// 2. **No `tu_edge` early-out** — the fill only ever lands on transform
///    edges by construction (advance = `tx_size_*_unit[ts]`), asserted in C
///    under `#ifndef NDEBUG`.
/// 3. **Chained `pv_ts`** — for every unit after the first, C uses
///    `prev_tx_size` (the previous unit's ts along the line) instead of
///    re-deriving `get_transform_size(mi_prev)`. Identical on any grid whose
///    txs tile contiguously; differs only on grids where a unit's stamped tx
///    disagrees with its left/above cell's — which real encoders cannot
///    emit. `prev_ts == None` marks the line's first unit
///    (`is_first_block`), which derives `pv_ts` geometrically.
/// 4. **`pu_edge` is a same-block test** — `mi_prev != mbmi` (pointer
///    identity: in libaom every mi cell of a block aliases the block's one
///    `MB_MODE_INFO`). On tiled grids that equals the geometric
///    `coord & prediction_masks == 0` used here and by the non-opt path.
///    The skip gate is `level && (pu_edge || !curr_skipped)` — the non-opt
///    `!pv_skip` disjunct is absent (pv is the same block when !pu_edge, so
///    its skip flag equals the current one).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn set_lpf_parameters_opt(
    grid: &LfMiGrid,
    p: &LfParams,
    lfi: &LfInfo,
    edge_dir: usize,
    x: u32,
    y: u32,
    plane: usize,
    ss_x: usize,
    ss_y: usize,
    prev_ts: Option<usize>,
) -> (usize, u8, u8) {
    let mi_row = (ss_y as u32 | ((y << ss_y) >> MI_SIZE_LOG2)) as usize;
    let mi_col = (ss_x as u32 | ((x << ss_x) >> MI_SIZE_LOG2)) as usize;
    let idx = mi_row * grid.stride + mi_col;
    let mi = &grid.mi[idx];
    let ts = get_transform_size(p, mi, plane, ss_x, ss_y);

    let coord = if edge_dir == VERT_EDGE { x } else { y };
    let mut filter_length = 0u8;
    let mut level = 0u8;
    // `!is_first_block || coord` — the first unit of a line skips all prev
    // derivation at the frame's left/top edge only.
    if prev_ts.is_some() || coord != 0 {
        let prev_idx = if edge_dir == VERT_EDGE {
            idx - (1 << ss_x)
        } else {
            idx - (grid.stride << ss_y)
        };
        let mi_prev = &grid.mi[prev_idx];
        let pv_ts = prev_ts.unwrap_or_else(|| get_transform_size(p, mi_prev, plane, ss_x, ss_y));
        let curr_level = get_filter_level(p, lfi, edge_dir, plane, mi);
        let lvl = if curr_level != 0 {
            curr_level
        } else {
            get_filter_level(p, lfi, edge_dir, plane, mi_prev)
        };
        let bsize = get_plane_block_size(mi.bsize as usize, ss_x, ss_y);
        debug_assert_ne!(bsize, BLOCK_INVALID);
        let prediction_masks = if edge_dir == VERT_EDGE {
            BLOCK_SIZE_WIDE[bsize as usize] - 1
        } else {
            BLOCK_SIZE_HIGH[bsize as usize] - 1
        };
        let pu_edge = (coord & prediction_masks) == 0;
        let curr_skipped = !pu_edge && mi.skip_txfm && mi.is_inter;
        if lvl != 0 && (pu_edge || !curr_skipped) {
            let dim = if edge_dir == VERT_EDGE {
                TX_SIZE_WIDE_UNIT_LOG2[ts].min(TX_SIZE_WIDE_UNIT_LOG2[pv_ts])
            } else {
                TX_SIZE_HIGH_UNIT_LOG2[ts].min(TX_SIZE_HIGH_UNIT_LOG2[pv_ts])
            } as usize;
            filter_length = if plane != 0 {
                if dim == 0 {
                    4
                } else {
                    6
                }
            } else {
                TX_DIM_TO_FILTER_LENGTH[dim]
            };
            level = lvl;
        }
    }
    (ts, filter_length, level)
}

// ---- the plane walks --------------------------------------------------------------

fn round_pot(v: i32, n: usize) -> i32 {
    (v + ((1 << n) >> 1)) >> n
}

/// The `use_filter_type` criterion's per-unit dim contribution
/// (av1_loopfilter.c:719-721 luma / :857-858 chroma): luma folds the
/// PREDICTION-block dim (`block_size_{high,wide}[bsize]`), chroma the
/// transform dim (`tx_size_{high,wide}[ts]`). `x`/`y` are plane-pixel coords.
/// Evaluated for every unit in the line — including out-of-crop ones (C's opt
/// line-fill has no crop early-out, and dropping a small block's dim could
/// wrongly enable a batch spanning two different blocks).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn batch_unit_dim(
    grid: &LfMiGrid,
    p: &LfParams,
    edge_dir: usize,
    x: u32,
    y: u32,
    plane: usize,
    ss_x: usize,
    ss_y: usize,
) -> usize {
    let mi_row = (ss_y as u32 | ((y << ss_y) >> MI_SIZE_LOG2)) as usize;
    let mi_col = (ss_x as u32 | ((x << ss_x) >> MI_SIZE_LOG2)) as usize;
    let mi = &grid.mi[mi_row * grid.stride + mi_col];
    if plane == 0 {
        (if edge_dir == VERT_EDGE {
            BLOCK_SIZE_HIGH
        } else {
            BLOCK_SIZE_WIDE
        })[mi.bsize as usize] as usize
    } else {
        let ts = get_transform_size(p, mi, plane, ss_x, ss_y);
        (if edge_dir == VERT_EDGE {
            TX_SIZE_HIGH
        } else {
            TX_SIZE_WIDE
        })[ts] as usize
    }
}

/// The line-start fold of the neighbouring block's dim
/// (av1_loopfilter.c:687-690 luma / :822-824 chroma): at the line's first
/// unit, `min_dim` starts from the LEFT/ABOVE neighbour's dim, so the batch
/// criterion also proves the covered segments' `pv_ts`/level side matches.
/// Only valid when `coord != 0` (caller gates on `x0 > 0` / `y0 > 0`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn batch_prev_dim(
    grid: &LfMiGrid,
    p: &LfParams,
    edge_dir: usize,
    x: u32,
    y: u32,
    plane: usize,
    ss_x: usize,
    ss_y: usize,
) -> usize {
    let mi_row = (ss_y as u32 | ((y << ss_y) >> MI_SIZE_LOG2)) as usize;
    let mi_col = (ss_x as u32 | ((x << ss_x) >> MI_SIZE_LOG2)) as usize;
    let idx = mi_row * grid.stride + mi_col;
    let prev_idx = if edge_dir == VERT_EDGE {
        idx - (1 << ss_x)
    } else {
        idx - (grid.stride << ss_y)
    };
    let mi_prev = &grid.mi[prev_idx];
    if plane == 0 {
        (if edge_dir == VERT_EDGE {
            BLOCK_SIZE_HIGH
        } else {
            BLOCK_SIZE_WIDE
        })[mi_prev.bsize as usize] as usize
    } else {
        let pv_ts = get_transform_size(p, mi_prev, plane, ss_x, ss_y);
        (if edge_dir == VERT_EDGE {
            TX_SIZE_HIGH
        } else {
            TX_SIZE_WIDE
        })[pv_ts] as usize
    }
}

/// `av1_filter_block_plane_vert` / `_horz` (av1_loopfilter.c:1305-1352,
/// :1907-1953 — the `lpf_opt_level == 0` non-batched walk the decoder takes)
/// for one 32x32-mi superblock region of one plane.
#[allow(clippy::too_many_arguments)]
fn filter_block_plane(
    dir: usize,
    buf: &mut [u16],
    stride: usize,
    bd: i32,
    grid: &LfMiGrid,
    p: &LfParams,
    lfi: &LfInfo,
    plane: usize,
    ss_x: usize,
    ss_y: usize,
    plane_w: u32,
    plane_h: u32,
    mi_row: usize,
    mi_col: usize,
) {
    let plane_mi_rows = round_pot(grid.mi_rows, ss_y);
    let plane_mi_cols = round_pot(grid.mi_cols, ss_x);
    let y_range = (plane_mi_rows - ((mi_row >> ss_y) as i32)).min((MAX_MIB_SIZE >> ss_y) as i32);
    let x_range = (plane_mi_cols - ((mi_col >> ss_x) as i32)).min((MAX_MIB_SIZE >> ss_x) as i32);
    let (y_range, x_range) = (y_range as usize, x_range as usize);
    // Plane-pixel origin of this superblock region.
    let x0 = (mi_col * MI_SIZE) >> ss_x;
    let y0 = (mi_row * MI_SIZE) >> ss_y;
    let origin = y0 * stride + x0;

    if dir == 0 {
        for y in 0..y_range {
            let mut x = 0usize;
            while x < x_range {
                let curr_x = (x0 + x * MI_SIZE) as u32;
                let curr_y = (y0 + y * MI_SIZE) as u32;
                let (ts, len, level) = set_lpf_parameters(
                    grid, p, lfi, VERT_EDGE, curr_x, curr_y, plane, ss_x, ss_y, plane_w, plane_h,
                );
                if len > 0 {
                    let (mblim, lim, hev) = lfi.lfthr[level as usize];
                    let center = origin + y * MI_SIZE * stride + x * MI_SIZE;
                    highbd::vertical(len as u32, buf, center, stride, mblim, lim, hev, bd);
                }
                x += TX_SIZE_WIDE_UNIT[ts];
            }
        }
    } else {
        for x in 0..x_range {
            let mut y = 0usize;
            while y < y_range {
                let curr_x = (x0 + x * MI_SIZE) as u32;
                let curr_y = (y0 + y * MI_SIZE) as u32;
                let (ts, len, level) = set_lpf_parameters(
                    grid, p, lfi, 1, curr_x, curr_y, plane, ss_x, ss_y, plane_w, plane_h,
                );
                if len > 0 {
                    let (mblim, lim, hev) = lfi.lfthr[level as usize];
                    let center = origin + y * MI_SIZE * stride + x * MI_SIZE;
                    highbd::horizontal(len as u32, buf, center, stride, mblim, lim, hev, bd);
                }
                y += TX_SIZE_HIGH_UNIT[ts];
            }
        }
    }
}

/// `av1_filter_block_plane_vert_opt_{luma,chroma}` /
/// `_horz_opt{,_chroma}` (av1_loopfilter.c:1354-1505, :1955-2100) — the
/// `lpf_opt_level == 1` walk the ENCODER takes when inter tx-size search is
/// depth-limited (`get_lpf_opt_level`, encoder.h:4504 — which guarantees all
/// transform blocks inside a <=16x16 prediction block are the same size).
/// Each line's parameters are derived once into `line` (C's
/// `params_buf`/`tx_buf`), the line's minimum block dim decides how many
/// 4-px segments one kernel call covers along the batch axis, and covered
/// segments run the first segment's limits (av1_loopfilter.c:1393-1396: the
/// `min_dim` + alignment criterion guarantees they lie in the same
/// prediction/transform blocks, hence share the params).
///
/// Callers must only select this when the uniform-tx invariant holds — same
/// restriction C puts on `lpf_opt_level`: it is exact under all-intra grids
/// (uniform block tx) but is a deliberate speed-feature divergence on
/// arbitrary vartx inter grids, so the decoder-facing [`loop_filter_frame`]
/// keeps the `lpf_opt_level == 0` walk.
#[allow(clippy::too_many_arguments)]
fn filter_block_plane_opt(
    dir: usize,
    buf: &mut [u16],
    stride: usize,
    bd: i32,
    grid: &LfMiGrid,
    p: &LfParams,
    lfi: &LfInfo,
    plane: usize,
    ss_x: usize,
    ss_y: usize,
    plane_w: u32,
    plane_h: u32,
    mi_row: usize,
    mi_col: usize,
) {
    // The opt drivers bound each line by the CROP-derived mi dims — luma
    // `CEIL_POWER_OF_TWO(dst.width, MI_SIZE_LOG2)` (av1_loopfilter.c:1364,
    // :1965), chroma `ROUND_POWER_OF_TWO(((dst.w << ss) + 3) >> 2, ss)`
    // (:1434-1436, :2030-2032) — NOT the mi-grid dims the non-opt walk uses.
    // The difference only ever drops units that are fully out of crop, which
    // the non-opt walk visits and no-ops on; here they must not contribute to
    // `min_dim` or the batch criterion.
    let (plane_mi_rows, plane_mi_cols) = if plane == 0 {
        (
            (plane_h + MI_SIZE as u32 - 1) >> MI_SIZE_LOG2,
            (plane_w + MI_SIZE as u32 - 1) >> MI_SIZE_LOG2,
        )
    } else {
        (
            round_pot(
                (((plane_h << ss_y) + MI_SIZE as u32 - 1) >> MI_SIZE_LOG2) as i32,
                ss_y,
            ) as u32,
            round_pot(
                (((plane_w << ss_x) + MI_SIZE as u32 - 1) >> MI_SIZE_LOG2) as i32,
                ss_x,
            ) as u32,
        )
    };
    let y_range = ((plane_mi_rows as i32) - ((mi_row >> ss_y) as i32))
        .min((MAX_MIB_SIZE >> ss_y) as i32)
        .max(0) as usize;
    let x_range = ((plane_mi_cols as i32) - ((mi_col >> ss_x) as i32))
        .min((MAX_MIB_SIZE >> ss_x) as i32)
        .max(0) as usize;
    // Plane-pixel origin of this superblock region.
    let x0 = (mi_col * MI_SIZE) >> ss_x;
    let y0 = (mi_row * MI_SIZE) >> ss_y;
    let origin = y0 * stride + x0;

    // `(ts, filter_length, level)` per line unit — C's `tx_buf`/`params_buf`.
    let mut line = [(0usize, 0u8, 0u8); MAX_MIB_SIZE];

    if dir == 0 {
        // Vertical edges: batch along rows. The line's params run along x at
        // the group's top row; each call then covers `nseg` 4-px row segments.
        let mut y = 0usize;
        while y < y_range {
            let curr_y = (y0 + y * MI_SIZE) as u32;
            // min `block_size_high[bsize]` (luma) / `tx_size_high[ts]` (chroma)
            // over the line, folded with the left neighbour's at the head
            // (av1_loopfilter.c:1381-1384 luma / :1450-1454 chroma).
            let mut min_dim = usize::MAX;
            let mut x = 0usize;
            let mut prev_ts = None;
            while x < x_range {
                let curr_x = (x0 + x * MI_SIZE) as u32;
                let (ts, len, level) = set_lpf_parameters_opt(
                    grid, p, lfi, VERT_EDGE, curr_x, curr_y, plane, ss_x, ss_y, prev_ts,
                );
                line[x] = (ts, len, level);
                min_dim = min_dim.min(batch_unit_dim(
                    grid, p, VERT_EDGE, curr_x, curr_y, plane, ss_x, ss_y,
                ));
                x += TX_SIZE_WIDE_UNIT[ts];
                prev_ts = Some(ts);
            }
            if x0 > 0 {
                min_dim = min_dim.min(batch_prev_dim(
                    grid, p, VERT_EDGE, x0 as u32, curr_y, plane, ss_x, ss_y,
                ));
            }
            // use_filter_type (av1_loopfilter.c:1392-1402 luma / :1461-1474
            // chroma — chroma's dual arm additionally requires an even row).
            let nseg = if (y & 3) == 0 && y + 3 < y_range && min_dim >= 16 {
                4
            } else if (plane == 0 || y.is_multiple_of(2)) && y + 1 < y_range && min_dim >= 8 {
                2
            } else {
                1
            };
            let mut x = 0usize;
            while x < x_range {
                let (ts, len, level) = line[x];
                if len > 0 {
                    let (mblim, lim, hev) = lfi.lfthr[level as usize];
                    let center = origin + y * MI_SIZE * stride + x * MI_SIZE;
                    highbd::vertical_n(len as u32, buf, center, stride, mblim, lim, hev, bd, nseg);
                }
                x += TX_SIZE_WIDE_UNIT[ts];
            }
            y += nseg;
        }
    } else {
        // Horizontal edges: batch along columns — the line runs along y.
        let mut x = 0usize;
        while x < x_range {
            let curr_x = (x0 + x * MI_SIZE) as u32;
            let mut min_dim = usize::MAX;
            let mut y = 0usize;
            let mut prev_ts = None;
            while y < y_range {
                let curr_y = (y0 + y * MI_SIZE) as u32;
                let (ts, len, level) = set_lpf_parameters_opt(
                    grid, p, lfi, 1, curr_x, curr_y, plane, ss_x, ss_y, prev_ts,
                );
                line[y] = (ts, len, level);
                min_dim = min_dim.min(batch_unit_dim(
                    grid, p, 1, curr_x, curr_y, plane, ss_x, ss_y,
                ));
                y += TX_SIZE_HIGH_UNIT[ts];
                prev_ts = Some(ts);
            }
            if y0 > 0 {
                min_dim = min_dim.min(batch_prev_dim(
                    grid, p, 1, curr_x, y0 as u32, plane, ss_x, ss_y,
                ));
            }
            let nseg = if (x & 3) == 0 && x + 3 < x_range && min_dim >= 16 {
                4
            } else if (plane == 0 || x.is_multiple_of(2)) && x + 1 < x_range && min_dim >= 8 {
                2
            } else {
                1
            };
            let mut y = 0usize;
            while y < y_range {
                let (ts, len, level) = line[y];
                if len > 0 {
                    let (mblim, lim, hev) = lfi.lfthr[level as usize];
                    let center = origin + y * MI_SIZE * stride + x * MI_SIZE;
                    highbd::horizontal_n(
                        len as u32, buf, center, stride, mblim, lim, hev, bd, nseg,
                    );
                }
                y += TX_SIZE_HIGH_UNIT[ts];
            }
            x += nseg;
        }
    }
}

// ---- whole-frame entry -------------------------------------------------------------

/// The frame's reconstruction planes (u16 samples at every bit depth; strides
/// in samples). Buffers must cover the mi-aligned area (`mi_cols*4 x
/// mi_rows*4` luma samples, subsampled for chroma) — filter taps read up to 7
/// samples past a crop-interior edge, always within the transform units
/// adjacent to it.
pub struct LfFrameBuf<'a> {
    pub y: &'a mut [u16],
    pub y_stride: usize,
    pub u: &'a mut [u16],
    pub v: &'a mut [u16],
    pub uv_stride: usize,
    /// Luma CROP dims (the coded frame size; chroma dims derive by
    /// subsampling like the C `crop_widths[1]`).
    pub crop_width: u32,
    pub crop_height: u32,
    pub ss_x: usize,
    pub ss_y: usize,
    pub bd: i32,
}

/// `av1_loop_filter_frame_mt(..., partial_frame = 0, lpf_opt_level = 0)` with
/// one worker — i.e. `check_planes_to_loop_filter` (thread_common.h:324-344)
/// then `av1_loop_filter_frame_init` then `loop_filter_rows`
/// (thread_common.c:467-491): per 32-mi strip → plane → dir(vert, horz) →
/// 32-mi superblock column. The caller applies the decoder's outer gate
/// (`decodeframe.c:5408`: skip entirely unless `filter_level[0] ||
/// filter_level[1]`) — but `check_planes_to_loop_filter` re-enforces it
/// here, so an unconditional call is also faithful.
pub fn loop_filter_frame(
    buf: &mut LfFrameBuf,
    grid: &LfMiGrid,
    p: &LfParams,
    plane_start: usize,
    plane_end: usize,
) {
    // A `None` token is never polled, so this cannot fail; discarding the
    // `Ok(())` keeps the historical signature panic-free.
    let _ = loop_filter_frame_impl(buf, grid, p, plane_start, plane_end, None, false);
}

/// The encoder's `av1_loop_filter_frame_mt(..., lpf_opt_level = 1)` walk —
/// [`loop_filter_frame`] with the per-strip dispatch routed through
/// [`filter_block_plane_opt`]'s dual/quad batching (av1_loopfilter.c's
/// `USE_DUAL`/`USE_QUAD`), where `lpf_opt_level == 2` (joint chroma) is not
/// ported and chroma batches per-plane — C's `joint_filter_chroma = false`
/// arm.
///
/// **Caller contract — same as C's `lpf_opt_level`:** the batched walk runs
/// covered segments on the first segment's params, which is only exact when
/// every transform block inside a prediction block has the same size.
/// libaom itself enables this only when `is_inter_tx_size_search_level_one`
/// holds (encoder.h:4504) or `LPF_PICK_FROM_Q` makes it level 2; on
/// all-intra encodes the invariant holds unconditionally (a block codes one
/// uniform tx size), so this port routes encode-side calls here while the
/// decoder-facing [`loop_filter_frame`] / [`loop_filter_frame_stop`] keep
/// the `lpf_opt_level == 0` walk — exactly the split between
/// `decodeframe.c`'s `lpf_opt_level = 0` and `encoder.c`'s
/// `get_lpf_opt_level(&cpi->sf)`.
pub fn loop_filter_frame_opt(
    buf: &mut LfFrameBuf,
    grid: &LfMiGrid,
    p: &LfParams,
    plane_start: usize,
    plane_end: usize,
) {
    if buf.bd == 8 {
        // C runs the LOWBD `aom_lpf_*` u8 kernels at bd8 — the u16 highbd
        // kernels below are bit-identical at bd == 8 but ~2.5x the work.
        // Narrow to a u8 workspace, run the byte-proven u8 walk
        // (`loopfilter_lowbd_diff`), widen back. `min(255)` is a safety
        // net only: every bd8 recon sample is already < 256 (predictors
        // and the edge extension both produce in-range values).
        let mut y8 = crate::lowbd::narrow_u16_to_u8(buf.y);
        let mut u8p = crate::lowbd::narrow_u16_to_u8(buf.u);
        let mut v8 = crate::lowbd::narrow_u16_to_u8(buf.v);
        {
            let mut b8 = LfFrameBufU8 {
                y: &mut y8,
                y_stride: buf.y_stride,
                u: &mut u8p,
                v: &mut v8,
                uv_stride: buf.uv_stride,
                crop_width: buf.crop_width,
                crop_height: buf.crop_height,
                ss_x: buf.ss_x,
                ss_y: buf.ss_y,
            };
            loop_filter_frame_u8_opt(&mut b8, grid, p, plane_start, plane_end);
        }
        crate::lowbd::widen_u8_to_u16(&y8, buf.y);
        crate::lowbd::widen_u8_to_u16(&u8p, buf.u);
        crate::lowbd::widen_u8_to_u16(&v8, buf.v);
        return;
    }
    let _ = loop_filter_frame_impl(buf, grid, p, plane_start, plane_end, None, true);
}

/// [`loop_filter_frame_opt`] with a cooperative [`how_far::Pulse`] — the
/// encoder-side `lpf_opt` walk's counterpart of [`loop_filter_frame_pulse`].
pub fn loop_filter_frame_opt_pulse(
    buf: &mut LfFrameBuf,
    grid: &LfMiGrid,
    p: &LfParams,
    plane_start: usize,
    plane_end: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> Result<(), enough::StopReason> {
    loop_filter_frame_impl(buf, grid, p, plane_start, plane_end, pulse, true)
}

/// [`loop_filter_frame_opt`] with a cooperative [`enough::Stop`] token — the
/// encoder-side `lpf_opt` walk's counterpart of [`loop_filter_frame_stop`].
pub fn loop_filter_frame_opt_stop(
    buf: &mut LfFrameBuf,
    grid: &LfMiGrid,
    p: &LfParams,
    plane_start: usize,
    plane_end: usize,
    stop: Option<&dyn enough::Stop>,
) -> Result<(), enough::StopReason> {
    with_stop_pulse(stop, |pulse| {
        loop_filter_frame_opt_pulse(buf, grid, p, plane_start, plane_end, pulse)
    })
}

/// [`loop_filter_frame`] with a cooperative [`how_far::Pulse`] polled once per
/// 32-mi (128-pixel) superblock-row strip — the outermost loop of the walk, so
/// the poll costs one predictable branch per strip and cannot touch a pixel.
///
/// Exists because deblocking a whole frame is a single un-interruptible call
/// on the decoder's critical path: **26.9 ms** on a 4096x4096 frame, over the
/// 20 ms cancellation bar all by itself
/// (`benchmarks/decode_cancel_latency_2026-08-06.*`). Returns
/// `Err(StopReason)` with the frame left PARTIALLY filtered — the caller must
/// discard the reconstruction, which is what a cancelled decode does anyway.
pub fn loop_filter_frame_pulse(
    buf: &mut LfFrameBuf,
    grid: &LfMiGrid,
    p: &LfParams,
    plane_start: usize,
    plane_end: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> Result<(), enough::StopReason> {
    loop_filter_frame_impl(buf, grid, p, plane_start, plane_end, pulse, false)
}

/// [`loop_filter_frame`] with a cooperative [`enough::Stop`] token polled once
/// per 32-mi (128-pixel) superblock-row strip — delegates to
/// [`loop_filter_frame_pulse`] via [`how_far::StopOnly`].
pub fn loop_filter_frame_stop(
    buf: &mut LfFrameBuf,
    grid: &LfMiGrid,
    p: &LfParams,
    plane_start: usize,
    plane_end: usize,
    stop: Option<&dyn enough::Stop>,
) -> Result<(), enough::StopReason> {
    with_stop_pulse(stop, |pulse| {
        loop_filter_frame_pulse(buf, grid, p, plane_start, plane_end, pulse)
    })
}

fn with_stop_pulse<R>(
    stop: Option<&dyn enough::Stop>,
    f: impl FnOnce(Option<&dyn how_far::Pulse>) -> R,
) -> R {
    let wrapped = stop.map(how_far::StopOnly::borrowed);
    f(wrapped.as_ref().map(|w| w as &dyn how_far::Pulse))
}

/// Shared `loop_filter_rows` walk behind [`loop_filter_frame`],
/// [`loop_filter_frame_opt`] and [`loop_filter_frame_stop`]; `lpf_opt` picks
/// C's `lpf_opt_level > 0` batched traversal.
#[allow(clippy::too_many_arguments)]
fn loop_filter_frame_impl(
    buf: &mut LfFrameBuf,
    grid: &LfMiGrid,
    p: &LfParams,
    plane_start: usize,
    plane_end: usize,
    pulse: Option<&dyn how_far::Pulse>,
    lpf_opt: bool,
) -> Result<(), enough::StopReason> {
    // check_planes_to_loop_filter / set_planes_to_loop_filter.
    let planes_to_lf = [
        (p.filter_level[0] != 0 || p.filter_level[1] != 0) && plane_start == 0 && 0 < plane_end,
        p.filter_level_u != 0 && plane_start <= 1 && 1 < plane_end,
        p.filter_level_v != 0 && plane_start <= 2 && 2 < plane_end,
    ];
    // "If the luma plane is purposely not filtered, neither are the chroma
    // planes."
    if !planes_to_lf[0] && plane_start == 0 && 0 < plane_end {
        return Ok(());
    }
    if !planes_to_lf[0] && !planes_to_lf[1] && !planes_to_lf[2] {
        return Ok(());
    }

    let lfi = lf_frame_init(p, plane_start, plane_end);

    let uv_w = (buf.crop_width + buf.ss_x as u32) >> buf.ss_x;
    let uv_h = (buf.crop_height + buf.ss_y as u32) >> buf.ss_y;

    use how_far::prelude::*;
    pulse.check()?;
    let mut mi_row = 0usize;
    while (mi_row as i32) < grid.mi_rows {
        #[allow(clippy::needless_range_loop)]
        for plane in 0..3 {
            if !planes_to_lf[plane] {
                continue;
            }
            for dir in 0..2 {
                let mut mi_col = 0usize;
                while (mi_col as i32) < grid.mi_cols {
                    let (pb, stride, ss_x, ss_y, w, h): (
                        &mut [u16],
                        usize,
                        usize,
                        usize,
                        u32,
                        u32,
                    ) = match plane {
                        0 => (buf.y, buf.y_stride, 0, 0, buf.crop_width, buf.crop_height),
                        1 => (buf.u, buf.uv_stride, buf.ss_x, buf.ss_y, uv_w, uv_h),
                        _ => (buf.v, buf.uv_stride, buf.ss_x, buf.ss_y, uv_w, uv_h),
                    };
                    if lpf_opt {
                        filter_block_plane_opt(
                            dir, pb, stride, buf.bd, grid, p, &lfi, plane, ss_x, ss_y, w, h,
                            mi_row, mi_col,
                        );
                    } else {
                        filter_block_plane(
                            dir, pb, stride, buf.bd, grid, p, &lfi, plane, ss_x, ss_y, w, h,
                            mi_row, mi_col,
                        );
                    }
                    mi_col += MAX_MIB_SIZE;
                }
            }
        }
        pulse.step(1)?;
        mi_row += MAX_MIB_SIZE;
    }
    Ok(())
}

// ---- lowbd (bd8, u8 pixel) whole-frame entry -----------------------------------
//
// The bd8 "lowbd" decode pipeline stores reconstruction planes as `u8`. This is
// the additive twin of [`loop_filter_frame`] / [`filter_block_plane`] for `u8`
// planes with `bd` fixed at 8. Every per-edge derivation — [`set_lpf_parameters`],
// [`lf_frame_init`], the level/threshold tables, the strip/plane/dir walk order —
// is PIXEL-TYPE INDEPENDENT and REUSED VERBATIM (those functions read only the mi
// grid + params, never a pixel), so this path derives byte-for-byte the same
// `(tx_size, filter_length, level)` and the same edge set as the u16 path; only
// the kernel dispatch narrows to the u8 deblock ([`loopfilter::horizontal`] /
// [`loopfilter::vertical`], which are SIMD-dispatched at bd8). A bd8 sample is
// `< 256`, and the u8 and u16 kernels compute identical pixel values at bd == 8
// (`aom_dsp/loopfilter.c` lowbd vs `bd = 8` highbd — shift = 0, so the clamps,
// thresholds and rounding coincide; proven by `loopfilter_lowbd_diff` at both the
// KERNEL level, vs the REAL C lowbd kernels + the u16 port, AND the whole-FRAME
// level, `loop_filter_frame_u8` vs `loop_filter_frame` over synthetic frames).
// The highbd path above is byte-untouched, so the bd10/bd12 conformance path
// cannot regress.

/// The frame's reconstruction planes for the lowbd (bd8) path — `u8` samples,
/// strides in samples. The `u8` mirror of [`LfFrameBuf`] with `bd` fixed at 8.
pub struct LfFrameBufU8<'a> {
    pub y: &'a mut [u8],
    pub y_stride: usize,
    pub u: &'a mut [u8],
    pub v: &'a mut [u8],
    pub uv_stride: usize,
    /// Luma CROP dims (the coded frame size; chroma dims derive by subsampling).
    pub crop_width: u32,
    pub crop_height: u32,
    pub ss_x: usize,
    pub ss_y: usize,
}

/// `av1_filter_block_plane_vert`/`_horz` for one 32x32-mi superblock region of
/// one `u8` plane — the lowbd twin of [`filter_block_plane`], `bd` fixed at 8.
#[allow(clippy::too_many_arguments)]
fn filter_block_plane_u8(
    dir: usize,
    buf: &mut [u8],
    stride: usize,
    grid: &LfMiGrid,
    p: &LfParams,
    lfi: &LfInfo,
    plane: usize,
    ss_x: usize,
    ss_y: usize,
    plane_w: u32,
    plane_h: u32,
    mi_row: usize,
    mi_col: usize,
) {
    let plane_mi_rows = round_pot(grid.mi_rows, ss_y);
    let plane_mi_cols = round_pot(grid.mi_cols, ss_x);
    let y_range = (plane_mi_rows - ((mi_row >> ss_y) as i32)).min((MAX_MIB_SIZE >> ss_y) as i32);
    let x_range = (plane_mi_cols - ((mi_col >> ss_x) as i32)).min((MAX_MIB_SIZE >> ss_x) as i32);
    let (y_range, x_range) = (y_range as usize, x_range as usize);
    let x0 = (mi_col * MI_SIZE) >> ss_x;
    let y0 = (mi_row * MI_SIZE) >> ss_y;
    let origin = y0 * stride + x0;

    if dir == 0 {
        for y in 0..y_range {
            let mut x = 0usize;
            while x < x_range {
                let curr_x = (x0 + x * MI_SIZE) as u32;
                let curr_y = (y0 + y * MI_SIZE) as u32;
                let (ts, len, level) = set_lpf_parameters(
                    grid, p, lfi, VERT_EDGE, curr_x, curr_y, plane, ss_x, ss_y, plane_w, plane_h,
                );
                if len > 0 {
                    let (mblim, lim, hev) = lfi.lfthr[level as usize];
                    let center = origin + y * MI_SIZE * stride + x * MI_SIZE;
                    loopfilter::vertical(len as u32, buf, center, stride, mblim, lim, hev);
                }
                x += TX_SIZE_WIDE_UNIT[ts];
            }
        }
    } else {
        for x in 0..x_range {
            let mut y = 0usize;
            while y < y_range {
                let curr_x = (x0 + x * MI_SIZE) as u32;
                let curr_y = (y0 + y * MI_SIZE) as u32;
                let (ts, len, level) = set_lpf_parameters(
                    grid, p, lfi, 1, curr_x, curr_y, plane, ss_x, ss_y, plane_w, plane_h,
                );
                if len > 0 {
                    let (mblim, lim, hev) = lfi.lfthr[level as usize];
                    let center = origin + y * MI_SIZE * stride + x * MI_SIZE;
                    loopfilter::horizontal(len as u32, buf, center, stride, mblim, lim, hev);
                }
                y += TX_SIZE_HIGH_UNIT[ts];
            }
        }
    }
}

/// The `lpf_opt_level == 1` batched walk for `u8` planes — the lowbd twin of
/// [`filter_block_plane_opt`], identical structure with `u8` kernels and
/// `bd` fixed at 8. Same caller contract: exact only when every transform
/// block inside a prediction block has the same size.
#[allow(clippy::too_many_arguments)]
fn filter_block_plane_u8_opt(
    dir: usize,
    buf: &mut [u8],
    stride: usize,
    grid: &LfMiGrid,
    p: &LfParams,
    lfi: &LfInfo,
    plane: usize,
    ss_x: usize,
    ss_y: usize,
    plane_w: u32,
    plane_h: u32,
    mi_row: usize,
    mi_col: usize,
) {
    // Crop-derived mi dims like the u16 opt walk — see its note.
    let (plane_mi_rows, plane_mi_cols) = if plane == 0 {
        (
            (plane_h + MI_SIZE as u32 - 1) >> MI_SIZE_LOG2,
            (plane_w + MI_SIZE as u32 - 1) >> MI_SIZE_LOG2,
        )
    } else {
        (
            round_pot(
                (((plane_h << ss_y) + MI_SIZE as u32 - 1) >> MI_SIZE_LOG2) as i32,
                ss_y,
            ) as u32,
            round_pot(
                (((plane_w << ss_x) + MI_SIZE as u32 - 1) >> MI_SIZE_LOG2) as i32,
                ss_x,
            ) as u32,
        )
    };
    let y_range = ((plane_mi_rows as i32) - ((mi_row >> ss_y) as i32))
        .min((MAX_MIB_SIZE >> ss_y) as i32)
        .max(0) as usize;
    let x_range = ((plane_mi_cols as i32) - ((mi_col >> ss_x) as i32))
        .min((MAX_MIB_SIZE >> ss_x) as i32)
        .max(0) as usize;
    let x0 = (mi_col * MI_SIZE) >> ss_x;
    let y0 = (mi_row * MI_SIZE) >> ss_y;
    let origin = y0 * stride + x0;

    let mut line = [(0usize, 0u8, 0u8); MAX_MIB_SIZE];

    if dir == 0 {
        let mut y = 0usize;
        while y < y_range {
            let curr_y = (y0 + y * MI_SIZE) as u32;
            let mut min_dim = usize::MAX;
            let mut x = 0usize;
            let mut prev_ts = None;
            while x < x_range {
                let curr_x = (x0 + x * MI_SIZE) as u32;
                let (ts, len, level) = set_lpf_parameters_opt(
                    grid, p, lfi, VERT_EDGE, curr_x, curr_y, plane, ss_x, ss_y, prev_ts,
                );
                line[x] = (ts, len, level);
                min_dim = min_dim.min(batch_unit_dim(
                    grid, p, VERT_EDGE, curr_x, curr_y, plane, ss_x, ss_y,
                ));
                x += TX_SIZE_WIDE_UNIT[ts];
                prev_ts = Some(ts);
            }
            if x0 > 0 {
                min_dim = min_dim.min(batch_prev_dim(
                    grid, p, VERT_EDGE, x0 as u32, curr_y, plane, ss_x, ss_y,
                ));
            }
            let nseg = if (y & 3) == 0 && y + 3 < y_range && min_dim >= 16 {
                4
            } else if (plane == 0 || y.is_multiple_of(2)) && y + 1 < y_range && min_dim >= 8 {
                2
            } else {
                1
            };
            let mut x = 0usize;
            while x < x_range {
                let (ts, len, level) = line[x];
                if len > 0 {
                    let (mblim, lim, hev) = lfi.lfthr[level as usize];
                    let center = origin + y * MI_SIZE * stride + x * MI_SIZE;
                    loopfilter::vertical_n(len as u32, buf, center, stride, mblim, lim, hev, nseg);
                }
                x += TX_SIZE_WIDE_UNIT[ts];
            }
            y += nseg;
        }
    } else {
        let mut x = 0usize;
        while x < x_range {
            let curr_x = (x0 + x * MI_SIZE) as u32;
            let mut min_dim = usize::MAX;
            let mut y = 0usize;
            let mut prev_ts = None;
            while y < y_range {
                let curr_y = (y0 + y * MI_SIZE) as u32;
                let (ts, len, level) = set_lpf_parameters_opt(
                    grid, p, lfi, 1, curr_x, curr_y, plane, ss_x, ss_y, prev_ts,
                );
                line[y] = (ts, len, level);
                min_dim = min_dim.min(batch_unit_dim(
                    grid, p, 1, curr_x, curr_y, plane, ss_x, ss_y,
                ));
                y += TX_SIZE_HIGH_UNIT[ts];
                prev_ts = Some(ts);
            }
            if y0 > 0 {
                min_dim = min_dim.min(batch_prev_dim(
                    grid, p, 1, curr_x, y0 as u32, plane, ss_x, ss_y,
                ));
            }
            let nseg = if (x & 3) == 0 && x + 3 < x_range && min_dim >= 16 {
                4
            } else if (plane == 0 || x.is_multiple_of(2)) && x + 1 < x_range && min_dim >= 8 {
                2
            } else {
                1
            };
            let mut y = 0usize;
            while y < y_range {
                let (ts, len, level) = line[y];
                if len > 0 {
                    let (mblim, lim, hev) = lfi.lfthr[level as usize];
                    let center = origin + y * MI_SIZE * stride + x * MI_SIZE;
                    loopfilter::horizontal_n(
                        len as u32, buf, center, stride, mblim, lim, hev, nseg,
                    );
                }
                y += TX_SIZE_HIGH_UNIT[ts];
            }
            x += nseg;
        }
    }
}

/// Lowbd (bd8, `u8` planes) whole-frame deblock — the additive twin of
/// [`loop_filter_frame`]. See the module-level lowbd note above: the walk +
/// per-edge derivation are shared verbatim; only the kernel dispatch narrows to
/// `u8`. Byte-identical to [`loop_filter_frame`] run on the same pixels widened
/// to `u16` (`loopfilter_lowbd_diff`).
pub fn loop_filter_frame_u8(
    buf: &mut LfFrameBufU8,
    grid: &LfMiGrid,
    p: &LfParams,
    plane_start: usize,
    plane_end: usize,
) {
    let _ = loop_filter_frame_u8_stop(buf, grid, p, plane_start, plane_end, None);
}

/// The encoder's `lpf_opt_level == 1` walk for `u8` planes — the lowbd twin
/// of [`loop_filter_frame_opt`], routing each strip through
/// [`filter_block_plane_u8_opt`]'s dual/quad batching. Same caller contract:
/// exact only under uniform-tx grids (all-intra encodes unconditionally).
pub fn loop_filter_frame_u8_opt(
    buf: &mut LfFrameBufU8,
    grid: &LfMiGrid,
    p: &LfParams,
    plane_start: usize,
    plane_end: usize,
) {
    let _ = loop_filter_frame_u8_impl(buf, grid, p, plane_start, plane_end, None, true);
}

/// [`loop_filter_frame_u8_opt`] with a cooperative [`how_far::Pulse`] — the
/// encoder-side `lpf_opt` walk's counterpart of [`loop_filter_frame_u8_pulse`].
pub fn loop_filter_frame_u8_opt_pulse(
    buf: &mut LfFrameBufU8,
    grid: &LfMiGrid,
    p: &LfParams,
    plane_start: usize,
    plane_end: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> Result<(), enough::StopReason> {
    loop_filter_frame_u8_impl(buf, grid, p, plane_start, plane_end, pulse, true)
}

/// [`loop_filter_frame_u8_opt`] with a cooperative [`enough::Stop`] token — the
/// encoder-side `lpf_opt` walk's counterpart of [`loop_filter_frame_u8_stop`].
pub fn loop_filter_frame_u8_opt_stop(
    buf: &mut LfFrameBufU8,
    grid: &LfMiGrid,
    p: &LfParams,
    plane_start: usize,
    plane_end: usize,
    stop: Option<&dyn enough::Stop>,
) -> Result<(), enough::StopReason> {
    with_stop_pulse(stop, |pulse| {
        loop_filter_frame_u8_opt_pulse(buf, grid, p, plane_start, plane_end, pulse)
    })
}

/// [`loop_filter_frame_u8`] with a cooperative [`how_far::Pulse`] polled once
/// per 32-mi strip — the lowbd twin of [`loop_filter_frame_pulse`], and the one
/// the bd8 decode path (every 8-bit stream) actually takes.
pub fn loop_filter_frame_u8_pulse(
    buf: &mut LfFrameBufU8,
    grid: &LfMiGrid,
    p: &LfParams,
    plane_start: usize,
    plane_end: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> Result<(), enough::StopReason> {
    loop_filter_frame_u8_impl(buf, grid, p, plane_start, plane_end, pulse, false)
}

/// [`loop_filter_frame_u8`] with a cooperative [`enough::Stop`] token polled
/// once per 32-mi strip — delegates to [`loop_filter_frame_u8_pulse`] via
/// [`how_far::StopOnly`].
pub fn loop_filter_frame_u8_stop(
    buf: &mut LfFrameBufU8,
    grid: &LfMiGrid,
    p: &LfParams,
    plane_start: usize,
    plane_end: usize,
    stop: Option<&dyn enough::Stop>,
) -> Result<(), enough::StopReason> {
    with_stop_pulse(stop, |pulse| {
        loop_filter_frame_u8_pulse(buf, grid, p, plane_start, plane_end, pulse)
    })
}

/// Shared walk behind [`loop_filter_frame_u8`], [`loop_filter_frame_u8_opt`]
/// and [`loop_filter_frame_u8_stop`]; `lpf_opt` picks C's `lpf_opt_level > 0`
/// batched traversal.
#[allow(clippy::too_many_arguments)]
fn loop_filter_frame_u8_impl(
    buf: &mut LfFrameBufU8,
    grid: &LfMiGrid,
    p: &LfParams,
    plane_start: usize,
    plane_end: usize,
    pulse: Option<&dyn how_far::Pulse>,
    lpf_opt: bool,
) -> Result<(), enough::StopReason> {
    let planes_to_lf = [
        (p.filter_level[0] != 0 || p.filter_level[1] != 0) && plane_start == 0 && 0 < plane_end,
        p.filter_level_u != 0 && plane_start <= 1 && 1 < plane_end,
        p.filter_level_v != 0 && plane_start <= 2 && 2 < plane_end,
    ];
    if !planes_to_lf[0] && plane_start == 0 && 0 < plane_end {
        return Ok(());
    }
    if !planes_to_lf[0] && !planes_to_lf[1] && !planes_to_lf[2] {
        return Ok(());
    }

    let lfi = lf_frame_init(p, plane_start, plane_end);

    let uv_w = (buf.crop_width + buf.ss_x as u32) >> buf.ss_x;
    let uv_h = (buf.crop_height + buf.ss_y as u32) >> buf.ss_y;

    use how_far::prelude::*;
    pulse.check()?;
    let mut mi_row = 0usize;
    while (mi_row as i32) < grid.mi_rows {
        #[allow(clippy::needless_range_loop)]
        for plane in 0..3 {
            if !planes_to_lf[plane] {
                continue;
            }
            for dir in 0..2 {
                let mut mi_col = 0usize;
                while (mi_col as i32) < grid.mi_cols {
                    let (pb, stride, ss_x, ss_y, w, h): (&mut [u8], usize, usize, usize, u32, u32) =
                        match plane {
                            0 => (buf.y, buf.y_stride, 0, 0, buf.crop_width, buf.crop_height),
                            1 => (buf.u, buf.uv_stride, buf.ss_x, buf.ss_y, uv_w, uv_h),
                            _ => (buf.v, buf.uv_stride, buf.ss_x, buf.ss_y, uv_w, uv_h),
                        };
                    if lpf_opt {
                        filter_block_plane_u8_opt(
                            dir, pb, stride, grid, p, &lfi, plane, ss_x, ss_y, w, h, mi_row, mi_col,
                        );
                    } else {
                        filter_block_plane_u8(
                            dir, pb, stride, grid, p, &lfi, plane, ss_x, ss_y, w, h, mi_row, mi_col,
                        );
                    }
                    mi_col += MAX_MIB_SIZE;
                }
            }
        }
        pulse.step(1)?;
        mi_row += MAX_MIB_SIZE;
    }
    Ok(())
}

#[cfg(test)]
mod geometry_agreement {
    //! These `common_data.h` geometry tables are hand transcriptions that also
    //! exist in other modules of this port (tx_size_wide alone has 5 copies). A single wrong entry does
    //! not crash and does not fail a build — it silently produces a wrong-sized
    //! block, transform or context in THIS module's code paths only. Pin the
    //! copy to the port's one derivation, `aom_dsp::blocksize`, which is itself
    //! structurally checked against the `enums.h` construction rule.

    #[test]
    fn matches_the_ports_single_derivation() {
        crate::assert_geometry_agrees!(
            super::BLOCK_SIZE_WIDE => crate::blocksize::BLOCK_SIZE_WIDE,
            super::BLOCK_SIZE_HIGH => crate::blocksize::BLOCK_SIZE_HIGH,
            super::TX_SIZE_WIDE => crate::blocksize::TX_SIZE_WIDE,
            super::TX_SIZE_HIGH => crate::blocksize::TX_SIZE_HIGH,
            super::TX_SIZE_WIDE_UNIT => crate::blocksize::TX_SIZE_WIDE_UNIT,
            super::TX_SIZE_HIGH_UNIT => crate::blocksize::TX_SIZE_HIGH_UNIT,
        );
    }
}

#[cfg(test)]
mod stop_compat {
    use super::*;

    struct CancelImmediately;
    impl enough::Stop for CancelImmediately {
        fn check(&self) -> Result<(), enough::StopReason> {
            Err(enough::StopReason::Cancelled)
        }
    }

    #[test]
    fn loop_filter_frame_stop_accepts_dyn_stop_and_cancels() {
        let mi_cols = 16usize;
        let mi_rows = 16usize;
        let mi = vec![LfMi::default(); mi_cols * mi_rows];
        let grid = LfMiGrid {
            mi: &mi,
            stride: mi_cols,
            mi_rows: mi_rows as i32,
            mi_cols: mi_cols as i32,
        };
        let p = LfParams {
            filter_level: [12, 12],
            ..Default::default()
        };
        let mut y = vec![128u16; 64 * 64];
        let mut u = vec![128u16; 32 * 32];
        let mut v = vec![128u16; 32 * 32];
        let mut buf = LfFrameBuf {
            y: &mut y,
            y_stride: 64,
            u: &mut u,
            v: &mut v,
            uv_stride: 32,
            crop_width: 64,
            crop_height: 64,
            ss_x: 1,
            ss_y: 1,
            bd: 8,
        };
        let stop: &dyn enough::Stop = &CancelImmediately;
        assert_eq!(
            loop_filter_frame_stop(&mut buf, &grid, &p, 0, 3, Some(stop)),
            Err(enough::StopReason::Cancelled)
        );
        assert_eq!(
            loop_filter_frame_opt_stop(&mut buf, &grid, &p, 0, 3, Some(stop)),
            Err(enough::StopReason::Cancelled)
        );
        let ok_stop: &dyn enough::Stop = &enough::Unstoppable;
        assert_eq!(
            loop_filter_frame_stop(&mut buf, &grid, &p, 0, 3, Some(ok_stop)),
            Ok(())
        );

        let mut y8 = vec![128u8; 64 * 64];
        let mut u8p = vec![128u8; 32 * 32];
        let mut v8 = vec![128u8; 32 * 32];
        let mut buf8 = LfFrameBufU8 {
            y: &mut y8,
            y_stride: 64,
            u: &mut u8p,
            v: &mut v8,
            uv_stride: 32,
            crop_width: 64,
            crop_height: 64,
            ss_x: 1,
            ss_y: 1,
        };
        assert_eq!(
            loop_filter_frame_u8_stop(&mut buf8, &grid, &p, 0, 3, Some(stop)),
            Err(enough::StopReason::Cancelled)
        );
        assert_eq!(
            loop_filter_frame_u8_opt_stop(&mut buf8, &grid, &p, 0, 3, Some(stop)),
            Err(enough::StopReason::Cancelled)
        );
        assert_eq!(
            loop_filter_frame_u8_stop(&mut buf8, &grid, &p, 0, 3, Some(ok_stop)),
            Ok(())
        );
    }
}
