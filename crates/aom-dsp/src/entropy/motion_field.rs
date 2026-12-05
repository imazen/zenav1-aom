//! AV1 temporal motion-field projection shared by the encoder and decoder.

use super::dv_ref::{get_mv_projection, TplMvRef, MAX_FRAME_DISTANCE};
use super::partition::get_relative_dist;

/// One 8x8 cell of a stored frame's motion grid (C `MV_REF`): the reference
/// frame (`-1` = `NONE_FRAME` — intra / OOB-mv / backward-ref cells) and the
/// stored MV in 1/8-pel. Written per block by `av1_copy_frame_mvs`' rule and
/// consumed by the temporal motion-field projection
/// (`av1_setup_motion_field`) of LATER frames that reference this one.
#[derive(Clone, Copy, Debug)]
pub struct MvRefCell {
    /// Motion-vector row component in 1/8-pel units.
    pub row: i16,
    /// Motion-vector column component in 1/8-pel units.
    pub col: i16,
    /// `MV_REFERENCE_FRAME` (`LAST=1..ALTREF=7`), `-1` = none.
    pub ref_frame: i8,
}

impl Default for MvRefCell {
    fn default() -> Self {
        MvRefCell {
            row: 0,
            col: 0,
            ref_frame: -1,
        }
    }
}

/// The inputs a decoded reference contributes to temporal MV projection.
#[derive(Clone, Copy)]
pub struct MotionFieldReference<'a> {
    pub order_hint: i32,
    pub ref_order_hints: [i32; 8],
    pub mvs: &'a [MvRefCell],
    pub mi_rows: i32,
    pub mi_cols: i32,
    pub intra_only: bool,
}

/// Save one coded block's pre-clamp motion for later temporal predictions.
pub fn store_frame_mvs(
    cells: &mut [MvRefCell],
    mi_cols: i32,
    (row, col): (i32, i32),
    (height, width): (i32, i32),
    refs: [i32; 2],
    mvs: [(i32, i32); 2],
    ref_side: &[i8; 8],
) {
    const REFMVS_LIMIT: i32 = (1 << 12) - 1;
    let mut cell = MvRefCell::default();
    for (reference, (row, col)) in refs.into_iter().zip(mvs) {
        if reference > 0
            && ref_side[reference as usize] == 0
            && row.abs() <= REFMVS_LIMIT
            && col.abs() <= REFMVS_LIMIT
        {
            cell = MvRefCell {
                row: row as i16,
                col: col as i16,
                ref_frame: reference as i8,
            };
        }
    }
    let stride = ((mi_cols + 1) >> 1) as usize;
    let base_col = (col >> 1) as usize;
    let base_row = (row >> 1) as usize;
    let cols = ((width + 1) >> 1) as usize;
    let rows = ((height + 1) >> 1) as usize;
    for row in base_row..base_row + rows {
        let start = row * stride + base_col;
        cells[start..start + cols].fill(cell);
    }
}

/// `get_block_position` (mvref_common.c:881): map a projected MV at 8x8 cell
/// `(blk_row, blk_col)` to the tpl-grid cell it lands in, bounded by the frame
/// and a +-64px horizontal / 0px vertical window around the source cell.
fn get_block_position(
    mi_rows: i32,
    mi_cols: i32,
    blk_row: i32,
    blk_col: i32,
    mv_row: i32,
    mv_col: i32,
    sign_bias: i32,
) -> Option<(i32, i32)> {
    const MAX_OFFSET_WIDTH: i32 = 64;
    const MAX_OFFSET_HEIGHT: i32 = 0;
    let base_blk_row = (blk_row >> 3) << 3;
    let base_blk_col = (blk_col >> 3) << 3;
    let row_offset = if mv_row >= 0 {
        mv_row >> 6 // 4 + MI_SIZE_LOG2
    } else {
        -((-mv_row) >> 6)
    };
    let col_offset = if mv_col >= 0 {
        mv_col >> 6
    } else {
        -((-mv_col) >> 6)
    };
    let row = if sign_bias == 1 {
        blk_row - row_offset
    } else {
        blk_row + row_offset
    };
    let col = if sign_bias == 1 {
        blk_col - col_offset
    } else {
        blk_col + col_offset
    };
    if row < 0 || row >= (mi_rows >> 1) || col < 0 || col >= (mi_cols >> 1) {
        return None;
    }
    if row < base_blk_row - (MAX_OFFSET_HEIGHT >> 3)
        || row >= base_blk_row + 8 + (MAX_OFFSET_HEIGHT >> 3)
        || col < base_blk_col - (MAX_OFFSET_WIDTH >> 3)
        || col >= base_blk_col + 8 + (MAX_OFFSET_WIDTH >> 3)
    {
        return None;
    }
    Some((row, col))
}

/// `motion_field_projection` (mvref_common.c:920): project one start frame's
/// stored 8x8 MV grid into the current frame's temporal field. Returns true
/// when the start frame was usable (C's ref_stamp accounting).
fn motion_field_projection(
    order_hint_bits_minus_1: i32,
    cur_order_hint: i32,
    mi_rows: i32,
    mi_cols: i32,
    slot: &MotionFieldReference<'_>,
    dir: i32,
    cells: &mut [TplMvRef],
    stride: usize,
) -> bool {
    // KEY_FRAME / INTRA_ONLY_FRAME store no motion.
    if slot.intra_only {
        return false;
    }
    if slot.mi_rows != mi_rows || slot.mi_cols != mi_cols {
        return false;
    }
    let start_oh = slot.order_hint;
    let mut start_to_cur =
        get_relative_dist(true, order_hint_bits_minus_1, start_oh, cur_order_hint);
    let mut ref_offset = [0i32; 8];
    for rf in 1..=7usize {
        ref_offset[rf] = get_relative_dist(
            true,
            order_hint_bits_minus_1,
            start_oh,
            slot.ref_order_hints[rf],
        );
    }
    if dir == 2 {
        start_to_cur = -start_to_cur;
    }
    let mvs_rows = ((mi_rows + 1) >> 1) as usize;
    let mvs_cols = ((mi_cols + 1) >> 1) as usize;
    for blk_row in 0..mvs_rows as i32 {
        for blk_col in 0..mvs_cols as i32 {
            let cell = slot.mvs[blk_row as usize * mvs_cols + blk_col as usize];
            if cell.ref_frame <= 0 {
                continue;
            }
            let rfo = ref_offset[cell.ref_frame as usize];
            if !(rfo.abs() <= MAX_FRAME_DISTANCE
                && rfo > 0
                && start_to_cur.abs() <= MAX_FRAME_DISTANCE)
            {
                continue;
            }
            let (pr, pc) = get_mv_projection(cell.row as i32, cell.col as i32, start_to_cur, rfo);
            if let Some((mi_r, mi_c)) =
                get_block_position(mi_rows, mi_cols, blk_row, blk_col, pr, pc, dir >> 1)
            {
                cells[mi_r as usize * stride + mi_c as usize] = TplMvRef {
                    row: cell.row,
                    col: cell.col,
                    ref_frame_offset: rfo as i16,
                    valid: true,
                };
            }
        }
    }
    true
}

/// `av1_setup_motion_field` (mvref_common.c:1015): build the current frame's
/// temporal motion field from up to `MFMV_STACK_SIZE` (3) projected
/// references, in C's fixed order (LAST unless it is the GOLDEN overlay,
/// then future BWDREF/ALTREF2/ALTREF, then LAST2). Call with order hints enabled.
pub fn setup_motion_field(
    order_hint_bits_minus_1: i32,
    cur_oh: i32,
    mi_rows: i32,
    mi_cols: i32,
    bound: &[Option<MotionFieldReference<'_>>; 7],
) -> Vec<TplMvRef> {
    let stride = ((mi_cols + 1) >> 1) as usize;
    let rows = ((mi_rows + 1) >> 1) as usize;
    let mut cells = vec![TplMvRef::default(); rows * stride];
    let ref_oh: [i32; 7] = std::array::from_fn(|i| bound[i].as_ref().map_or(0, |s| s.order_hint));
    let mut project = |reference: usize, dir| {
        bound[reference].as_ref().is_some_and(|slot| {
            motion_field_projection(
                order_hint_bits_minus_1,
                cur_oh,
                mi_rows,
                mi_cols,
                slot,
                dir,
                &mut cells,
                stride,
            )
        })
    };
    let mut ref_stamp = 2; // MFMV_STACK_SIZE - 1
    if let Some(last) = bound[0].as_ref() {
        // LAST's own ALTREF order hint equals our GOLDEN's for an overlay.
        if last.ref_order_hints[7] != ref_oh[3] {
            project(0, 2);
        }
        ref_stamp -= 1;
    }
    for reference in [4, 5, 6] {
        if reference == 6 && ref_stamp < 0 {
            break;
        }
        if get_relative_dist(true, order_hint_bits_minus_1, ref_oh[reference], cur_oh) > 0
            && project(reference, 0)
        {
            ref_stamp -= 1;
        }
    }
    if ref_stamp >= 0 {
        project(1, 2);
    }
    cells
}
