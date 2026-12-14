//! TPL's source and reference block analysis.

use aom_dsp::entropy::partition::intra_avail;
use aom_dsp::quant::{Dequants, Quants, av1_build_quantizer, set_q_index};
use aom_dsp::transform::inv_txfm2d::av1_inverse_transform_add_into;
use enough::StopReason;
use smallvec::SmallVec;

use crate::inter_frame::RefFrame;
use crate::inter_partition::InterPartitionModel;
use crate::intrabc_search::{SiteCfg, get_fullmv_from_mv};
use crate::rdopt_mv::Mv;
use crate::{QuantKind, QuantParams, XformQuantScratch, xform_quant_into};

use super::{
    INTER_REFS_PER_FRAME, TPL_DEP_COST_SCALE_LOG2, TplDepFrame, TplDepStats,
    highbd_tpl_get_satd_cost, is_alike_mv, rate_estimator,
};

const BLOCK_PIXELS: usize = 16;
const BLOCK_16X16: usize = 6;
const TX_16X16: usize = 2;
const DCT_DCT: usize = 0;
const COMPOUND_REFERENCE_PAIRS: [[usize; 2]; 3] = [[0, 4], [0, 6], [3, 6]];

/// Speed and quantization settings for one TPL analysis frame. The GOP
/// planner supplies the analysis qindex and its two RD multipliers.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct TplAnalysisConfig {
    pub(crate) bit_depth: u8,
    pub(crate) speed: i32,
    pub(crate) qindex: i32,
    pub(crate) rdmult: i32,
    base_rdmult: i32,
    pub(crate) allow_high_precision_mv: bool,
    pub(crate) skip_sad_rows: bool,
    pub(crate) search_method: SiteCfg,
    pub(crate) mesh_threshold: i64,
    pub(crate) reduce_first_step_size: usize,
    sb_size: usize,
    enable_intra_edge_filter: bool,
    pub(crate) use_previous_group_reference: bool,
    pub(crate) motion_cdfs: crate::inter_costs::MotionVectorCdfs,
}

impl TplAnalysisConfig {
    /// Use the single-tile GOOD presets for TPL analysis. The reference list
    /// must be pruned by the caller using the GOP's reference mapping.
    pub fn good(
        (width, height): (usize, usize),
        bit_depth: u8,
        speed: i32,
        qindex: i32,
        (rdmult, base_rdmult): (i32, i32),
        (allow_high_precision_mv, sb_128, enable_intra_edge_filter): (bool, bool, bool),
        screen: bool,
    ) -> Self {
        let hd = width.min(height) >= 720;
        let search_method = match speed {
            2 if !hd && qindex > 170 => SiteCfg::ClampedDiamond,
            2.. => SiteCfg::Diamond,
            1 if !hd && qindex > 170 => SiteCfg::ClampedDiamond,
            1 if hd => SiteCfg::Diamond,
            _ => SiteCfg::Nstep8Pt,
        };
        Self {
            bit_depth,
            speed,
            qindex,
            rdmult,
            base_rdmult,
            allow_high_precision_mv,
            skip_sad_rows: hd,
            search_method,
            mesh_threshold: if screen { 1 << 21 } else { 1 << 26 },
            reduce_first_step_size: if speed >= 3 { 6 } else { 0 },
            sb_size: if sb_128 { 15 } else { 12 },
            enable_intra_edge_filter,
            use_previous_group_reference: false,
            motion_cdfs: Default::default(),
        }
    }
}

struct Plane {
    source: Vec<u16>,
    recon: Vec<u16>,
    stride: usize,
    w: usize,
    h: usize,
}

impl Plane {
    fn new(source: &[u16], stride: usize, w: usize, h: usize, (bw, bh): (usize, usize)) -> Self {
        if w == 0 || h == 0 {
            return Self {
                source: Vec::new(),
                recon: Vec::new(),
                stride: 0,
                w,
                h,
            };
        }
        let padded_w = w.next_multiple_of(bw);
        let padded_h = h.next_multiple_of(bh);
        let mut padded = vec![0; padded_w * padded_h];
        for (y, row) in padded.chunks_exact_mut(padded_w).enumerate() {
            let off = y.min(h - 1) * stride;
            row[..w].copy_from_slice(&source[off..off + w]);
            row[w..].fill(source[off + w - 1]);
        }
        Self {
            source: padded,
            recon: vec![0; padded_w * padded_h],
            stride: padded_w,
            w,
            h,
        }
    }
}

/// Run the TPL block walk with source and TPL reconstruction for each named
/// reference. The frame's reference-map indices are supplied by the GOP walk
/// before it propagates dependencies. GOOD speeds 0 and 1 also search the
/// compound reference pairs used by TPL.
pub fn analyze_single_reference_frame(
    source: &RefFrame,
    references: [Option<(&RefFrame, &RefFrame)>; INTER_REFS_PER_FRAME],
    config: &TplAnalysisConfig,
    stop: Option<&dyn enough::Stop>,
) -> Result<(TplDepFrame, RefFrame), StopReason> {
    crate::with_stop_pulse(stop, |pulse| {
        analyze_single_reference_frame_pulse(source, references, config, pulse)
    })
}

/// [`analyze_single_reference_frame`] with a cooperative [`how_far::Pulse`]
/// token.
pub fn analyze_single_reference_frame_pulse(
    source: &RefFrame,
    references: [Option<(&RefFrame, &RefFrame)>; INTER_REFS_PER_FRAME],
    config: &TplAnalysisConfig,
    stop: Option<&dyn how_far::Pulse>,
) -> Result<(TplDepFrame, RefFrame), StopReason> {
    let (w, h) = (source.width, source.height);
    let ss_x = usize::from(source.width_uv != 0 && source.width_uv < w);
    let ss_y = usize::from(source.height_uv != 0 && source.height_uv < h);
    let mi_cols = w.next_multiple_of(8) / 4;
    let mi_rows = h.next_multiple_of(8) / 4;
    let num_planes = if source.width_uv == 0 { 1 } else { 3 };
    let mut planes = [
        Plane::new(&source.y, source.stride, w, h, (BLOCK_PIXELS, BLOCK_PIXELS)),
        Plane::new(
            &source.u,
            source.stride_uv,
            source.width_uv,
            source.height_uv,
            (BLOCK_PIXELS >> ss_x, BLOCK_PIXELS >> ss_y),
        ),
        Plane::new(
            &source.v,
            source.stride_uv,
            source.width_uv,
            source.height_uv,
            (BLOCK_PIXELS >> ss_x, BLOCK_PIXELS >> ss_y),
        ),
    ];
    let models = references.map(|reference| {
        reference.map(|(src, _)| {
            InterPartitionModel::new(src, config.speed, config.allow_high_precision_mv)
        })
    });
    let motion_costs = config.motion_cdfs.costs(if config.allow_high_precision_mv {
        crate::intrabc_search::MV_SUBPEL_HIGH
    } else {
        crate::intrabc_search::MV_SUBPEL_LOW
    });
    let mut quant = Quants::zeroed();
    let mut dequant = Dequants::zeroed();
    av1_build_quantizer(config.bit_depth, 0, 0, 0, 0, 0, &mut quant, &mut dequant, 0);
    let rows = set_q_index(&quant, &dequant, config.qindex as usize, 0);
    let qp = QuantParams::from_plane_rows(&rows, QuantKind::Fp, config.bit_depth, false);
    let stride = w.next_multiple_of(128) / BLOCK_PIXELS;
    let height = h.next_multiple_of(128) / BLOCK_PIXELS;
    let blank = TplDepStats {
        ref_frame_index: [-1; 2],
        mv: [Mv::INVALID; INTER_REFS_PER_FRAME],
        ..TplDepStats::default()
    };
    let mut stats = vec![blank; stride * height];
    let mut work = TplBlockScratch::default();
    for row in 0..h.div_ceil(BLOCK_PIXELS) {
        if let Some(stop) = stop {
            stop.check()?;
        }
        for col in 0..w.div_ceil(BLOCK_PIXELS) {
            let (y, x) = (row * BLOCK_PIXELS, col * BLOCK_PIXELS);
            let mut cell = blank;
            let mut intra_cost = i32::MAX;
            let mut intra_mode = 0;
            let max_mode = if config.speed >= 3 { 3 } else { 13 };
            extend_left_for_tpl(&mut planes[0], (y, x), BLOCK_PIXELS);
            for mode in 0..max_mode {
                work.intra(&planes[0], config, (y, x), (0, 0), (mi_rows, mi_cols), mode);
                let cost = work.satd(&planes[0], (y, x));
                if cost < intra_cost {
                    intra_mode = mode;
                    intra_cost = cost;
                }
            }
            let mut selected = None;
            let mut inter_cost = i32::MAX;
            for (index, reference) in references.iter().enumerate() {
                let (Some((src_ref, rec_ref)), Some(model)) = (reference, &models[index]) else {
                    continue;
                };
                let mv = search_reference(
                    model,
                    &planes[0],
                    (y, x),
                    (&stats, stride),
                    index,
                    &motion_costs,
                    config,
                );
                cell.mv[index] = Mv::new(mv.0 as i16, mv.1 as i16);
                work.inter(src_ref, 0, (y, x), (0, 0), mv, config.bit_depth);
                let cost = work.satd(&planes[0], (y, x));
                cell.pred_error[index] = i64::from(cost.max(1));
                if cost < inter_cost
                    && (!config.use_previous_group_reference || !std::ptr::eq(*src_ref, *rec_ref))
                {
                    inter_cost = cost;
                    selected = Some((index, mv));
                }
            }
            let mut compound = None;
            if config.speed < 2 {
                for indices @ [first, second] in COMPOUND_REFERENCE_PAIRS {
                    let (Some((src0, rec0)), Some((src1, rec1))) =
                        (references[first], references[second])
                    else {
                        continue;
                    };
                    if config.use_previous_group_reference
                        && (std::ptr::eq(src0, rec0) || std::ptr::eq(src1, rec1))
                    {
                        continue;
                    }
                    let initial = indices.map(|index| {
                        let mv = cell.mv[index];
                        (i32::from(mv.row), i32::from(mv.col))
                    });
                    let pair = [src0, src1];
                    let Some(vectors) = crate::inter_me::refine_compound_vectors(
                        initial,
                        true,
                        0,
                        |side, vectors| {
                            let other = 1 - side;
                            work.inter(
                                pair[other],
                                0,
                                (y, x),
                                (0, 0),
                                vectors[other],
                                config.bit_depth,
                            );
                            Some(models[indices[side]].as_ref()?.tpl_compound_mv(
                                &planes[0].source,
                                planes[0].stride,
                                (y, x),
                                vectors[side],
                                initial[side],
                                &motion_costs,
                                config,
                                &work.pred,
                            ))
                        },
                    ) else {
                        continue;
                    };
                    work.compound(pair, 0, (y, x), (0, 0), vectors, config.bit_depth);
                    let cost = work.satd(&planes[0], (y, x));
                    if cost < inter_cost {
                        inter_cost = cost;
                        compound = Some((indices, vectors));
                    }
                }
            }
            cell.intra_cost = intra_cost.max(1);
            cell.inter_cost = inter_cost.min(cell.intra_cost);
            let mut source_rd = TplBlockCost::default();
            let mut recon_rd = TplBlockCost::default();
            let mut mixed_rd = [TplBlockCost::default(), TplBlockCost::default()];
            for (plane, pixels) in planes.iter_mut().enumerate().take(num_planes) {
                let (sx, sy) = if plane == 0 { (0, 0) } else { (ss_x, ss_y) };
                let pos = (y >> sy, x >> sx);
                let size = (BLOCK_PIXELS >> sx, BLOCK_PIXELS >> sy);
                let tx_size = tpl_tx_size(size);
                if let Some((indices, vectors)) = compound.filter(|_| inter_cost < intra_cost) {
                    let [(src0, rec0), (src1, rec1)] =
                        indices.map(|index| references[index].expect("selected reference"));
                    for (side, index) in indices.into_iter().enumerate() {
                        cell.ref_frame_index[side] = index as i8;
                        let (row, col) = vectors[side];
                        cell.mv[index] = Mv::new(row as i16, col as i16);
                    }
                    work.compound(
                        [src0, src1],
                        plane,
                        pos,
                        (sx, sy),
                        vectors,
                        config.bit_depth,
                    );
                    source_rd.add(work.transform(pixels, pos, tx_size, &qp, false));
                    for (cost, pair) in mixed_rd.iter_mut().zip([[rec0, src1], [src0, rec1]]) {
                        work.compound(pair, plane, pos, (sx, sy), vectors, config.bit_depth);
                        cost.add(work.transform(pixels, pos, tx_size, &qp, false));
                    }
                    work.compound(
                        [rec0, rec1],
                        plane,
                        pos,
                        (sx, sy),
                        vectors,
                        config.bit_depth,
                    );
                } else if let Some((index, mv)) = selected.filter(|_| inter_cost < intra_cost) {
                    let (src_ref, rec_ref) = references[index].expect("selected reference");
                    cell.ref_frame_index[0] = index as i8;
                    work.inter(src_ref, plane, pos, (sx, sy), mv, config.bit_depth);
                    source_rd.add(work.transform(pixels, pos, tx_size, &qp, false));
                    work.inter(rec_ref, plane, pos, (sx, sy), mv, config.bit_depth);
                } else {
                    if plane != 0 && intra_mode == 7 {
                        extend_left_for_tpl(pixels, pos, size.1);
                    }
                    work.intra(
                        pixels,
                        config,
                        (y, x),
                        (sx, sy),
                        (mi_rows, mi_cols),
                        intra_mode,
                    );
                }
                recon_rd.add(work.transform(pixels, pos, tx_size, &qp, true));
            }
            if cell.ref_frame_index[0] < 0 {
                source_rd = recon_rd;
            }
            cell.srcrf_dist = source_rd.dist << TPL_DEP_COST_SCALE_LOG2;
            cell.srcrf_sse = source_rd.sse << TPL_DEP_COST_SCALE_LOG2;
            cell.srcrf_rate = source_rd.rate;
            cell.recrf_dist = (recon_rd.dist << TPL_DEP_COST_SCALE_LOG2).max(cell.srcrf_dist);
            cell.recrf_sse = recon_rd.sse << TPL_DEP_COST_SCALE_LOG2;
            cell.recrf_rate = recon_rd.rate.max(cell.srcrf_rate);
            if cell.ref_frame_index[1] >= 0 {
                cell.cmp_recrf_dist = mixed_rd.map(|rd| {
                    (rd.dist << TPL_DEP_COST_SCALE_LOG2).clamp(cell.srcrf_dist, cell.recrf_dist)
                });
                cell.cmp_recrf_rate =
                    mixed_rd.map(|rd| rd.rate.clamp(cell.srcrf_rate, cell.recrf_rate));
            }
            stats[row * stride + col] = cell;
        }
    }
    let [y, u, v] = planes;
    let recon = RefFrame::new(
        y.recon,
        u.recon,
        v.recon,
        y.stride,
        u.stride,
        w,
        h,
        source.width_uv,
        source.height_uv,
        source.order_hint,
    );
    Ok((
        TplDepFrame {
            is_valid: true,
            stats,
            stride: stride as i32,
            width: stride as i32,
            height: height as i32,
            mi_rows: mi_rows as i32,
            mi_cols: mi_cols as i32,
            base_rdmult: config.base_rdmult,
            frame_display_index: source.order_hint as u32,
            use_pred_sad: false,
            ref_map_index: [-1; 8],
        },
        recon,
    ))
}

fn search_reference(
    model: &InterPartitionModel,
    luma: &Plane,
    (y, x): (usize, usize),
    (stats, stride): (&[TplDepStats], usize),
    reference: usize,
    motion_costs: &crate::intrabc_search::DvCosts,
    config: &TplAnalysisConfig,
) -> (i32, i32) {
    let (row, col) = (y / BLOCK_PIXELS, x / BLOCK_PIXELS);
    let mut candidates = SmallVec::<[Mv; 4]>::new();
    candidates.push(Mv::default());
    let best_previous = [
        (row > 0).then(|| (row - 1, col)),
        (col > 0).then(|| (row, col - 1)),
        (row > 0 && col + 1 < luma.w.div_ceil(BLOCK_PIXELS)).then(|| (row - 1, col + 1)),
    ];
    let alike = config.speed.clamp(0, 2) as usize;
    for (r, c) in best_previous.into_iter().flatten() {
        let mv = stats[r * stride + c].mv[reference];
        if !is_alike_mv(mv, &candidates, alike) {
            candidates.push(mv);
        }
    }
    if config.speed >= 2 && candidates.len() > 1 {
        let sad = |mv: &Mv| {
            model.tpl_starting_sad(
                &luma.source,
                luma.stride,
                (y, x),
                (
                    get_fullmv_from_mv(i32::from(mv.row)),
                    get_fullmv_from_mv(i32::from(mv.col)),
                ),
            )
        };
        candidates.sort_by_key(sad);
        candidates.truncate(if config.speed >= 3 { 2 } else { 3 });
        let last = candidates.len() - 1;
        let next_best_sad = sad(&candidates[last - 1]);
        if (sad(&candidates[last]) - next_best_sad) * 5 > next_best_sad {
            candidates.pop();
        }
    }
    candidates
        .into_iter()
        .map(|center| {
            model.tpl_mv(
                &luma.source,
                luma.stride,
                (y, x),
                (i32::from(center.row), i32::from(center.col)),
                motion_costs,
                config,
            )
        })
        .min_by_key(|result| result.besterr)
        .expect("the zero vector is a search center")
        .best_mv
}

fn extend_left_for_tpl(plane: &mut Plane, (y, x): (usize, usize), height: usize) {
    if x != 0 && y + height < plane.h.next_multiple_of(height) {
        let last = plane.recon[(y + height - 1) * plane.stride + x - 1];
        for row in y + height..y + 2 * height {
            plane.recon[row * plane.stride + x - 1] = last;
        }
    }
}

fn tpl_tx_size((w, h): (usize, usize)) -> usize {
    match (w, h) {
        (16, 16) => TX_16X16,
        (8, 8) => 1,
        (8, 16) => 7,
        (16, 8) => 8,
        _ => unreachable!("TPL uses 16×16 luma blocks"),
    }
}

#[derive(Debug, Clone, Copy)]
struct TplBlockCost {
    rate: i32,
    dist: i64,
    sse: i64,
}

impl Default for TplBlockCost {
    fn default() -> Self {
        Self {
            rate: 0,
            dist: 1,
            sse: 1,
        }
    }
}

impl TplBlockCost {
    fn add(&mut self, block: Self) {
        self.rate += block.rate;
        self.dist += block.dist;
        self.sse += block.sse;
    }
}

struct TplBlockScratch {
    pred: [u16; BLOCK_PIXELS * BLOCK_PIXELS],
    residual: [i16; BLOCK_PIXELS * BLOCK_PIXELS],
    satd_coeff: [i32; BLOCK_PIXELS * BLOCK_PIXELS],
    quant: XformQuantScratch,
}

impl Default for TplBlockScratch {
    fn default() -> Self {
        Self {
            pred: [0; 256],
            residual: [0; 256],
            satd_coeff: [0; 256],
            quant: XformQuantScratch::default(),
        }
    }
}

impl TplBlockScratch {
    fn satd(&mut self, plane: &Plane, (y, x): (usize, usize)) -> i32 {
        highbd_tpl_get_satd_cost(
            &mut self.residual,
            BLOCK_PIXELS,
            &plane.source[y * plane.stride + x..],
            plane.stride,
            &self.pred,
            BLOCK_PIXELS,
            &mut self.satd_coeff,
            BLOCK_PIXELS,
            BLOCK_PIXELS,
            TX_16X16,
            &mut self.quant.fwd,
        )
    }

    fn intra(
        &mut self,
        plane: &Plane,
        config: &TplAnalysisConfig,
        (y, x): (usize, usize),
        (sx, sy): (usize, usize),
        (mi_rows, mi_cols): (usize, usize),
        mode: usize,
    ) {
        let (w, h) = (BLOCK_PIXELS >> sx, BLOCK_PIXELS >> sy);
        let (mi_row, mi_col) = ((y / 4) as i32, (x / 4) as i32);
        let tx = tpl_tx_size((w, h));
        let (above, above_right, left, bottom_left) = intra_avail(
            config.sb_size,
            BLOCK_16X16,
            mi_row,
            mi_col,
            y != 0,
            x != 0,
            mi_cols as i32,
            mi_rows as i32,
            0,
            tx,
            sx as i32,
            sy as i32,
            0,
            0,
            w as i32,
            h as i32,
            mi_cols as i32,
            mi_rows as i32,
            mode,
            0,
            false,
        );
        aom_dsp::intra::predict_intra_high(
            &plane.recon,
            (y >> sy) * plane.stride + (x >> sx),
            plane.stride,
            &mut self.pred,
            w,
            mode,
            0,
            false,
            0,
            !config.enable_intra_edge_filter,
            0,
            tx,
            above as usize,
            above_right,
            left as usize,
            bottom_left,
            i32::from(config.bit_depth),
        );
    }

    fn inter(
        &mut self,
        reference: &RefFrame,
        plane: usize,
        (y, x): (usize, usize),
        (sx, sy): (usize, usize),
        mv: (i32, i32),
        bit_depth: u8,
    ) {
        let (w, h) = (BLOCK_PIXELS >> sx, BLOCK_PIXELS >> sy);
        crate::inter_pred_enc::predict_inter_plane(
            reference,
            plane,
            (x, y),
            (w, h),
            mv,
            (sx, sy),
            0,
            bit_depth,
            &mut self.pred,
            w,
        );
    }

    fn compound(
        &mut self,
        refs: [&RefFrame; 2],
        plane: usize,
        (y, x): (usize, usize),
        (sx, sy): (usize, usize),
        vectors: [(i32, i32); 2],
        bit_depth: u8,
    ) {
        use aom_dsp::inter::{
            CompoundRefPlane, build_compound_inter_predictor, compound::DistWtdWeights,
            scale::ScaleFactors,
        };

        let width = refs[0].width as i32;
        let height = refs[0].height as i32;
        let scale = ScaleFactors::for_frame(width, height, width, height);
        let pair = std::array::from_fn(|side| {
            let r = refs[side];
            let (plane, stride, w, h) = match plane {
                0 => (&r.y, r.stride, r.width, r.height),
                1 => (&r.u, r.stride_uv, r.width_uv, r.height_uv),
                _ => (&r.v, r.stride_uv, r.width_uv, r.height_uv),
            };
            CompoundRefPlane {
                plane,
                stride,
                w,
                h,
                sf: &scale,
                mv: vectors[side],
                raw_mv: vectors[side],
            }
        });
        let (w, h) = (BLOCK_PIXELS >> sx, BLOCK_PIXELS >> sy);
        build_compound_inter_predictor(
            pair,
            &mut self.pred,
            0,
            w,
            x,
            y,
            w,
            h,
            sx,
            sy,
            0,
            0,
            u32::from(bit_depth),
            DistWtdWeights {
                fwd_offset: 0,
                bck_offset: 0,
                use_dist_wtd_comp_avg: false,
            },
        );
    }

    fn transform(
        &mut self,
        plane: &mut Plane,
        (y, x): (usize, usize),
        tx: usize,
        qp: &QuantParams<'_>,
        reconstruct: bool,
    ) -> TplBlockCost {
        let (w, h) = (crate::TX_W[tx], crate::TX_H[tx]);
        let count = w * h;
        let off = y * plane.stride + x;
        aom_dsp::dist::highbd_subtract_block(
            h,
            w,
            &mut self.residual,
            w,
            &plane.source[off..],
            plane.stride,
            &self.pred,
            w,
        );
        let result = xform_quant_into(
            &self.residual[..count],
            tx,
            DCT_DCT,
            QuantKind::Fp,
            qp,
            false,
            &mut self.quant,
        );
        let (coeff, dequant) = (&self.quant.coeff[..count], &self.quant.dqcoeff[..count]);
        let (dist, sse) = if qp.bd == 8 {
            aom_dsp::dist::block_error(coeff, dequant)
        } else {
            aom_dsp::dist::highbd_block_error(coeff, dequant, qp.bd)
        };
        if reconstruct {
            if result.eob != 0 {
                av1_inverse_transform_add_into(
                    dequant,
                    &mut self.pred,
                    w,
                    DCT_DCT,
                    tx,
                    i32::from(qp.bd),
                    usize::from(result.eob),
                    false,
                    &mut self.quant.inv,
                );
            }
            for row in 0..h {
                let offset = off + row * plane.stride;
                plane.recon[offset..offset + w].copy_from_slice(&self.pred[row * w..(row + 1) * w]);
            }
        }
        TplBlockCost {
            rate: rate_estimator(&self.quant.qcoeff[..count], usize::from(result.eob), tx),
            dist: (dist >> 2).max(1),
            sse: (sse >> 2).max(1),
        }
    }
}
