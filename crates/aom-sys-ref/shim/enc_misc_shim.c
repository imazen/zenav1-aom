/* Oracle shims for the small exported encoder helpers ported into
 * crate aom-encode, module enc_misc. Oracle use only. Every entry drives the
 * REAL exported C function.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"
#include "config/aom_dsp_rtcd.h"
#include "av1/common/av1_common_int.h"
#include "av1/common/blockd.h"
#include "av1/common/scan.h"
#include "av1/encoder/block.h"
#include "av1/encoder/encodemb.h"
#include "av1/encoder/hash_motion.h"
#include "av1/encoder/rd.h"

int shim_get_intra_cost_penalty(int qindex, int qdelta, int bit_depth) {
  return av1_get_intra_cost_penalty(qindex, qdelta,
                                    (aom_bit_depth_t)bit_depth);
}

/* ---- av1_hash_is_{horizontal,vertical}_perfect ----------------------
 * Both take a YV12_BUFFER_CONFIG; the shim builds one over the caller's plane.
 * `highbd` selects the uint16 arm (the buffer's YV12_FLAG_HIGHBITDEPTH), which
 * is what the port's u16 planes correspond to.
 */
int shim_hash_is_horizontal_perfect(const uint16_t *plane, int stride,
                                    int block_size, int x_start, int y_start,
                                    int highbd) {
  YV12_BUFFER_CONFIG buf;
  memset(&buf, 0, sizeof(buf));
  buf.y_stride = stride;
  buf.flags = highbd ? YV12_FLAG_HIGHBITDEPTH : 0;
  buf.y_buffer = highbd ? CONVERT_TO_BYTEPTR(plane) : (uint8_t *)plane;
  return av1_hash_is_horizontal_perfect(&buf, block_size, x_start, y_start);
}

int shim_hash_is_vertical_perfect(const uint16_t *plane, int stride,
                                  int block_size, int x_start, int y_start,
                                  int highbd) {
  YV12_BUFFER_CONFIG buf;
  memset(&buf, 0, sizeof(buf));
  buf.y_stride = stride;
  buf.flags = highbd ? YV12_FLAG_HIGHBITDEPTH : 0;
  buf.y_buffer = highbd ? CONVERT_TO_BYTEPTR(plane) : (uint8_t *)plane;
  return av1_hash_is_vertical_perfect(&buf, block_size, x_start, y_start);
}

/* ---- av1_dropout_qcoeff_num -----------------------------------------
 * Builds the MACROBLOCK plane the function reads: qcoeff / dqcoeff / eobs /
 * txb_entropy_ctx at block 0. `tx_size` and `tx_type` pick both the scan order
 * and `av1_get_max_eob`, so they are passed through rather than derived.
 * qcoeff/dqcoeff are edited in place and the new eob is returned.
 */
int shim_dropout_qcoeff_num(int32_t *qcoeff, int32_t *dqcoeff, int eob,
                            int tx_size, int tx_type, int dropout_num_before,
                            int dropout_num_after) {
  MACROBLOCK *mb = (MACROBLOCK *)calloc(1, sizeof(MACROBLOCK));
  if (!mb) return -1;
  const int max_eob = av1_get_max_eob((TX_SIZE)tx_size);
  uint16_t *eobs = (uint16_t *)calloc(1, sizeof(uint16_t));
  uint8_t *ectx = (uint8_t *)calloc(1, sizeof(uint8_t));
  if (!eobs || !ectx) {
    free(mb); free(eobs); free(ectx);
    return -1;
  }
  eobs[0] = (uint16_t)eob;
  mb->plane[0].qcoeff = qcoeff;
  mb->plane[0].dqcoeff = dqcoeff;
  mb->plane[0].eobs = eobs;
  mb->plane[0].txb_entropy_ctx = ectx;

  av1_dropout_qcoeff_num(mb, 0, 0, (TX_SIZE)tx_size, (TX_TYPE)tx_type,
                         dropout_num_before, dropout_num_after);

  const int out = (int)eobs[0];
  (void)max_eob;
  free(mb); free(eobs); free(ectx);
  return out;
}

/* ---- av1/encoder/ratectrl.c: the rate model -------------------------
 * Drives the REAL exported av1_convert_qindex_to_q / av1_find_qindex /
 * av1_compute_qdelta / av1_rc_bits_per_mb / av1_rc_get_default_min_gf_interval.
 *
 * The two that take AV1_COMP / RATE_CONTROL get a calloc'd one with ONLY the
 * fields they read populated, and — for av1_rc_bits_per_mb — with
 * `oxcf.rc_cfg.mode` set to AOM_Q so both CBR-only enumerator overrides are
 * provably not taken. Driving it with a zeroed mode would silently pick
 * AOM_VBR (0) instead, which happens to take the same arm today but is not the
 * arm the port claims to implement.
 */
#include "av1/encoder/ratectrl.h"
#include "av1/encoder/encoder.h"

double shim_convert_qindex_to_q(int qindex, int bit_depth) {
  return av1_convert_qindex_to_q(qindex, (aom_bit_depth_t)bit_depth);
}

int shim_find_qindex(double desired_q, int bit_depth, int best_qindex,
                     int worst_qindex) {
  return av1_find_qindex(desired_q, (aom_bit_depth_t)bit_depth, best_qindex,
                         worst_qindex);
}

int shim_compute_qdelta(double qstart, double qtarget, int bit_depth,
                        int best_quality, int worst_quality) {
  RATE_CONTROL rc;
  memset(&rc, 0, sizeof(rc));
  rc.best_quality = best_quality;
  rc.worst_quality = worst_quality;
  return av1_compute_qdelta(&rc, qstart, qtarget, (aom_bit_depth_t)bit_depth);
}

int shim_rc_bits_per_mb(int is_key_frame, int is_screen_content_type,
                        int qindex, double correction_factor, int bit_depth) {
  AV1_COMP *cpi = (AV1_COMP *)calloc(1, sizeof(AV1_COMP));
  SequenceHeader *seq = (SequenceHeader *)calloc(1, sizeof(SequenceHeader));
  if (!cpi || !seq) {
    free(cpi);
    free(seq);
    return -1;
  }
  seq->bit_depth = (aom_bit_depth_t)bit_depth;
  cpi->common.seq_params = seq;
  cpi->is_screen_content_type = is_screen_content_type;
  /* AOM_Q: neither CBR override can be taken. */
  cpi->oxcf.rc_cfg.mode = AOM_Q;
  const int r = av1_rc_bits_per_mb(
      cpi, is_key_frame ? KEY_FRAME : INTER_FRAME, qindex, correction_factor,
      /*accurate_estimate=*/0);
  free(cpi);
  free(seq);
  return r;
}

int shim_rc_get_default_min_gf_interval(int width, int height,
                                        double framerate) {
  return av1_rc_get_default_min_gf_interval(width, height, framerate);
}

/* ---- av1/encoder/rd.c: the RD mode-threshold machinery ---------------
 * `av1_set_rd_speed_thresholds` writes `cpi->rd.thresh_mult[MAX_MODES]`; the
 * shim returns the whole array plus MAX_MODES, so one comparison covers both
 * the THR_MODES ordering and the ~169 constants (a wrong index puts a right
 * value in a wrong slot).
 *
 * `av1_update_rd_thresh_fact` reads only `cm->seq_params->sb_size` out of
 * AV1_COMMON, and edits the caller's [BLOCK_SIZES_ALL][MAX_MODES] buffer.
 */
int shim_set_rd_speed_thresholds(int32_t *out, int out_len) {
  if (out_len < MAX_MODES) return -MAX_MODES;
  AV1_COMP *cpi = (AV1_COMP *)calloc(1, sizeof(AV1_COMP));
  if (!cpi) return -1;
  av1_set_rd_speed_thresholds(cpi);
  for (int i = 0; i < MAX_MODES; ++i) out[i] = cpi->rd.thresh_mult[i];
  free(cpi);
  return MAX_MODES;
}

int shim_update_rd_thresh_fact(int sb_size, int32_t *factor_buf,
                               int use_adaptive_rd_thresh, int bsize,
                               int best_mode_index, int inter_mode_start,
                               int inter_mode_end, int intra_mode_start,
                               int intra_mode_end) {
  AV1_COMMON *cm = (AV1_COMMON *)calloc(1, sizeof(AV1_COMMON));
  SequenceHeader *seq = (SequenceHeader *)calloc(1, sizeof(SequenceHeader));
  if (!cm || !seq) {
    free(cm);
    free(seq);
    return -1;
  }
  seq->sb_size = (BLOCK_SIZE)sb_size;
  cm->seq_params = seq;

  av1_update_rd_thresh_fact(cm, (int(*)[MAX_MODES])factor_buf,
                            use_adaptive_rd_thresh, (BLOCK_SIZE)bsize,
                            (THR_MODES)best_mode_index,
                            (THR_MODES)inter_mode_start,
                            (THR_MODES)inter_mode_end,
                            (THR_MODES)intra_mode_start,
                            (THR_MODES)intra_mode_end);
  free(cm);
  free(seq);
  return 0;
}

/* ---------------------------------------------------------------------------
 * C `(int)double` / `(int64_t)double` cast oracle.
 *
 * Out-of-range float->integer conversion is UNDEFINED BEHAVIOR in C
 * (C11 6.3.1.4 p1), so "what libaom does" is a property of the ISA, not of the
 * language — and the two ISAs this project gates on disagree:
 *
 *   x86-64  cvttsd2si  -> the "integer indefinite" INT_MIN for every
 *                         out-of-range magnitude AND for NaN.
 *   aarch64 fcvtzs     -> SATURATES to INT_MIN/INT_MAX, and NaN -> 0.
 *
 * Rust's `as` is defined as the aarch64 behaviour (saturate, NaN -> 0), so the
 * port agrees with an ARM libaom build and disagrees with an x86-64 one.
 *
 * These entries are the real cast, compiled by the same compiler and flags as
 * the rest of the oracle, so the differential reports what THIS host's libaom
 * would actually do rather than what the C standard declines to define. Do not
 * "simplify" them to a Rust-side model: the whole point is that the answer is
 * the compiler's, not ours.
 * ------------------------------------------------------------------------ */
int shim_c_cast_double_to_int(double d) { return (int)d; }

int64_t shim_c_cast_double_to_int64(double d) { return (int64_t)d; }

// Drive libaom's exported GOOD speed-feature setters on one synthetic frame.
// The caller passes the effective enable flag after encoder-config validation.
int shim_low_complexity_decode_speed_features(int speed, int width, int height,
                                             int frame_type, int update_type,
                                             int pyramid_level, int enabled,
                                             int *levels, float *bias_pct) {
  AV1_COMP *cpi = calloc(1, sizeof(*cpi));
  AV1_PRIMARY *ppi = calloc(1, sizeof(*ppi));
  if (cpi == NULL || ppi == NULL) {
    free(cpi);
    free(ppi);
    return -1;
  }
  cpi->ppi = ppi;
  ppi->seq_params_locked = 1;
  cpi->common.seq_params = &ppi->seq_params;
  ppi->seq_params.bit_depth = AOM_BITS_8;
  ppi->seq_params.sb_size = BLOCK_128X128;
  cpi->oxcf.mode = GOOD;
  cpi->oxcf.speed = speed;
  cpi->oxcf.enable_low_complexity_decode = enabled;
  cpi->oxcf.txfm_cfg.enable_tx_size_search = 1;
  cpi->common.width = width;
  cpi->common.height = height;
  cpi->common.current_frame.frame_type = (FRAME_TYPE)frame_type;
  cpi->common.current_frame.pyramid_level = pyramid_level;
  cpi->common.quant_params.base_qindex = 130;
  ppi->gf_group.update_type[0] = (FRAME_UPDATE_TYPE)update_type;

  av1_set_speed_features_framesize_independent(cpi, speed);
  av1_set_speed_features_framesize_dependent(cpi, speed);
  av1_set_speed_features_qindex_dependent(cpi, speed);

  const SPEED_FEATURES *sf = &cpi->sf;
  levels[0] = sf->interp_sf.use_more_sharp_interp;
  levels[1] = sf->lpf_sf.adaptive_luma_loop_filter_skip;
  levels[2] = sf->hl_sf.weighted_chroma_distortion;
  levels[3] = sf->gm_sf.gm_search_type == GM_DISABLE_SEARCH;
  levels[4] = sf->gm_sf.gm_erroradv_tr_level;
  levels[5] = sf->hl_sf.ref_frame_mvs_lvl;
  levels[6] = sf->lpf_sf.adaptive_cdef_mode;
  levels[7] = sf->lpf_sf.dual_sgr_penalty_level;
  levels[8] = sf->lpf_sf.switchable_lr_with_bias_level;
  levels[9] = sf->lpf_sf.skip_loop_filter_using_filt_error;
  levels[10] = sf->part_sf.split_partition_penalty_level;
  levels[11] = sf->lpf_sf.min_lr_unit_size;
  levels[12] = sf->lpf_sf.max_lr_unit_size;
  bias_pct[0] = sf->inter_sf.bias_warp_mode_rd_scale_pct;
  bias_pct[1] = sf->inter_sf.bias_obmc_mode_rd_scale_pct;
  bias_pct[2] = sf->inter_sf.bias_gm_mode_rd_scale_pct;
  free(cpi);
  free(ppi);
  return 0;
}
