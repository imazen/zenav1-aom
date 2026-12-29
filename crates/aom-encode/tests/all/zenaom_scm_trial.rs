//! The zenaom-mode SCM trial (`av1_determine_sc_tools_with_encoding`)
//! against both C oracles: one-pass aomenc (which never runs the trial —
//! KB-66) and the two-pass oracle (which does), plus the gating contract —
//! `LibaomExact` must never pay for or observe the trial.
//!
//! What is asserted here, and what is deliberately not: `LibaomExact`
//! stays byte-identical to C's ONE-PASS stream on every cell; `Zenaom`
//! flips `allow_screen_content_tools` when the trial satisfies BOTH C's
//! v3.15 PSNR margin AND Zenaom's empirical rate-compensated guard
//! (`psnr_diff - 6.0 * log2(b1 / b0) >= 0.05 dB` using the trial passes'
//! coded tile bytes), rejecting rate-inflating false flips on flat
//! anti-aliased illustrations where C's rate-blind two-pass trial flips,
//! while keeping UI/text and small-patch wins and producing a conformant
//! stream. Byte-identity to C's TWO-PASS stream is NOT the gate: the last
//! pass encodes at a stats-derived qindex, so only the decision (and, on
//! 256x256 cq32 s0, coincidentally the bytes) can match.

use aom_encode::key_frame::{KeyFrameConfig, KeyFrameMode, KeyFramePlanes, encode_key_frame};
use aom_sys_ref as c;

/// Deterministic hashed noise over a gentle gradient — genuinely
/// photographic per the screen detector (many colours per 16x16 block, so
/// the block lands in `count_photo`, not `count_palette`).
fn photo_sample(r: usize, col: usize) -> i32 {
    let mut x = (r as u32)
        .wrapping_mul(2_654_435_761)
        .wrapping_add((col as u32).wrapping_mul(40503));
    x ^= x >> 13;
    x = x.wrapping_mul(1_274_126_177);
    x ^= x >> 16;
    (x & 0xff) as i32 / 4 + (32 + (r + col) * 100 / 512) as i32
}

/// Few exact colours with 8px block structure — palette material.
fn ui_sample(r: usize, col: usize) -> i32 {
    let band = (r / 12) % 4;
    let cell = ((r / 8) + (col / 8)) % 2;
    match (band, cell) {
        (0, 0) => 16,
        (0, _) => 235,
        (1, 0) => 60,
        (1, _) => 200,
        (2, 0) => 120,
        (2, _) => 16,
        (_, 0) => 235,
        (_, _) => 60,
    }
}

/// A photo frame with a `pw x ph` UI patch centred in it — the
/// detector-negative-but-profitable class: small enough that the colour-
/// count detector stays under its ~10%-of-16x16-blocks threshold, large
/// enough that palette wins whole `BLOCK_32X32` trial leaves.
fn patched_sample(w: usize, h: usize, pw: usize, ph: usize) -> impl Fn(usize, usize) -> i32 {
    let (x0, y0) = ((w - pw) / 2, (h - ph) / 2);
    move |r, col| {
        if r >= y0 && r < y0 + ph && col >= x0 && col < x0 + pw {
            ui_sample(r - y0, col - x0)
        } else {
            photo_sample(r, col)
        }
    }
}

fn planes_of(
    w: usize,
    h: usize,
    f: impl Fn(usize, usize) -> i32,
) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let mut y = vec![0u16; w * h];
    for r in 0..h {
        for col in 0..w {
            y[r * w + col] = f(r, col).clamp(0, 255) as u16;
        }
    }
    let (cw, ch) = (w / 2, h / 2);
    (y, vec![128u16; cw * ch], vec![128u16; cw * ch])
}

/// Config matching the screen-content oracle: palette + IntraBC enabled,
/// restoration on, CDEF off.
fn cfg_for(w: usize, h: usize, cq: i32, speed: i32, mode: KeyFrameMode) -> KeyFrameConfig {
    let mut cfg = KeyFrameConfig::allintra_speed0(w, h, 8, false, 1, 1, cq);
    cfg.cpu_used = speed;
    cfg.enable_restoration = true;
    cfg.enable_palette = true;
    cfg.enable_intrabc = true;
    cfg.mode = mode;
    cfg
}

fn port(y: &[u16], u: &[u16], v: &[u16], cfg: &KeyFrameConfig) -> Vec<u8> {
    encode_key_frame(KeyFramePlanes::new(y, u, v), cfg).expect("encode_key_frame refused")
}

/// C's ONE-PASS stream (aomenc allintra default envelope — the trial is
/// unreachable, KB-66).
fn c_one_pass(y: &[u16], u: &[u16], v: &[u16], w: usize, h: usize, cq: i32, speed: i32) -> Vec<u8> {
    c::ref_encode_av1_kf_screen_content(
        y, u, v, w, h, 8, false, 1, 1, cq, speed, false, true, 2, 0, /*two_pass=*/ false,
        /*enable_palette=*/ true, /*enable_intrabc=*/ true,
    )
}

/// C's TWO-PASS stream — `AOM_RC_LAST_PASS` reaches `encode_with_recode_loop`
/// and so DOES run `av1_determine_sc_tools_with_encoding`.
fn c_two_pass(y: &[u16], u: &[u16], v: &[u16], w: usize, h: usize, cq: i32, speed: i32) -> Vec<u8> {
    c::ref_encode_av1_kf_screen_content(
        y, u, v, w, h, 8, false, 1, 1, cq, speed, false, true, 2, 0, /*two_pass=*/ true,
        /*enable_palette=*/ true, /*enable_intrabc=*/ true,
    )
}

/// The zenaom opt-in: on a detector-negative frame carrying a 64x64 UI
/// patch, the margin gate fires, the trial's tools-on pass wins
/// (`diff 0.76 dB / palette_ratio 0.125` at 256x128 s0 — C's own trial
/// independently prints `win=1` on the same cell), and the main encode
/// flips to screen tools. Asserted: the flip changes the stream, the
/// flipped stream is CONFORMANT through the real C decoder, and the
/// one-pass stream is untouched (`LibaomExact` == C1p).
#[test]
fn zenaom_trial_flips_detector_negative_screen_content() {
    c::ref_init();
    for &(w, h) in &[(256usize, 128usize), (256, 256)] {
        for &speed in &[0i32, 3] {
            let label = format!("{w}x{h} patch64 s{speed}");
            let (y, u, v) = planes_of(w, h, patched_sample(w, h, 64, 64));
            let exact = port(
                &y,
                &u,
                &v,
                &cfg_for(w, h, 32, speed, KeyFrameMode::LibaomExact),
            );
            let zen = port(&y, &u, &v, &cfg_for(w, h, 32, speed, KeyFrameMode::Zenaom));
            assert_eq!(
                exact,
                c_one_pass(&y, &u, &v, w, h, 32, speed),
                "{label}: LibaomExact diverged from C one-pass"
            );
            assert_ne!(
                zen, exact,
                "{label}: the trial did not flip a detector-negative cell it \
                 is built to rescue"
            );
            // Anti-vacuity: C's own trial also flipped this cell — its
            // two-pass stream must differ from its one-pass stream.
            let c1 = c_one_pass(&y, &u, &v, w, h, 32, speed);
            let c2 = c_two_pass(&y, &u, &v, w, h, 32, speed);
            assert_ne!(c1, c2, "{label}: C's trial did not flip either");
            // Conformance: the flipped stream must decode identically
            // through the real C decoder and the port decoder.
            let c_dec = c::ref_decode_av1_kf(&zen, w, h);
            let p_dec = aom_decode::frame::decode_frame_obus(&zen)
                .unwrap_or_else(|e| panic!("{label}: port decode of flipped stream: {e}"));
            assert_eq!(
                (&p_dec.y, &p_dec.u, &p_dec.v),
                (&c_dec.y, &c_dec.u, &c_dec.v),
                "{label}: port-decode(flipped stream) != C-decode(flipped stream)"
            );
        }
    }
}

/// The cost contract: pure photographic content never pays for the trial
/// — the detector's net score is negative, the margin gate stays shut,
/// and the zenaom stream is byte-identical to `LibaomExact`. (If this ever
/// fails with the trial merely DECLINING, the stream is still identical —
/// a failure here means either a flip on photo content, which is a
/// quality regression to investigate, or a trial-side leak into the main
/// encode.)
#[test]
fn zenaom_photo_content_does_not_flip() {
    c::ref_init();
    for &(w, h) in &[(256usize, 128usize), (256, 256)] {
        let (y, u, v) = planes_of(w, h, photo_sample);
        let exact = port(&y, &u, &v, &cfg_for(w, h, 32, 3, KeyFrameMode::LibaomExact));
        let zen = port(&y, &u, &v, &cfg_for(w, h, 32, 3, KeyFrameMode::Zenaom));
        assert_eq!(zen, exact, "{w}x{h} PHOTO: zenaom != exact");
        // With a caller hint at/above SCM_TRIAL_HINT_MIN the trial RUNS on
        // the same photo — it must still decline (and must not corrupt or
        // panic).
        let mut hinted = cfg_for(w, h, 32, 3, KeyFrameMode::Zenaom);
        hinted.screen_likelihood = Some(0.5);
        let zen_hinted = port(&y, &u, &v, &hinted);
        let c_dec = c::ref_decode_av1_kf(&zen_hinted, w, h);
        let p_dec = aom_decode::frame::decode_frame_obus(&zen_hinted)
            .unwrap_or_else(|e| panic!("{w}x{h} hinted decode: {e}"));
        assert_eq!(
            (&p_dec.y, &p_dec.u, &p_dec.v),
            (&c_dec.y, &c_dec.u, &c_dec.v)
        );
    }
}

/// The mode contract, hard: `LibaomExact` (the default) must produce the
/// same bytes as C's one-pass encode on every cell, regardless of whether
/// the trial would have flipped the frame.
#[test]
fn libaom_exact_ignores_the_trial() {
    c::ref_init();
    let (w, h) = (256usize, 128usize);
    let (y, u, v) = planes_of(w, h, patched_sample(w, h, 64, 64));
    for &cq in &[20i32, 32, 50] {
        for &speed in &[0i32, 3, 6] {
            let ours = port(
                &y,
                &u,
                &v,
                &cfg_for(w, h, cq, speed, KeyFrameMode::LibaomExact),
            );
            let theirs = c_one_pass(&y, &u, &v, w, h, cq, speed);
            assert_eq!(
                ours, theirs,
                "LibaomExact {w}x{h} cq{cq} s{speed}: port != C one-pass"
            );
        }
    }
}

/// Diagnostic sweep across frame size / patch size / speed — prints the
/// four-way comparison plus both sides' trial decisions. `#[ignore]`d:
/// ~24 cells of multi-pass debug-profile encodes. Run with
/// `cargo test -p zenav1-aom-encode --test all --features __internals
/// zenaom_scm_trial::probe_zenaom_trial_matrix -- --ignored --nocapture`
/// and `AOM_SCT_DBG=1 AOM_SCT_TRIAL_DBG=1` to see the decisions.
#[test]
#[ignore]
fn probe_zenaom_trial_matrix() {
    c::ref_init();
    for &(w, h) in &[(256usize, 128usize), (256, 256), (512, 256)] {
        for &(pw, ph) in &[(48usize, 48usize), (64, 64), (96, 64), (128, 96)] {
            for &speed in &[0i32, 3] {
                let (y, u, v) = planes_of(w, h, patched_sample(w, h, pw, ph));
                let exact = port(
                    &y,
                    &u,
                    &v,
                    &cfg_for(w, h, 32, speed, KeyFrameMode::LibaomExact),
                );
                let zen = port(&y, &u, &v, &cfg_for(w, h, 32, speed, KeyFrameMode::Zenaom));
                let c1 = c_one_pass(&y, &u, &v, w, h, 32, speed);
                let c2 = c_two_pass(&y, &u, &v, w, h, 32, speed);
                eprintln!(
                    "{w}x{h} patch{pw}x{ph} s{speed}: \
                     exact==C1p:{} zen==C1p:{} zen==C2p:{} zen==exact:{} \
                     sizes exact={} zen={} c1p={} c2p={}",
                    exact == c1,
                    zen == c1,
                    zen == c2,
                    zen == exact,
                    exact.len(),
                    zen.len(),
                    c1.len(),
                    c2.len()
                );
            }
        }
        let (y, u, v) = planes_of(w, h, photo_sample);
        let exact = port(&y, &u, &v, &cfg_for(w, h, 32, 3, KeyFrameMode::LibaomExact));
        let zen = port(&y, &u, &v, &cfg_for(w, h, 32, 3, KeyFrameMode::Zenaom));
        let c1 = c_one_pass(&y, &u, &v, w, h, 32, 3);
        eprintln!(
            "{w}x{h} PHOTO s3: exact==C1p:{} zen==exact:{} sizes {} {} {}",
            exact == c1,
            zen == exact,
            exact.len(),
            zen.len(),
            c1.len()
        );
    }
}

/// `allow_screen_content_tools` as the FRAME HEADER of a stream says it — the
/// one bit the trial decides. Read through the port's header parser for both
/// the port's stream and C's, so the comparison is bit-for-bit what a decoder
/// would see rather than a proxy such as "the streams differ".
fn header_sct(stream: &[u8]) -> bool {
    aom_decode::frame::decode_frame_obus_prefilter(stream)
        .expect("frame header must parse")
        .2
        .allow_screen_content_tools
}

/// `ui_sample` pulled toward mid-grey by `amp` percent: a lower-contrast UI
/// patch makes a smaller PSNR gain per palette pixel, which is how a cell lands
/// between the three win conditions.
fn ui_sample_amp(r: usize, col: usize, amp: i32) -> i32 {
    128 + (ui_sample(r, col) - 128) * amp / 100
}

fn patched_sample_amp(
    w: usize,
    h: usize,
    pw: usize,
    ph: usize,
    amp: i32,
) -> impl Fn(usize, usize) -> i32 {
    let (x0, y0) = ((w - pw) / 2, (h - ph) / 2);
    move |r, col| {
        if r >= y0 && r < y0 + ph && col >= x0 && col < x0 + pw {
            ui_sample_amp(r - y0, col - x0, amp)
        } else {
            photo_sample(r, col)
        }
    }
}

/// Search for cells where only libaom v3.15's `ratio_is_large_2`
/// (`psnr_diff > 0.1 && palette_ratio >= 0.05 && psnr_diff / palette_ratio > 2`)
/// decides the trial. Prints the port's trial numbers (`AOM_SCT_TRIAL_DBG=1`)
/// next to both sides' header bit. `#[ignore]`d: a measurement tool, not a gate —
/// the gate is `zenaom_trial_ratio_arm_and_rate_guard_cells`.
#[test]
#[ignore]
fn probe_ratio_is_large_2_cells() {
    c::ref_init();
    for &(w, h) in &[(256usize, 128usize), (256, 256)] {
        for &(pw, ph) in &[
            (48usize, 48usize),
            (56, 56),
            (64, 48),
            (64, 64),
            (80, 64),
            (96, 64),
        ] {
            for &amp in &[15i32, 25, 35, 50, 70, 100] {
                let (y, u, v) = planes_of(w, h, patched_sample_amp(w, h, pw, ph, amp));
                let mut cfg = cfg_for(w, h, 32, 0, KeyFrameMode::Zenaom);
                cfg.screen_likelihood = Some(0.5);
                eprintln!("CELL {w}x{h} patch{pw}x{ph} amp{amp}");
                let zen = port(&y, &u, &v, &cfg);
                let c2 = c_two_pass(&y, &u, &v, w, h, 32, 0);
                eprintln!(
                    "  -> port sct={} C two-pass sct={}",
                    header_sct(&zen),
                    header_sct(&c2)
                );
            }
        }
    }
}

/// The v3.15 `ratio_is_large_2` arm paired with Zenaom's rate-aware trial guard.
///
/// `ratio_is_large_2` (`encoder_utils.c`, libaom `577e360c9a`) is
/// `psnr_diff > 0.1 && palette_ratio >= 0.05 && psnr_diff / palette_ratio > 2`.
/// These cells are where it is the ONLY arm that fires — measured with
/// `AOM_SCT_TRIAL_DBG=1` (`probe_ratio_is_large_2_cells`), `psnr_diff` is below the
/// 0.9 dB arm and `psnr_diff / palette_ratio` is between 2 and 4 (so neither the
/// 0.9 dB arm nor the `> 4` arm fires):
///
/// | cell | psnr_diff | palette_ratio | diff / ratio | trial b0 -> b1 | iso (dB) | C 2-pass | Zenaom |
/// |---|---|---|---|---|---|---|---|
/// | 256x128 patch64x64 amp25 | 0.2509 | 0.125 | 2.01 | 73 -> 91 | -1.66 | yes | no |
/// | 256x128 patch64x64 amp35 | 0.2742 | 0.125 | 2.19 | 94 -> 95 | +0.18 | yes | yes |
/// | 256x128 patch64x64 amp50 | 0.4085 | 0.125 | 3.27 | 118 -> 98 | +2.02 | yes | yes |
/// | 256x128 patch80x64 amp35 | 0.2836 | 0.125 | 2.27 | 103 -> 100 | +0.54 | yes | yes |
/// | 256x128 patch80x64 amp50 | 0.3862 | 0.125 | 3.09 | 139 -> 119 | +1.73 | yes | yes |
/// | 256x256 patch64x64 amp25 | 0.1276 | 0.0625 | 2.04 | 104 -> 114 | -0.67 | yes | no |
/// | 256x256 patch64x64 amp35 | 0.1629 | 0.0625 | 2.61 | 127 -> 125 | +0.30 | yes | yes |
/// | 256x256 patch64x64 amp50 | 0.2230 | 0.0625 | 3.57 | 151 -> 121 | +2.14 | yes | yes |
/// | 256x256 patch80x64 amp50 | 0.1935 | 0.0625 | 3.10 | 176 -> 149 | +1.64 | yes | yes |
/// | 256x256 patch96x64 amp25 | 0.1305 | 0.0625 | 2.09 | 125 -> 137 | -0.66 | yes | no |
/// | 256x256 patch96x64 amp35 | 0.1444 | 0.0625 | 2.31 | 148 -> 142 | +0.50 | yes | yes |
///
/// Under the v3.14.1 rule every one of them is a "no", and the one-pass
/// `LibaomExact` stream never runs the trial at all. Under v3.15.1 + Zenaom's
/// rate-aware guard, all 8 `amp35`/`amp50` cells agree with C two-pass (`yes`),
/// while the 3 low-contrast `amp25` cells whose pass-1 trial at `q=244`
/// inflates trial bytes (`iso = -0.66..-1.66 dB`) are rejected by Zenaom while
/// C's rate-blind two-pass oracle still flips.
///
/// **Honest limit, measured:** on cells within ~7% of the `diff / ratio = 2` line
/// the two sides can disagree, because C's two-pass trial PSNRs are not the port's
/// to the last digit (256x128 patch80x64 amp25: port 24.7455 / 24.9816, C 24.7149 /
/// 24.9699 — 0.003-0.03 dB apart; the port says no at 1.89, C says yes). Those cells
/// are deliberately not here; this is a decision gate for the v3.15 ratio arm
/// paired with Zenaom's rate guard, not a numeric PSNR parity gate.
#[test]
fn zenaom_trial_ratio_arm_and_rate_guard_cells() {
    c::ref_init();
    // Iso-rate winners at trial q=244 on libaom v3.15's `ratio_is_large_2` arm
    // (pass 1 cuts trial bytes -2.9%..-16.9% with iso +0.54..+2.02 dB): BOTH C
    // two-pass and Zenaom's rate-aware trial flip.
    let rd_winners = [
        (256usize, 128usize, 64usize, 64usize, 50i32),
        (256, 128, 80, 64, 35),
        (256, 256, 80, 64, 50),
    ];
    // Low-contrast `amp25` cells whose pass-1 trial at q=244 inflates trial
    // bytes +9.6%..+24.7% for +0.13..+0.25 dB (iso -0.66..-1.66 dB under the
    // empirical 6.0 dB/doubling compensation; full-encode results are mixed
    // across CQs). C's rate-blind two-pass trial still flips; Zenaom's rate
    // guard rejects them cleanly.
    let rate_inflating = [
        (256usize, 128usize, 64usize, 64usize, 25i32),
        (256, 256, 64, 64, 25),
        (256, 256, 96, 64, 25),
    ];
    // Cells where the trial genuinely declines (diff / ratio < 2, or below 0.1 dB):
    // both sides must say no, so the arm is not simply "always yes".
    let declines = [
        (256usize, 128usize, 64usize, 64usize, 15i32),
        (256, 256, 96, 64, 15),
    ];
    for &(w, h, pw, ph, amp) in rd_winners
        .iter()
        .chain(rate_inflating.iter())
        .chain(declines.iter())
    {
        let expect_zen = rd_winners.contains(&(w, h, pw, ph, amp));
        let expect_c = expect_zen || rate_inflating.contains(&(w, h, pw, ph, amp));
        let label = format!("{w}x{h} patch{pw}x{ph} amp{amp}");
        let (y, u, v) = planes_of(w, h, patched_sample_amp(w, h, pw, ph, amp));
        let mut cfg = cfg_for(w, h, 32, 0, KeyFrameMode::Zenaom);
        // A hint at/above SCM_TRIAL_HINT_MIN nominates the trial regardless of the
        // detector, so the DECISION is what is under test, not the nomination gate.
        cfg.screen_likelihood = Some(0.5);
        let zen = port(&y, &u, &v, &cfg);
        let exact = port(&y, &u, &v, &cfg_for(w, h, 32, 0, KeyFrameMode::LibaomExact));
        let c2 = c_two_pass(&y, &u, &v, w, h, 32, 0);
        assert!(
            !header_sct(&exact),
            "{label}: LibaomExact must not run the trial"
        );
        assert_eq!(header_sct(&zen), expect_zen, "{label}: port trial decision");
        assert_eq!(
            header_sct(&c2),
            expect_c,
            "{label}: C two-pass trial decision"
        );
        // Conformance of the flipped stream through the real C decoder.
        if expect_zen {
            let c_dec = c::ref_decode_av1_kf(&zen, w, h);
            let p_dec = aom_decode::frame::decode_frame_obus(&zen)
                .unwrap_or_else(|e| panic!("{label}: port decode: {e}"));
            assert_eq!(
                (&p_dec.y, &p_dec.u, &p_dec.v),
                (&c_dec.y, &c_dec.u, &c_dec.v),
                "{label}"
            );
        }
    }
}

/// Small UI patch inside a larger photographic frame (`512x512` with `64x64`
/// UI patch -> `palette_ratio = 0.0156`, below 2.5%): trial pass 1 strongly
/// wins on both PSNR and bytes (`b0 ~ 343 -> b1 ~ 241`, `iso ~ +3.15 dB`), so
/// the rate-aware guard must allow the flip (no artificial palette-ratio floor
/// blocking C's `palette_ratio >= 0.0001` small-patch escape hatch).
#[test]
fn zenaom_rate_guard_preserves_small_patch_ui_win() {
    c::ref_init();
    let (w, h) = (512usize, 512usize);
    let (y, u, v) = planes_of(w, h, patched_sample(w, h, 64, 64));
    let mut cfg = cfg_for(w, h, 32, 3, KeyFrameMode::Zenaom);
    cfg.screen_likelihood = Some(1.0);
    let zen = port(&y, &u, &v, &cfg);
    let exact = port(&y, &u, &v, &cfg_for(w, h, 32, 3, KeyFrameMode::LibaomExact));
    assert!(
        !header_sct(&exact),
        "LibaomExact must stay detector-negative"
    );
    assert!(
        header_sct(&zen),
        "Zenaom rate guard must preserve small-patch UI win (palette_ratio=0.0156, iso>+3 dB)"
    );
    let c_dec = c::ref_decode_av1_kf(&zen, w, h);
    let p_dec = aom_decode::frame::decode_frame_obus(&zen).expect("port decode");
    assert_eq!(
        (&p_dec.y, &p_dec.u, &p_dec.v),
        (&c_dec.y, &c_dec.u, &c_dec.v)
    );
}

/// Deterministic flat anti-aliased illustration: overlapping radially-shaded
/// discs with soft anti-aliased boundaries on a solid canvas. Mirrors the
/// real flat-illustration failure mode where C's rate-blind trial flips on
/// ~1.6% palette usage while inflating trial bytes (`iso < 0`) and full-encode
/// bytes (`cq=44`: `892 B -> 899 B` `+0.78%` for `+0.048 dB` at speed 0;
/// `seed=19` at speed 4 with CDEF+LR: `cq=44` `+3.12%` bytes for `+0.13 dB`,
/// `cq=54` `+2.04%` bytes for `+0.02 dB`).
fn flat_aa_illustration_planes(n: usize, seed: u32) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let mut s = seed.wrapping_mul(2_654_435_761) | 1;
    let mut rnd = |m: u32| {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s % m
    };
    let mut img = vec![[240.0f64, 236.0, 220.0]; n * n];
    for _ in 0..16 + (seed as usize % 8) {
        let (cx, cy, r) = (
            rnd(n as u32) as f64,
            rnd(n as u32) as f64,
            14.0 + rnd(n as u32 / 5) as f64,
        );
        let col = [rnd(256) as f64, rnd(256) as f64, rnd(256) as f64];
        let soft = 1.5 + rnd(3) as f64;
        for y in 0..n {
            for x in 0..n {
                let d = ((x as f64 - cx).powi(2) + (y as f64 - cy).powi(2)).sqrt();
                let t = ((r - d) / soft + 0.5).clamp(0.0, 1.0);
                if t > 0.0 {
                    let sh = 1.0 - 0.08 * (d / r).min(1.0);
                    let p = &mut img[y * n + x];
                    for k in 0..3 {
                        p[k] += (col[k] * sh - p[k]) * t;
                    }
                }
            }
        }
    }
    let ycc: Vec<[f64; 3]> = img
        .iter()
        .map(|p| {
            let y = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
            [y, (p[2] - y) / 1.772 + 128.0, (p[0] - y) / 1.402 + 128.0]
        })
        .collect();
    let y: Vec<u16> = ycc
        .iter()
        .map(|p| p[0].round().clamp(0.0, 255.0) as u16)
        .collect();
    let h = n / 2;
    let sub = |k: usize| -> Vec<u16> {
        (0..h * h)
            .map(|i| {
                let (r, c) = (i / h * 2, i % h * 2);
                ((ycc[r * n + c][k]
                    + ycc[r * n + c + 1][k]
                    + ycc[(r + 1) * n + c][k]
                    + ycc[(r + 1) * n + c + 1][k])
                    / 4.0)
                    .round()
                    .clamp(0.0, 255.0) as u16
            })
            .collect()
    };
    (y, sub(1), sub(2))
}

/// Regression guard for flat anti-aliased illustrations: C's rate-blind
/// two-pass trial flips `allow_screen_content_tools` on when pass 1 inflates
/// trial bytes (`b0=366 -> b1=376`, `iso=-0.0113 dB`), whereas `Zenaom`'s
/// rate-aware guard rejects the flip and stays identical to `LibaomExact`.
/// Note: this cell sits 0.06 dB below the `+0.05 dB` threshold (`366` vs `376`
/// trial bytes), so unrelated search changes could shift its margin.
#[test]
fn zenaom_rate_guard_rejects_flat_aa_illustration_byte_inflation() {
    c::ref_init();
    let n = 256usize;
    let (y, u, v) = flat_aa_illustration_planes(n, 20);
    let exact = port(&y, &u, &v, &cfg_for(n, n, 44, 0, KeyFrameMode::LibaomExact));
    let mut cfg = cfg_for(n, n, 44, 0, KeyFrameMode::Zenaom);
    cfg.screen_likelihood = Some(1.0);
    let zen = port(&y, &u, &v, &cfg);
    let c2 = c_two_pass(&y, &u, &v, n, n, 44, 0);
    assert!(
        !header_sct(&exact),
        "flat AA illustration must stay detector-negative under LibaomExact"
    );
    assert!(
        header_sct(&c2),
        "anti-vacuity: C's rate-blind two-pass trial must flip on this flat AA illustration"
    );
    assert!(
        !header_sct(&zen),
        "Zenaom's rate-aware guard must reject the byte-inflating flat AA illustration flip"
    );
    assert_eq!(
        zen, exact,
        "rejected trial must leave stream identical to LibaomExact"
    );
}
