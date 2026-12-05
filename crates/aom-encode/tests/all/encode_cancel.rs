//! The ENCODER's cooperative cancellation, which until now did not exist.
//!
//! The decoder has had a stop token since the zen hardening work; the encoder
//! had none, and that is not a theoretical gap — with screen-content tools on,
//! the IntraBC DV search runs ~80 s on a single 1080p screenshot at
//! `--cpu-used 6` against ~1 s for the oracle (CLAUDE.md KB-41's perf note),
//! and a `--cpu-used 4` cell has been observed not finishing in 40 minutes. A
//! caller had no way to say "stop".
//!
//! Three properties, and the third is the one that makes the first two mean
//! something:
//!
//! 1. a token that never fires produces the **byte-identical** stream
//!    `encode_key_frame` produces — the poll is inert;
//! 2. a token that fires is **observed**, and the encode returns
//!    `KeyFrameError::Cancelled` rather than a stream;
//! 3. it is observed **partway through**, at a bounded cadence — not merely at
//!    the end, which a `check()` in the return path would also satisfy while
//!    saving a caller nothing.

use aom_encode::key_frame::{
    Deadline, EncodeConfig, KeyFrameConfig, KeyFrameError, KeyFramePlanes, encode_key_frame,
    encode_key_frame_with,
};
use aom_encode::video::{GoodVideoConfig, LookaheadGoodEncoder};
use enough::{Stop, StopReason};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// Never stops, but counts how many times it was asked. The count IS the
/// cadence measurement: a poll that only happened once is not cancellation.
struct CountingStop(AtomicUsize);
impl Stop for CountingStop {
    fn check(&self) -> Result<(), StopReason> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// Stops after `n` polls, so the cancellation lands at a known point in the
/// walk rather than at whichever instant a wall-clock racer happens to fire.
struct StopAfter(AtomicUsize);
impl Stop for StopAfter {
    fn check(&self) -> Result<(), StopReason> {
        if self.0.fetch_sub(1, Ordering::Relaxed) == 0 {
            return Err(StopReason::Cancelled);
        }
        Ok(())
    }
}

/// Textured, non-flat source: a flat frame codes to a handful of skip blocks
/// and would leave the search with almost nothing to interrupt.
fn planes(cfg: &KeyFrameConfig) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let (w, h) = (cfg.width, cfg.height);
    let (cw, ch) = cfg.chroma_dims();
    let mk = |pw: usize, ph: usize, seed: u32| {
        let mut v = Vec::with_capacity(pw * ph);
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        for y in 0..ph {
            for x in 0..pw {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                v.push((((x * 7 + y * 5) as u32 & 0xff) + ((s >> 26) & 0x3f)) as u16 & 0xff);
            }
        }
        v
    };
    (mk(w, h, 1), mk(cw, ch, 2), mk(cw, ch, 3))
}

fn cell() -> KeyFrameConfig {
    // 384x256 = 6x4 superblocks at SB64, so the search walks 4 superblock ROWS
    // and a per-row poll has something to be a cadence OVER.
    let mut c = KeyFrameConfig::allintra_speed0(384, 256, 8, false, 1, 1, 32);
    c.cpu_used = 6;
    c
}

/// (1) INERT: a never-firing token must not move a single byte, and (3) the
/// poll must happen more than once per encode.
#[test]
fn a_never_firing_token_is_byte_inert_and_polled_per_superblock_row() {
    let cfg = cell();
    let (y, u, v) = planes(&cfg);
    let p = || KeyFramePlanes::new(&y, &u, &v);

    let baseline = encode_key_frame(p(), &cfg).expect("baseline encode");
    let counter = CountingStop(AtomicUsize::new(0));
    let with_token = encode_key_frame_with(p(), &cfg, &EncodeConfig::new().with_stop(&counter))
        .expect("a never-firing token cannot cancel");

    assert_eq!(
        with_token, baseline,
        "a stop token that never fires must produce the byte-identical stream"
    );

    // 6x4 superblocks: 24 per-SB search polls + 4 repack-row polls + 1
    // per-tile repack pre-check. The exact number is an implementation detail;
    // that it SCALES with the frame rather than being 1 is the property.
    let polls = counter.0.load(Ordering::Relaxed);
    assert!(
        polls >= 4,
        "the token must be polled at least once per superblock row (4 rows \
         here), got {polls} — a single poll is not a cancellation cadence"
    );
    println!(
        "384x256 cq32 s6: {polls} polls, {} B (inert)",
        baseline.len()
    );
}

/// (2) OBSERVED, and (3) observed PARTWAY THROUGH. Cancelling at the very first
/// poll and at a later one must both return `Cancelled` — and the encode must
/// stop, which is what distinguishes a real poll site from a `check()` bolted
/// onto the return path.
#[test]
fn a_firing_token_cancels_the_encode_at_a_bounded_point() {
    let cfg = cell();
    let (y, u, v) = planes(&cfg);
    let p = || KeyFramePlanes::new(&y, &u, &v);

    // How many polls a full encode takes, so "partway" is a measured fraction
    // rather than a guess.
    let counter = CountingStop(AtomicUsize::new(0));
    encode_key_frame_with(p(), &cfg, &EncodeConfig::new().with_stop(&counter))
        .expect("uncancelled");
    let total = counter.0.load(Ordering::Relaxed);
    assert!(total >= 4, "need a multi-poll encode to cancel partway");

    for budget in [0usize, 1, total / 2] {
        let token = StopAfter(AtomicUsize::new(budget));
        let r = encode_key_frame_with(p(), &cfg, &EncodeConfig::new().with_stop(&token));
        match r {
            Err(KeyFrameError::Cancelled(_)) => {}
            Err(e) => panic!("budget {budget}: wrong error {e}"),
            Ok(bytes) => panic!(
                "budget {budget} of {total} polls: the encode ran to completion \
                 ({} B) — the token was not observed",
                bytes.len()
            ),
        }
    }
    println!(
        "384x256 cq32 s6: cancelled at poll budgets 0, 1 and {} of {total}",
        total / 2
    );
}

#[test]
fn lookahead_cancellation_allows_retry_and_byte_exact_drain() {
    let encoder = || {
        let config = GoodVideoConfig::new(128, 128, 8, 42)
            .with_cdef(false)
            .with_loop_restoration(false);
        let mut encoder = LookaheadGoodEncoder::new(config).unwrap();
        encoder.set_alt_ref_gop(4, 1).unwrap();
        let (mut y, u, v) = planes(&KeyFrameConfig::allintra_speed0(
            128, 128, 8, false, 1, 1, 42,
        ));
        for value in 0..4 {
            y[0] = value;
            let frame = KeyFramePlanes::new(&y, &u, &v);
            assert!(
                encoder
                    .encode(frame, &EncodeConfig::new())
                    .unwrap()
                    .is_none()
            );
        }
        (encoder, y, u, v)
    };
    let opts = EncodeConfig::new();

    // A fifth source starts a full GOP. Finishing without it starts a short GOP.
    for submit_fifth_frame in [true, false] {
        let (mut baseline, y, u, v) = encoder();
        let frame = KeyFramePlanes::new(&y, &u, &v);
        let start_group = |encoder: &mut LookaheadGoodEncoder, opts: &EncodeConfig<'_>| {
            if submit_fifth_frame {
                encoder.encode(frame, opts)
            } else {
                encoder.finish(opts)
            }
        };
        let counter = CountingStop(AtomicUsize::new(0));
        let baseline_first = start_group(&mut baseline, &EncodeConfig::new().with_stop(&counter))
            .unwrap()
            .unwrap();
        let polls = counter.0.load(Ordering::Relaxed);
        assert!(polls >= 4);

        let (mut retry, ..) = encoder();
        let stop = StopAfter(AtomicUsize::new(polls / 2));
        let error = start_group(&mut retry, &EncodeConfig::new().with_stop(&stop)).unwrap_err();
        assert!(matches!(error.error(), KeyFrameError::Cancelled(_)));
        assert_eq!(
            start_group(&mut retry, &opts).unwrap().unwrap(),
            baseline_first
        );

        let mut units = 1;
        while let Some(expected) = baseline.finish(&opts).unwrap() {
            assert_eq!(retry.finish(&opts).unwrap().unwrap(), expected);
            units += 1;
        }
        assert_eq!(units, 4 + usize::from(submit_fifth_frame));
        assert!(retry.finish(&opts).unwrap().is_none());
        assert!(retry.finish(&opts).unwrap().is_none());
        assert!(retry.encode(frame, &opts).is_err());
    }
}

/// The refusal must be distinguishable from every other refusal — a router that
/// cannot tell "you cancelled" from "unsupported configuration" will retry the
/// wrong thing.
#[test]
fn cancellation_is_its_own_error_and_does_not_collide_with_unsupported() {
    let cfg = cell();
    let (y, u, v) = planes(&cfg);
    let token = StopAfter(AtomicUsize::new(0));
    let cancelled = encode_key_frame_with(
        KeyFramePlanes::new(&y, &u, &v),
        &cfg,
        &EncodeConfig::new().with_stop(&token),
    )
    .expect_err("must cancel");

    let mut bad = cfg;
    bad.cq_level = 64;
    let unsupported =
        encode_key_frame(KeyFramePlanes::new(&[], &[], &[]), &bad).expect_err("must refuse");

    assert_ne!(cancelled, unsupported);
    assert!(matches!(cancelled, KeyFrameError::Cancelled(_)));
    assert!(matches!(unsupported, KeyFrameError::Unsupported(_)));
    // And a cancellation must SAY so: a router surfacing this to a user should
    // not have to match on the variant to get a readable reason.
    assert!(
        cancelled.to_string().contains("cancelled"),
        "Display must name the cancellation: {cancelled}"
    );
}

/// The shipped `Deadline` token IS the DoS/timeout path: an elapsed deadline
/// cancels promptly and reports `TimedOut` (transient — a router may retry
/// with a longer bound), while a generous deadline is byte-inert.
#[test]
fn deadline_token_times_out_the_encode() {
    let cfg = cell();
    let (y, u, v) = planes(&cfg);
    let p = || KeyFramePlanes::new(&y, &u, &v);

    let elapsed = Deadline::after(Duration::ZERO);
    let r = encode_key_frame_with(p(), &cfg, &EncodeConfig::new().with_stop(&elapsed));
    match r {
        Err(KeyFrameError::Cancelled(reason)) => {
            assert!(
                reason.is_timed_out() && reason.is_transient(),
                "an elapsed Deadline must report TimedOut, got {reason:?}"
            );
        }
        Err(e) => panic!("wrong error {e}"),
        Ok(b) => panic!(
            "elapsed Deadline encoded {} B — the token was not observed",
            b.len()
        ),
    }

    // And the same machinery must not disturb an encode whose deadline is
    // nowhere near: byte-identical to the no-token baseline.
    let baseline = encode_key_frame(p(), &cfg).expect("baseline");
    let generous = Deadline::after(Duration::from_secs(600));
    let timed = encode_key_frame_with(p(), &cfg, &EncodeConfig::new().with_stop(&generous))
        .expect("a far-future deadline cannot cancel");
    assert_eq!(timed, baseline);
}
