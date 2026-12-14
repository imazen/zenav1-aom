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
use aom_encode::video::{GoodVideoConfig, LookaheadGoodEncoder, LowDelayGoodEncoder};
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

struct PhaseRecord {
    name: String,
    weight: u64,
    total: how_far::Total,
    advanced: AtomicUsize,
    outcome: std::sync::Mutex<Option<how_far::Outcome>>,
}

struct RecordingPulse {
    remaining_polls: Option<AtomicUsize>,
    stop_reason: StopReason,
    phases: std::sync::Mutex<Vec<std::sync::Arc<PhaseRecord>>>,
    issues: std::sync::Mutex<Vec<how_far::PlanError>>,
}

impl RecordingPulse {
    fn unlimited() -> Self {
        Self {
            remaining_polls: None,
            stop_reason: StopReason::Cancelled,
            phases: std::sync::Mutex::new(Vec::new()),
            issues: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn stop_after(polls: usize, reason: StopReason) -> Self {
        Self {
            remaining_polls: Some(AtomicUsize::new(polls)),
            stop_reason: reason,
            phases: std::sync::Mutex::new(Vec::new()),
            issues: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn snapshot(&self) -> Vec<(String, u64, how_far::Total, usize, Option<how_far::Outcome>)> {
        self.phases
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|p| {
                (
                    p.name.clone(),
                    p.weight,
                    p.total,
                    p.advanced.load(Ordering::Relaxed),
                    *p.outcome
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                )
            })
            .collect()
    }

    fn issues(&self) -> Vec<how_far::PlanError> {
        self.issues
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

struct RecordingChild<'a> {
    root: &'a RecordingPulse,
    record: std::sync::Arc<PhaseRecord>,
}

impl Stop for RecordingPulse {
    fn check(&self) -> Result<(), StopReason> {
        if let Some(rem) = &self.remaining_polls
            && rem.fetch_sub(1, Ordering::Relaxed) == 0
        {
            return Err(self.stop_reason);
        }
        Ok(())
    }
    fn may_stop(&self) -> bool {
        self.remaining_polls.is_some()
    }
}

impl how_far::Report for RecordingPulse {
    fn advance(&self, _completed: u64) {}
    fn may_report(&self) -> bool {
        true
    }
}

impl how_far::Pulse for RecordingPulse {
    fn record_issue(&self, error: how_far::PlanError) {
        self.issues
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(error);
    }

    fn split(
        &self,
        _execution: how_far::Execution,
        parts: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        how_far::PhaseSpec::validate_split(parts)?;
        let mut phases = self
            .phases
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut children = Vec::with_capacity(parts.len());
        for part in parts {
            let record = std::sync::Arc::new(PhaseRecord {
                name: part.name.to_string(),
                weight: part.weight,
                total: part.total,
                advanced: AtomicUsize::new(0),
                outcome: std::sync::Mutex::new(None),
            });
            phases.push(std::sync::Arc::clone(&record));
            children.push(how_far::Child::new(RecordingChild { root: self, record }));
        }
        Ok(children)
    }
}

impl Stop for RecordingChild<'_> {
    fn check(&self) -> Result<(), StopReason> {
        self.root.check()
    }
    fn may_stop(&self) -> bool {
        self.root.may_stop()
    }
}

impl how_far::Report for RecordingChild<'_> {
    fn advance(&self, completed: u64) {
        self.record
            .advanced
            .fetch_add(completed as usize, Ordering::Relaxed);
    }
    fn may_report(&self) -> bool {
        true
    }
}

impl how_far::Pulse for RecordingChild<'_> {
    fn record_issue(&self, error: how_far::PlanError) {
        self.root.record_issue(error);
    }

    fn split(
        &self,
        execution: how_far::Execution,
        parts: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        self.root.split(execution, parts)
    }
}

impl how_far::ChildPulse for RecordingChild<'_> {
    fn finish(self: Box<Self>, outcome: how_far::Outcome) -> Result<(), how_far::PlanError> {
        *self
            .record
            .outcome
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(outcome);
        Ok(())
    }
}

#[test]
fn pulse_reports_weighted_phases_for_encode_and_decode_and_is_byte_inert() {
    let cfg = cell();
    let (y, u, v) = planes(&cfg);
    let p = || KeyFramePlanes::new(&y, &u, &v);

    let baseline = encode_key_frame(p(), &cfg).expect("baseline encode");
    let enc_pulse = RecordingPulse::unlimited();
    let with_pulse = encode_key_frame_with(p(), &cfg, &EncodeConfig::new().with_pulse(&enc_pulse))
        .expect("unlimited pulse cannot cancel");

    assert_eq!(with_pulse, baseline, "Pulse must be byte-inert");
    assert!(
        enc_pulse.issues().is_empty(),
        "unexpected encode pulse protocol issues: {:?}",
        enc_pulse.issues()
    );
    let enc_phases = enc_pulse.snapshot();
    let names: Vec<&str> = enc_phases.iter().map(|(n, ..)| n.as_str()).collect();
    assert_eq!(
        names,
        vec!["tile_search", "loop_filter", "cdef", "restoration", "pack"]
    );
    // 384x256 @ SB64 = 6x4 = 24 superblocks.
    assert_eq!(enc_phases[0].2, how_far::Total::Exact(24));
    assert_eq!(enc_phases[0].3, 24, "tile_search must advance all 24 SBs");
    assert_eq!(enc_phases[4].2, how_far::Total::Exact(24));
    assert_eq!(enc_phases[4].3, 24, "pack must advance all 24 SBs");
    for (name, _, _, _, outcome) in &enc_phases {
        assert_eq!(
            *outcome,
            Some(how_far::Outcome::Succeeded),
            "encode phase {name} must complete cleanly"
        );
    }

    // Round-trip decode with Pulse on DecodeConfig.
    let dec_pulse = RecordingPulse::unlimited();
    let decoded = aom_decode::frame::decode_frame_obus_with(
        &with_pulse,
        &aom_decode::DecodeConfig::new().with_pulse(&dec_pulse),
    )
    .expect("decode with unlimited pulse");
    assert_eq!((decoded.width, decoded.height), (384, 256));
    assert!(
        dec_pulse.issues().is_empty(),
        "unexpected decode pulse protocol issues: {:?}",
        dec_pulse.issues()
    );
    let dec_phases = dec_pulse.snapshot();
    let dec_names: Vec<&str> = dec_phases.iter().map(|(n, ..)| n.as_str()).collect();
    assert_eq!(dec_names, vec!["tile_decode", "post_filters", "output"]);
    assert!(
        dec_phases[0].3 >= 4,
        "tile_decode must advance per SB row (got {})",
        dec_phases[0].3
    );
    for (name, _, _, _, outcome) in &dec_phases {
        assert_eq!(
            *outcome,
            Some(how_far::Outcome::Succeeded),
            "decode phase {name} must complete cleanly"
        );
    }

    // Decode cancellation via Pulse.
    let dec_cancel = RecordingPulse::stop_after(2, StopReason::TimedOut);
    let dec_err = aom_decode::frame::decode_frame_obus_with(
        &with_pulse,
        &aom_decode::DecodeConfig::new().with_pulse(&dec_cancel),
    )
    .expect_err("stopping pulse must cancel decode");
    assert!(
        matches!(
            dec_err,
            aom_decode::DecodeError::Cancelled(StopReason::TimedOut)
        ),
        "expected Cancelled(TimedOut), got {dec_err:?}"
    );
    assert!(dec_cancel.issues().is_empty());
    assert!(
        dec_cancel
            .snapshot()
            .iter()
            .any(|(_, _, _, _, o)| *o == Some(how_far::Outcome::Cancelled)),
        "cancelled decode must mark active phase Cancelled"
    );
}

#[test]
fn pulse_latch_preserves_timed_out_and_combines_with_stop() {
    let cfg = cell();
    let (y, u, v) = planes(&cfg);
    let p = || KeyFramePlanes::new(&y, &u, &v);

    // Fire-once TimedOut token: fires TimedOut on poll 2, then returns Ok(()) on
    // subsequent polls. LatchedStop must preserve TimedOut (never downgrade to Cancelled).
    struct FireOnceTimedOut(AtomicUsize);
    impl Stop for FireOnceTimedOut {
        fn check(&self) -> Result<(), StopReason> {
            if self.0.fetch_sub(1, Ordering::Relaxed) == 0 {
                Err(StopReason::TimedOut)
            } else {
                Ok(())
            }
        }
    }

    let fire_once = FireOnceTimedOut(AtomicUsize::new(2));
    let enc_pulse = RecordingPulse::unlimited();
    let err = encode_key_frame_with(
        p(),
        &cfg,
        &EncodeConfig::new()
            .with_pulse(&enc_pulse)
            .with_stop(&fire_once),
    )
    .expect_err("combined pulse + fire-once TimedOut must cancel");
    assert_eq!(
        err,
        KeyFrameError::Cancelled(StopReason::TimedOut),
        "LatchedStop must preserve StopReason::TimedOut across subsequent polls"
    );
    assert!(
        enc_pulse.issues().is_empty(),
        "cancelled encode must have 0 pulse protocol issues: {:?}",
        enc_pulse.issues()
    );
    assert!(
        enc_pulse
            .snapshot()
            .iter()
            .any(|(_, _, _, _, o)| *o == Some(how_far::Outcome::Cancelled)),
        "cancelled encode must mark active phase Cancelled"
    );
}

#[test]
fn arf_group_pulse_splits_keyframe_from_inter_frames() {
    use std::sync::{Arc, Mutex};

    struct TreeNode {
        name: String,
        weight: u64,
        total: how_far::Total,
        completed: u64,
        branched: bool,
        outcome: Option<how_far::Outcome>,
        children: Vec<Arc<Mutex<TreeNode>>>,
    }

    impl TreeNode {
        fn new(name: &str, weight: u64, total: how_far::Total) -> Self {
            Self {
                name: name.to_string(),
                weight,
                total,
                completed: 0,
                branched: false,
                outcome: None,
                children: Vec::new(),
            }
        }

        fn fraction(&self) -> Option<f64> {
            if matches!(
                self.outcome,
                Some(how_far::Outcome::Succeeded | how_far::Outcome::Skipped)
            ) {
                return Some(1.0);
            }
            if self.children.is_empty() {
                return match self.total {
                    how_far::Total::Exact(n) if n > 0 => {
                        Some((self.completed as f64 / n as f64).clamp(0.0, 1.0))
                    }
                    how_far::Total::Estimated(n) if n > 0 => {
                        Some((self.completed as f64 / n as f64).clamp(0.0, 1.0))
                    }
                    _ => None,
                };
            }
            let sum: f64 = self
                .children
                .iter()
                .map(|c| {
                    c.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .weight as f64
                })
                .sum();
            let mut acc = 0.0;
            for child in &self.children {
                let guard = child
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                acc += (guard.weight as f64 / sum) * guard.fraction().unwrap_or(0.0);
            }
            Some(acc.clamp(0.0, 1.0))
        }
    }

    struct TreeState {
        root: Arc<Mutex<TreeNode>>,
        issues: Mutex<Vec<how_far::PlanError>>,
        discarded_reports: AtomicUsize,
        fraction_after_key_frame: Mutex<Option<f64>>,
    }

    struct TreeNodePulse {
        state: Arc<TreeState>,
        node: Arc<Mutex<TreeNode>>,
    }

    impl Stop for TreeNodePulse {
        fn check(&self) -> Result<(), StopReason> {
            Ok(())
        }
        fn may_stop(&self) -> bool {
            false
        }
    }

    impl how_far::Report for TreeNodePulse {
        fn advance(&self, completed: u64) {
            let mut guard = self
                .node
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.branched {
                self.state.discarded_reports.fetch_add(1, Ordering::Relaxed);
                return;
            }
            guard.completed = guard.completed.saturating_add(completed);
        }
        fn may_report(&self) -> bool {
            !self
                .node
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .branched
        }
    }

    impl how_far::Pulse for TreeNodePulse {
        fn record_issue(&self, error: how_far::PlanError) {
            self.state
                .issues
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(error);
        }

        fn split(
            &self,
            _execution: how_far::Execution,
            parts: &[how_far::PhaseSpec<'_>],
        ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
            how_far::PhaseSpec::validate_split(parts)?;
            let mut guard = self
                .node
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.branched || guard.outcome.is_some() {
                return Err(how_far::PlanError::AlreadyInUse);
            }
            guard.branched = true;
            let mut children = Vec::with_capacity(parts.len());
            for part in parts {
                let child_node = Arc::new(Mutex::new(TreeNode::new(
                    part.name,
                    part.weight,
                    part.total,
                )));
                guard.children.push(Arc::clone(&child_node));
                children.push(how_far::Child::new(TreeNodePulse {
                    state: Arc::clone(&self.state),
                    node: child_node,
                }));
            }
            Ok(children)
        }
    }

    impl how_far::ChildPulse for TreeNodePulse {
        fn finish(self: Box<Self>, outcome: how_far::Outcome) -> Result<(), how_far::PlanError> {
            let name = {
                let mut guard = self
                    .node
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.outcome = Some(outcome);
                guard.name.clone()
            };
            if name == "key_frame" {
                let root_frac = self
                    .state
                    .root
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .fraction()
                    .unwrap_or(0.0);
                *self
                    .state
                    .fraction_after_key_frame
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(root_frac);
            }
            Ok(())
        }
    }

    let make_encoder = || {
        let config = GoodVideoConfig::new(128, 128, 8, 42);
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

    let (mut baseline, y_b, u_b, v_b) = make_encoder();
    let baseline_unit = baseline
        .encode(KeyFramePlanes::new(&y_b, &u_b, &v_b), &EncodeConfig::new())
        .unwrap()
        .unwrap();

    let (mut tracked, y_t, u_t, v_t) = make_encoder();
    let root = Arc::new(Mutex::new(TreeNode::new(
        "arf_group",
        1,
        how_far::Total::Unknown,
    )));
    let state = Arc::new(TreeState {
        root: Arc::clone(&root),
        issues: Mutex::new(Vec::new()),
        discarded_reports: AtomicUsize::new(0),
        fraction_after_key_frame: Mutex::new(None),
    });
    let root_pulse = TreeNodePulse {
        state: Arc::clone(&state),
        node: Arc::clone(&root),
    };

    let tracked_unit = tracked
        .encode(
            KeyFramePlanes::new(&y_t, &u_t, &v_t),
            &EncodeConfig::new().with_pulse(&root_pulse),
        )
        .unwrap()
        .unwrap();
    assert_eq!(tracked_unit, baseline_unit, "Pulse must be byte-inert");

    let issues = state
        .issues
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert!(
        issues.is_empty(),
        "unexpected ARF group pulse protocol issues: {issues:?}"
    );
    assert_eq!(
        state.discarded_reports.load(Ordering::Relaxed),
        0,
        "inter-frame reports must not be discarded by a branched parent"
    );

    let after_kf = state
        .fraction_after_key_frame
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .expect("key_frame child phase must complete");
    assert!(
        after_kf < 1.0,
        "parent progress must stay below 100% after key_frame finishes while inter frames remain (got {after_kf})"
    );

    let root_guard = root
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let child_names: Vec<String> = root_guard
        .children
        .iter()
        .map(|c| {
            c.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .name
                .clone()
        })
        .collect();
    assert_eq!(
        child_names[0], "key_frame",
        "first ARF child must be key_frame, got {child_names:?}"
    );
    assert!(
        child_names.len() >= 5,
        "ARF group must create dedicated child branches for keyframe and subsequent inter frames, got {child_names:?}"
    );
    let kf_sub_names: Vec<String> = root_guard.children[0]
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .children
        .iter()
        .map(|c| {
            c.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .name
                .clone()
        })
        .collect();
    assert_eq!(
        kf_sub_names,
        vec!["tile_search", "loop_filter", "cdef", "restoration", "pack"]
    );
    for child in &root_guard.children {
        let guard = child
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(
            matches!(
                guard.outcome,
                Some(how_far::Outcome::Succeeded | how_far::Outcome::Skipped)
            ),
            "ARF child {} did not finish cleanly: {:?}",
            guard.name,
            guard.outcome
        );
    }
    let final_frac = root_guard
        .fraction()
        .expect("completed ARF group must report a fraction");
    assert!(
        (final_frac - 1.0).abs() < 1e-12,
        "parent progress must reach 100% once all frames in the ARF group finish (got {final_frac})"
    );
}

#[test]
fn lowdelay_inter_one_shot_stop_and_pulse_latch_timed_out_at_partition_root() {
    struct FireOnceTimedOut(AtomicUsize);
    impl Stop for FireOnceTimedOut {
        fn check(&self) -> Result<(), StopReason> {
            if self.0.fetch_sub(1, Ordering::Relaxed) == 0 {
                Err(StopReason::TimedOut)
            } else {
                Ok(())
            }
        }
    }

    struct FireOncePulse(AtomicUsize);
    impl how_far::Stop for FireOncePulse {
        fn check(&self) -> Result<(), StopReason> {
            if self.0.fetch_sub(1, Ordering::Relaxed) == 0 {
                Err(StopReason::TimedOut)
            } else {
                Ok(())
            }
        }
    }
    impl how_far::Report for FireOncePulse {
        fn advance(&self, _n: u64) {}
        fn may_report(&self) -> bool {
            false
        }
    }
    impl how_far::Pulse for FireOncePulse {
        fn split(
            &self,
            _execution: how_far::Execution,
            _parts: &[how_far::PhaseSpec<'_>],
        ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
            Err(how_far::PlanError::Unsupported)
        }
    }

    let cfg = GoodVideoConfig::new(64, 64, 8, 32);
    let plane_cfg = KeyFrameConfig::allintra_speed0(64, 64, 8, false, 1, 1, 32);
    let (y, u, v) = planes(&plane_cfg);
    let mut y2 = y.clone();
    for px in &mut y2 {
        *px = px.saturating_add(7) & 0xff;
    }

    let mut enc = LowDelayGoodEncoder::new(cfg).expect("init low-delay encoder");
    let _kf = enc
        .encode(KeyFramePlanes::new(&y, &u, &v), &EncodeConfig::new())
        .expect("keyframe must encode");

    // Poll 0 hits opts.check_stop(), poll 1 hits the SB-loop poll in
    // pack_tile_lr_pulse, poll 2 hits the root rd_pick_partition_real poll
    // (partition_pick.rs:3671), and later polls hit deeper nodes. Every
    // one-shot fire must return Cancelled(TimedOut) rather than hitting the
    // `found` assert in pack.rs after a transient Ok(()).
    for fire_on_poll in 0..=8 {
        let stop = FireOnceTimedOut(AtomicUsize::new(fire_on_poll));
        let err = enc
            .encode(
                KeyFramePlanes::new(&y2, &u, &v),
                &EncodeConfig::new().with_stop(&stop),
            )
            .expect_err("one-shot Stop must cancel inter encode");
        assert_eq!(
            *err.error(),
            KeyFrameError::Cancelled(StopReason::TimedOut),
            "one-shot Stop at poll {fire_on_poll} must return Cancelled(TimedOut)"
        );

        let pulse = FireOncePulse(AtomicUsize::new(fire_on_poll));
        let err = enc
            .encode(
                KeyFramePlanes::new(&y2, &u, &v),
                &EncodeConfig::new().with_pulse(&pulse),
            )
            .expect_err("one-shot Pulse must cancel inter encode");
        assert_eq!(
            *err.error(),
            KeyFrameError::Cancelled(StopReason::TimedOut),
            "one-shot Pulse at poll {fire_on_poll} must return Cancelled(TimedOut)"
        );
    }

    let _inter = enc
        .encode(KeyFramePlanes::new(&y2, &u, &v), &EncodeConfig::new())
        .expect("encoder state must remain usable after cancelled inter encodes");
}

#[test]
fn arf_group_child_phase_cancellation_is_not_masked_by_live_parent() {
    use std::sync::{Arc, Mutex};

    struct ChildMeta {
        name: String,
        outcome: Option<how_far::Outcome>,
    }

    struct LiveParentState {
        outcomes: Mutex<Vec<ChildMeta>>,
    }

    struct LiveParentPulse {
        state: Arc<LiveParentState>,
        cancel_self: bool,
        one_shot_remaining: AtomicUsize,
    }

    impl Stop for LiveParentPulse {
        fn check(&self) -> Result<(), StopReason> {
            if self.cancel_self && self.one_shot_remaining.fetch_sub(1, Ordering::Relaxed) == 0 {
                Err(StopReason::TimedOut)
            } else {
                Ok(())
            }
        }
    }

    impl how_far::Report for LiveParentPulse {
        fn advance(&self, _completed: u64) {}
        fn may_report(&self) -> bool {
            false
        }
    }

    impl how_far::Pulse for LiveParentPulse {
        fn split(
            &self,
            _execution: how_far::Execution,
            parts: &[how_far::PhaseSpec<'_>],
        ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
            how_far::PhaseSpec::validate_split(parts)?;
            let mut children = Vec::with_capacity(parts.len());
            for part in parts {
                // Keep the parent and key_frame live; fire a one-shot TimedOut
                // on the `inter_frame` child at poll 2 (inside root partition
                // search) to prove child-specific cancellation propagates and
                // latches without being masked by the live parent.
                let cancel_child = part.name == "inter_frame";
                children.push(how_far::Child::new(LiveParentChild {
                    state: Arc::clone(&self.state),
                    name: part.name.to_string(),
                    inner: LiveParentPulse {
                        state: Arc::clone(&self.state),
                        cancel_self: cancel_child,
                        one_shot_remaining: AtomicUsize::new(2),
                    },
                }));
            }
            Ok(children)
        }
    }

    struct LiveParentChild {
        state: Arc<LiveParentState>,
        name: String,
        inner: LiveParentPulse,
    }

    impl Stop for LiveParentChild {
        fn check(&self) -> Result<(), StopReason> {
            self.inner.check()
        }
    }

    impl how_far::Report for LiveParentChild {
        fn advance(&self, completed: u64) {
            self.inner.advance(completed);
        }
        fn may_report(&self) -> bool {
            self.inner.may_report()
        }
    }

    impl how_far::Pulse for LiveParentChild {
        fn split(
            &self,
            execution: how_far::Execution,
            parts: &[how_far::PhaseSpec<'_>],
        ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
            self.inner.split(execution, parts)
        }
    }

    impl how_far::ChildPulse for LiveParentChild {
        fn finish(self: Box<Self>, outcome: how_far::Outcome) -> Result<(), how_far::PlanError> {
            self.state
                .outcomes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(ChildMeta {
                    name: self.name,
                    outcome: Some(outcome),
                });
            Ok(())
        }
    }

    let config = GoodVideoConfig::new(128, 128, 8, 42);
    let mut lookahead = LookaheadGoodEncoder::new(config).expect("init lookahead encoder");
    lookahead.set_alt_ref_gop(4, 1).expect("enable alt-ref GOP");
    let (mut y, u, v) = planes(&KeyFrameConfig::allintra_speed0(
        128, 128, 8, false, 1, 1, 42,
    ));
    for value in 0..4 {
        y[0] = value;
        assert!(
            lookahead
                .encode(KeyFramePlanes::new(&y, &u, &v), &EncodeConfig::new())
                .expect("buffer frame")
                .is_none(),
            "initial ARF window should still be buffered"
        );
    }

    let state = Arc::new(LiveParentState {
        outcomes: Mutex::new(Vec::new()),
    });
    let parent_pulse = LiveParentPulse {
        state: Arc::clone(&state),
        cancel_self: false,
        one_shot_remaining: AtomicUsize::new(0),
    };
    y[0] = 4;
    let err = lookahead
        .encode(
            KeyFramePlanes::new(&y, &u, &v),
            &EncodeConfig::new().with_pulse(&parent_pulse),
        )
        .expect_err("child inter_frame timeout must not be masked by live parent");
    assert_eq!(
        *err.error(),
        KeyFrameError::Cancelled(StopReason::TimedOut),
        "child phase TimedOut must propagate as Cancelled(TimedOut)"
    );

    let outcomes = state
        .outcomes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(
        outcomes
            .iter()
            .any(|c| c.name == "inter_frame" && c.outcome == Some(how_far::Outcome::Cancelled)),
        "expected cancelled inter_frame child outcome, got {:?}",
        outcomes
            .iter()
            .map(|c| (&c.name, c.outcome))
            .collect::<Vec<_>>()
    );
}
