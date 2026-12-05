//! INTER-ENCODE chunk 2f/2g — THE END-TO-END SEARCH GATE for the §3
//! low-delay zero-MV P: the port's OWN partition search CHOOSES the inter
//! blocks (`PickFrameCfg::inter` → `rd_pick_inter_mode_sb` competing against
//! the intra winner at every leaf) and the packed frame-1 OBU payload must be
//! BYTE-IDENTICAL to `aomenc`'s.
//!
//! This is the rung the pack-only gate (`inter_pack_tile_diff.rs`) could not
//! claim: there the tile was hand-assembled from the measured block layout;
//! here `pack_tile` runs the real RD loop end-to-end and nothing block-level
//! is copied from the reference. The measured ground truth (instrumented
//! libaom decoder): the zero-MV P codes one `PARTITION_NONE` 64x64
//! `NEARESTMV (LAST)` skip block per superblock.
//!
//! ## Honest bootstrap (unchanged contract)
//!
//! Sequence template + the recon-dependent frame-1 header tail (LF, CDEF,
//! frame `interp_filter`) come from the reference stream, exactly as the
//! KEY-frame `port_encode` bootstraps its header; `base_qindex` is derived
//! and cross-checked. The TILE — the part this gate exists for — is derived
//! from nothing.
//!
//! ## Failure diagnostics
//!
//! On a byte mismatch the test rebuilds the port's full 2-frame stream
//! (frame payloads substituted into the reference framing) and runs the
//! decode-both localizer, printing the first divergent (frame, SB, sample)
//! before panicking.

use aom_bench::inter_localize::decode_both;
use aom_bench::{EncodeCell, FramePlanes, MultiFrameEncodeCell, parse_inter_2frame_reference};

fn base(label: &str, w: usize, h: usize, mono: bool, cq: i32) -> EncodeCell {
    let content = |r: usize, c: usize| -> u16 { (40 + ((r * 3 + c * 5) % 160)) as u16 };
    let mut y = vec![0u16; w * h];
    for r in 0..h {
        for c in 0..w {
            y[r * w + c] = content(r, c);
        }
    }
    let (cw, ch) = if mono {
        (0, 0)
    } else {
        ((w + 1) >> 1, (h + 1) >> 1)
    };
    let cont_uv = |r: usize, c: usize| -> u16 { (110 + ((r * 2 + c) % 40)) as u16 };
    let mut u = vec![0u16; cw * ch];
    let mut v = vec![0u16; cw * ch];
    if !mono {
        for r in 0..ch {
            for c in 0..cw {
                u[r * cw + c] = cont_uv(r, c);
                v[r * cw + c] = cont_uv(r, c) + 3;
            }
        }
    }
    EncodeCell {
        label: label.to_string(),
        w,
        h,
        mono,
        ss_x: 1,
        ss_y: 1,
        usage: 0,
        cq_level: cq,
        speed: 0,
        bd: 8,
        y,
        u,
        v,
    }
}

/// Rebuild a stream with each OBU_FRAME payload replaced (in order) by the
/// given payloads — the port's full 2-frame stream in the reference framing.
fn substitute_frame_payloads(stream: &[u8], payloads: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut fi = 0usize;
    while pos < stream.len() {
        let b0 = stream[pos];
        let obu_type = (b0 >> 3) & 0xF;
        let ext = (b0 >> 2) & 1;
        let hdr_len = 1 + usize::from(ext == 1);
        let mut p = pos + hdr_len;
        let mut size = 0u64;
        let mut shift = 0;
        loop {
            let b = stream[p];
            size |= u64::from(b & 0x7f) << shift;
            p += 1;
            shift += 7;
            if b & 0x80 == 0 {
                break;
            }
        }
        let end = p + size as usize;
        if obu_type == 6 {
            // OBU_FRAME: re-emit with the substituted payload + new leb size.
            let payload = payloads[fi];
            fi += 1;
            out.extend_from_slice(&stream[pos..pos + hdr_len]);
            let mut sz = payload.len() as u64;
            loop {
                let mut byte = (sz & 0x7f) as u8;
                sz >>= 7;
                if sz != 0 {
                    byte |= 0x80;
                }
                out.push(byte);
                if sz == 0 {
                    break;
                }
            }
            out.extend_from_slice(payload);
        } else {
            out.extend_from_slice(&stream[pos..end]);
        }
        pos = end;
    }
    assert_eq!(fi, payloads.len(), "substituted every frame payload");
    out
}

/// Run one cell through the FRAME-1 chain: real aomenc, then the port's P via
/// its OWN search — byte-compare the frame-1 payload and decode-both the
/// substituted stream (frame 0 kept from the reference, so the pixel check
/// isolates frame 1).
fn run_cell(label: &str, w: usize, h: usize, mono: bool, cq: i32) {
    let cell = MultiFrameEncodeCell::translational(&base(label, w, h, mono, cq), 0, 0);
    let stream = cell.c_encode_inter(false, false);
    let r = parse_inter_2frame_reference(&stream);

    // Frame 1: the port's OWN SEARCH chooses the inter blocks.
    let port_f1 = cell.port_encode_inter_p(&stream);

    if port_f1 != r.f1_payload {
        // Localize before failing: substitute the port frame-1 payload into
        // the reference framing and decode both streams with the port decoder.
        let port_stream = substitute_frame_payloads(&stream, &[&r.f0_payload, &port_f1]);
        match decode_both(&port_stream, &stream, 64) {
            Ok(None) => eprintln!(
                "{label}: bytes differ but decode to IDENTICAL pixels — a \
                 probability/CDF-row divergence (same symbols, different rows)"
            ),
            Ok(Some(d)) => eprintln!("{label}: first decoded divergence: {d:?}"),
            Err(e) => eprintln!("{label}: decode-both failed: {e}"),
        }
        let split = r.header_bits.div_ceil(8);
        panic!(
            "{label}: port frame-1 payload differs from aomenc\n  port:   {:02x?}\n  aomenc: {:02x?}\n  (header = first {split} bytes)",
            port_f1, r.f1_payload,
        );
    }

    // Byte-identical payload ⇒ decode-both == None follows; asserted as the
    // pixel-level cross-check of the substituted full stream.
    let port_stream = substitute_frame_payloads(&stream, &[&r.f0_payload, &port_f1]);
    assert_eq!(
        decode_both(&port_stream, &stream, 64).expect("both streams decode"),
        None,
        "{label}: decode-both pixel identity"
    );
}

/// THE RUNG-1 GATE: single-SB 64x64 zero-MV P, 4:2:0 cq60 — the port's own
/// search picks the inter-skip block and the frame payload byte-matches.
#[test]
fn zero_mv_p_own_search_64x64_cq60_420_byte_exact() {
    run_cell("interp_e2e_64_cq60_420", 64, 64, false, 60);
}

#[test]
fn lowdelay_video_sequence_header_matches_libaom() {
    use aom_encode::inter_frame::derive_lowdelay_video_sequence_header;
    use aom_encode::key_frame::{KeyFrameConfig, sequence_header_obu};

    for (width, height, mono, cdef, restoration) in [
        (64, 64, false, false, false),
        (64, 128, true, false, false),
        (64, 64, false, true, true),
    ] {
        let cell = MultiFrameEncodeCell::translational(
            &base("lowdelay_sequence", width, height, mono, 60),
            0,
            0,
        );
        let stream = cell.c_encode_inter(cdef, restoration);
        let mut cfg = KeyFrameConfig::allintra_speed0(width, height, 8, mono, 1, 1, 60);
        cfg.sb_size_128 = true;
        cfg.enable_cdef = cdef;
        cfg.enable_restoration = restoration;
        let authored = sequence_header_obu(&derive_lowdelay_video_sequence_header(&cfg, 30.0));
        assert_eq!(&stream[..2], &[0x12, 0x00], "temporal delimiter");
        assert_eq!(
            &stream[2..2 + authored.len()],
            authored,
            "{width}x{height}, mono={mono}, cdef={cdef}, restoration={restoration}"
        );
    }
}

#[test]
fn good_usage_key_frame_header_round_trips() {
    use aom_dsp::entropy::header::read_uncompressed_header;
    use aom_dsp::entropy::rb::ReadBitBuffer;
    use aom_encode::obu_assemble::assemble_frame_obu_payload_single_tile;

    let cell =
        MultiFrameEncodeCell::translational(&base("good_key_header", 64, 64, false, 60), 0, 0);
    let stream = cell.c_encode_inter(false, false);
    let reference = parse_inter_2frame_reference(&stream);
    let mut reader = ReadBitBuffer::new(&reference.f0_payload);
    let header = read_uncompressed_header(&mut reader, &reference.seq_cfg);
    assert!(!header.frame_size.frame_size_override);
    let tile = &reference.f0_payload[reader.bytes_read()..];

    assert_eq!(
        assemble_frame_obu_payload_single_tile(&header, 0, tile),
        reference.f0_payload
    );
}

#[test]
fn native_good_key_temporal_unit_matches_libaom() {
    use aom_encode::key_frame::{
        EncodeConfig, KeyFrameConfig, KeyFramePlanes, encode_lowdelay_good_key_frame,
    };

    for (w, h, mono, cq, cdef, restoration, speed) in [
        (64, 64, false, 60, false, false, 0),
        (64, 64, false, 60, true, true, 0),
        (64, 64, false, 20, false, false, 0),
        (64, 64, true, 40, false, false, 0),
        (64, 128, false, 63, false, false, 0),
        (64, 64, false, 60, false, false, 1),
        (64, 64, false, 60, false, false, 2),
        (64, 64, false, 60, false, false, 3),
        (64, 64, false, 60, true, true, 1),
        (64, 64, false, 60, true, true, 2),
        (64, 64, false, 60, true, true, 3),
        (608, 720, false, 42, true, true, 1),
        (608, 720, false, 42, true, true, 2),
        (720, 720, false, 42, true, true, 3),
    ] {
        let mut frame = base("native_good_key", w, h, mono, cq);
        frame.speed = speed;
        let clip = MultiFrameEncodeCell::translational(&frame, 0, 0);
        let stream = clip.c_encode_inter(cdef, restoration);
        let reference = parse_inter_2frame_reference(&stream);
        let mut cfg = KeyFrameConfig::allintra_speed0(w, h, 8, mono, 1, 1, cq);
        cfg.usage = 0;
        cfg.cpu_used = speed;
        // av1_select_sb_size selects SB64 at speed 1+ up to 480p.
        cfg.sb_size_128 = speed == 0 || w.min(h) > 480;
        cfg.enable_cdef = cdef;
        cfg.enable_restoration = restoration;
        let authored = encode_lowdelay_good_key_frame(
            KeyFramePlanes::new(&frame.y, &frame.u, &frame.v),
            &cfg,
            &EncodeConfig::new(),
            30.0,
            false,
        )
        .expect("encode the GOOD key frame");

        let payload = EncodeCell::frame_obu_payload(&authored);
        assert_eq!(
            payload.len(),
            reference.f0_payload.len(),
            "payload length at {w}x{h}, mono={mono}, cq={cq}, cdef={cdef}, restoration={restoration}, speed={speed}"
        );
        let first_difference = authored
            .iter()
            .zip(&stream[..authored.len()])
            .position(|(a, b)| a != b);
        assert_eq!(
            first_difference, None,
            "first differing byte at {w}x{h}, mono={mono}, cq={cq}, cdef={cdef}, restoration={restoration}, speed={speed}"
        );
    }
}

#[test]
fn good_fast_decode_native_reconstruction_matches_libaom() {
    use aom_encode::inter_frame::{
        LowDelayPHeaderParams, RefFrame, TWO_FRAME_P_REF_MAP_IDX, TWO_FRAME_P_REFRESH_FLAGS,
        derive_lowdelay_p_frame_header, encode_lowdelay_key_with_reference, pack_lowdelay_p,
    };
    use aom_encode::key_frame::{EncodeConfig, KeyFrameConfig, KeyFramePlanes};
    use aom_encode::low_complexity_decode::LowComplexityDecode;
    use aom_encode::rd::{EncMode, FrameUpdateType};
    use aom_encode::ref_gop::FrameType;

    for (w, h, speed, bd, postfilters) in [(608, 720, 1, 8, true), (720, 720, 3, 10, false)] {
        let (clip, checked_key, oracle) =
            fast_decode_hd_translated_clip(w, h, speed, bd, postfilters, (8, 0), |_| {});
        let mut cfg = KeyFrameConfig::allintra_speed0(w, h, bd, false, 1, 1, clip.cq_level);
        cfg.usage = 0;
        cfg.cpu_used = speed;
        cfg.sb_size_128 = true;
        cfg.enable_cdef = postfilters;
        cfg.enable_restoration = postfilters;
        let f0 = &clip.frames[0];
        let (mut stream, key, key_ref) = encode_lowdelay_key_with_reference(
            KeyFramePlanes::new(&f0.y, &f0.u, &f0.v),
            &cfg,
            &EncodeConfig::new(),
            30.0,
            true,
        )
        .expect("encode key and reconstruct reference");
        assert_eq!(stream, checked_key);
        let check_recon = |index, recon: RefFrame, stream: &[u8]| {
            let decoded = aom_sys_ref::ref_decode_av1_stream_frame(stream, index, w, h);
            for (plane, (actual, expected)) in [
                (recon.y, decoded.y),
                (recon.u, decoded.u),
                (recon.v, decoded.v),
            ]
            .into_iter()
            .enumerate()
            {
                assert_eq!(actual.len(), expected.len(), "frame {index}, plane {plane}");
                assert_eq!(
                    actual.iter().zip(&expected).position(|(a, b)| a != b),
                    None,
                    "first pixel mismatch at frame {index}, plane {plane}, speed {speed}"
                );
            }
        };
        let mut p = derive_lowdelay_p_frame_header(
            &key,
            &LowDelayPHeaderParams {
                base_qindex: aom_encode::rc::base_qindex_lowdelay_p_from_cq(clip.cq_level),
                order_hint: 1,
                refresh_frame_flags: TWO_FRAME_P_REFRESH_FLAGS,
                ref_map_idx: TWO_FRAME_P_REF_MAP_IDX,
                disable_cdf_update: false,
                reduced_tx_set_used: false,
                interp_filter: 0,
                loopfilter: key.loopfilter,
                cdef: key.cdef,
            },
        );
        let f1 = &clip.frames[1];
        let mode = LowComplexityDecode::for_encoder(true, EncMode::Good, speed, w, h, 0)
            .unwrap()
            .for_frame(w, h, FrameType::Inter, FrameUpdateType::Lf, 1);
        let (tile, p_ref) = pack_lowdelay_p(
            KeyFramePlanes::new(&f1.y, &f1.u, &f1.v),
            (w, h),
            (1, 1),
            bd,
            &key_ref,
            &mut p,
            true,
            true,
            &key.loopfilter,
            speed,
            false,
            true,
            Some(&mode),
            true,
            None,
        )
        .expect("encode P and reconstruct reference");
        stream.extend(aom_encode::key_frame::temporal_delimiter_obu());
        stream.extend(aom_encode::obu_assemble::assemble_obu_frame_single_tile(
            &p, 0, &tile, false, 0,
        ));
        assert_eq!(stream, oracle);
        check_recon(0, key_ref, &stream);
        check_recon(1, p_ref.unwrap(), &stream);
    }
}

#[test]
fn native_good_fast_decode_lowdelay_reference_slots_match_libaom() {
    let mut frame = base("lowdelay-reference-slots", 608, 720, false, 42);
    frame.y.fill(66);
    frame.u.fill(154);
    frame.v.fill(105);
    frame.speed = 3;
    for (frames, postfilters) in [(9, false), (9, true), (42, false)] {
        let mut clip = MultiFrameEncodeCell::translational(&frame, 0, 0);
        clip.frames.resize(frames, clip.frames[0].clone());
        assert_lowdelay_video_matches_libaom(&clip, postfilters, frames as u32, Default::default());
    }
}

#[test]
fn native_good_fast_decode_sharpness_three_is_disabled() {
    let mut frame = base("lowdelay-sharpness", 608, 720, false, 42);
    frame.speed = 3;
    frame.y.fill(66);
    frame.u.fill(154);
    frame.v.fill(105);
    let clip = MultiFrameEncodeCell::translational(&frame, 0, 0);
    let normal = assert_lowdelay_video_matches_libaom(
        &clip,
        true,
        4,
        LowDelayTestTools {
            sharpness: 3,
            temporal_mvs: true,
            fast_decode: false,
            ..Default::default()
        },
    );
    let requested = assert_lowdelay_video_matches_libaom(
        &clip,
        true,
        4,
        LowDelayTestTools {
            sharpness: 3,
            temporal_mvs: true,
            ..Default::default()
        },
    );
    assert_eq!(requested, normal);
    assert!(
        parse_inter_2frame_reference(&requested.concat())
            .real_f1
            .allow_ref_frame_mvs
    );
}

#[test]
fn native_good_fast_decode_lookahead_prunes_temporal_mvs() {
    let mut frame = base("lookahead-temporal-mvs", 720, 720, false, 42);
    frame.bd = 10;
    frame.y.fill(66 << 2);
    frame.u.fill(154 << 2);
    frame.v.fill(105 << 2);
    for speed in 1..=3 {
        frame.speed = speed;
        let mut clip = MultiFrameEncodeCell::translational(&frame, 0, 0);
        clip.frames.resize(9, clip.frames[0].clone());
        for fast_decode in [false, true] {
            let units = assert_lowdelay_video_matches_libaom(
                &clip,
                false,
                9,
                LowDelayTestTools {
                    temporal_mvs: true,
                    lookahead: true,
                    fast_decode,
                    ..Default::default()
                },
            );
            let parsed = parse_inter_2frame_reference(&units[..2].concat());
            assert!(parsed.real_f1.might_allow_ref_frame_mvs);
            assert_eq!(parsed.real_f1.allow_ref_frame_mvs, !fast_decode);
        }
    }
}

#[test]
fn native_good_fast_decode_speed1_lookahead_tracks_translation() {
    let mut frame = base("lookahead-speed1-translation", 720, 720, false, 42);
    frame.bd = 10;
    frame.speed = 1;
    for plane in [&mut frame.y, &mut frame.u, &mut frame.v] {
        for pixel in plane {
            *pixel <<= 2;
        }
    }
    let clip = MultiFrameEncodeCell::translational(&frame, 8, 0);
    for keyframe_filter in [false, true] {
        assert_lowdelay_video_matches_libaom(
            &clip,
            false,
            2,
            LowDelayTestTools {
                temporal_mvs: true,
                lookahead: true,
                keyframe_filter,
                ..Default::default()
            },
        );
    }
}

#[test]
fn native_good_fast_decode_carries_screen_tools_to_inter_frames() {
    let mut frame = base("good-screen-tools", 128, 128, false, 42);
    frame.bd = 10;
    frame.speed = 2;
    for (row, pixels) in frame.y.chunks_exact_mut(frame.w).enumerate() {
        for (col, pixel) in pixels.iter_mut().enumerate() {
            *pixel = if (row / 8 + col / 8) % 2 == 0 {
                256
            } else {
                768
            };
        }
    }
    frame.u.fill(512);
    frame.v.fill(512);
    let clip = MultiFrameEncodeCell::translational(&frame, 0, 0);
    let tools = LowDelayTestTools::default();
    let oracle = libaom_lowdelay_fast_decode(&clip, false, 2, tools).concat();
    let native = native_lowdelay_video(&clip, false, 2, tools).concat();
    for stream in [&oracle, &native] {
        let inter = parse_inter_2frame_reference(stream).real_f1;
        assert!(inter.allow_screen_content_tools);
        assert!(inter.cur_frame_force_integer_mv);
        assert!(!inter.allow_high_precision_mv);
    }
    let decoded = aom_sys_ref::ref_decode_av1_stream_frame(&native, 1, frame.w, frame.h);
    assert_eq!(decoded.y.len(), frame.y.len());
}

#[test]
fn native_good_fast_decode_lookahead_key_deltaq_matches_libaom() {
    use aom_dsp::entropy::header::read_uncompressed_header;
    use aom_dsp::entropy::rb::ReadBitBuffer;

    let mut config = base("lookahead-objective-deltaq", 720, 720, false, 42);
    config.bd = 10;
    config.speed = 3;
    let mut clip = MultiFrameEncodeCell::translational(&config, 0, 0);
    clip.frames.resize(5, clip.frames[0].clone());
    for (order, frame) in clip.frames.iter_mut().enumerate() {
        frame.u.fill(128 << 2);
        frame.v.fill(128 << 2);
        for (y, row) in frame.y.chunks_exact_mut(720).enumerate() {
            for (x, pixel) in row.iter_mut().enumerate() {
                let level = if y < 360 {
                    128 + (y / 4 * 23 + (x.max(8 * order)) / 4 * 19) % 65
                } else {
                    128 + (y / 4 * 37 + x.saturating_sub(8 * order) / 4 * 13 + order * 53) % 96
                };
                *pixel = (level << 2) as u16;
            }
        }
    }
    let tools = LowDelayTestTools {
        temporal_mvs: true,
        lookahead: true,
        ..Default::default()
    };
    let oracle = libaom_lowdelay_fast_decode(&clip, false, 5, tools);
    let native = native_lowdelay_video(&clip, false, 5, tools);
    assert!(
        native[0] == oracle[0],
        "objective delta-q key frame differs"
    );
    let stream = [native[0].as_slice(), native[2].as_slice()].concat();
    let parsed = parse_inter_2frame_reference(&stream);
    let key =
        read_uncompressed_header(&mut ReadBitBuffer::new(&parsed.f0_payload), &parsed.seq_cfg);
    for header in [key, parsed.real_f1] {
        assert!(header.delta_q.delta_q_present);
        assert_eq!(header.delta_q.delta_q_res, 4);
    }
    let golden = aom_sys_ref::ref_decode_av1_stream_frame(&native.concat(), 2, 720, 720);
    assert_eq!(golden.y.len(), 720 * 720);
}

#[test]
fn native_good_fast_decode_adaptive_luma_deblock_matches_libaom() {
    let mut frame = base("lowdelay-adaptive-luma-deblock", 608, 720, false, 24);
    frame.y.fill(128);
    frame.u.fill(128);
    frame.v.fill(128);
    frame.speed = 3;
    let mut clip = MultiFrameEncodeCell::translational(&frame, 0, 0);
    let second = &mut clip.frames[1];
    for (samples, width, height) in [
        (&mut second.y, frame.w, frame.h),
        (&mut second.u, frame.w / 2, frame.h / 2),
        (&mut second.v, frame.w / 2, frame.h / 2),
    ] {
        for row in 0..height / 2 {
            for col in 0..width / 2 {
                samples[row * width + col] = if (row / 8 + col / 8) % 2 == 0 {
                    96
                } else {
                    160
                };
            }
        }
    }
    clip.frames.push(clip.frames[1].clone());
    // With a nine-frame limit, frame 2 has pyramid level 3. Libaom picks
    // [4, 4, 4, 4] in the LPF search and its adaptive rule clears both Y levels.
    assert_lowdelay_video_matches_libaom(&clip, false, 9, Default::default());
}

#[test]
fn native_good_fast_decode_reference_and_motion_tools_match_libaom() {
    for (width, temporal_mvs, warped_motion, global_motion) in [
        (608, true, false, false),
        (720, false, false, false),
        (720, true, false, false),
        (720, true, true, false),
        (720, true, false, true),
    ] {
        let mut frame = base("lowdelay-reference-mvs", width, 720, false, 42);
        frame.speed = 3;
        let clip = if width == 720 {
            // Accumulate eight luma pixels of motion per frame so subsequent
            // blocks can use the projected nonzero reference vectors.
            frame.bd = 10;
            for sample in frame.y.iter_mut().chain(&mut frame.u).chain(&mut frame.v) {
                *sample <<= 2;
            }
            let mut clip = MultiFrameEncodeCell::translational(&frame, 8, 0);
            for dx in [16, 24] {
                let shifted = MultiFrameEncodeCell::translational(&frame, dx, 0);
                clip.frames.push(shifted.frames.into_iter().nth(1).unwrap());
            }
            clip
        } else {
            frame.y.fill(66);
            frame.u.fill(154);
            frame.v.fill(105);
            let mut clip = MultiFrameEncodeCell::translational(&frame, 0, 0);
            clip.frames.resize(4, clip.frames[0].clone());
            clip
        };
        let stream = assert_lowdelay_video_matches_libaom(
            &clip,
            false,
            4,
            LowDelayTestTools {
                temporal_mvs,
                warped_motion,
                global_motion,
                ..Default::default()
            },
        );
        let oracle =
            parse_inter_2frame_reference(&[stream[0].as_slice(), stream[1].as_slice()].concat());
        assert_eq!(oracle.real_f1.might_allow_ref_frame_mvs, temporal_mvs);
        assert_eq!(
            oracle.real_f1.allow_ref_frame_mvs,
            temporal_mvs && width == 720
        );
        assert_eq!(oracle.real_f1.might_allow_warped_motion, warped_motion);
        assert_eq!(oracle.real_f1.allow_warped_motion, warped_motion);
        assert_eq!(oracle.real_f1.switchable_motion_mode, warped_motion);
    }
}

#[test]
fn native_good_fast_decode_warp_and_obmc_blocks_match_libaom() {
    let mut source = base("lowdelay-warped-motion", 720, 720, false, 42);
    source.speed = 3;
    source.bd = 10;
    for sample in source
        .y
        .iter_mut()
        .chain(&mut source.u)
        .chain(&mut source.v)
    {
        *sample <<= 2;
    }
    let mut clip = MultiFrameEncodeCell::translational(&source, 8, 0);
    let second = &mut clip.frames[1];
    // An eight-pixel translation with a small horizontal shear. At speed 3,
    // libaom reports eight warped blocks with only warp enabled and 19 OBMC
    // blocks with only OBMC enabled.
    for (reference, target, width, shift) in [
        (&source.y, &mut second.y, 720, 8),
        (&source.u, &mut second.u, 360, 4),
        (&source.v, &mut second.v, 360, 4),
    ] {
        for (row, (source_row, target_row)) in reference
            .chunks_exact(width)
            .zip(target.chunks_exact_mut(width))
            .enumerate()
        {
            let shear = (row as i32 - width as i32 / 2) / 16;
            for (col, sample) in target_row.iter_mut().enumerate() {
                let x = (col as i32 - shift) * 64 + shear;
                let integer = x.div_euclid(64);
                let frac = x.rem_euclid(64);
                let get = |p: i32| i32::from(source_row[p.clamp(0, width as i32 - 1) as usize]);
                *sample = (((64 - frac) * get(integer) + frac * get(integer + 1) + 32) >> 6) as u16;
            }
        }
    }
    for (speed, warped_motion, obmc, expected_bytes) in [
        (1, false, true, 53),
        (1, true, true, 58),
        (2, false, true, 50),
        (2, true, true, 54),
        (3, true, false, 46),
        (3, false, true, 50),
        (3, true, true, 54),
    ] {
        clip.speed = speed;
        let units = assert_lowdelay_video_matches_libaom(
            &clip,
            false,
            4,
            LowDelayTestTools {
                temporal_mvs: false,
                warped_motion,
                obmc,
                ..Default::default()
            },
        );
        assert_eq!(units[1].len(), expected_bytes);
    }
}

#[test]
fn native_good_fast_decode_global_motion_models_match_libaom() {
    for (width, fast_decode, luma_drift, expect_model) in [
        (720, true, 0, true),
        (720, true, 4, false),
        (720, false, 4, true),
        (608, true, 0, false),
        (608, false, 0, true),
    ] {
        let mut source = base("lowdelay-global-motion", width, 720, false, 42);
        source.speed = 3;
        source.bd = 10;
        source.u.fill(512);
        source.v.fill(512);
        let sample = |x: i32, y: i32| {
            let x = x.clamp(0, width as i32 - 1);
            let y = y.clamp(0, 719);
            let luma = if (5..24).contains(&(x % 48)) && (5..26).contains(&(y % 48)) {
                164 + (x / 48 * 11 + y / 48 * 7) % 64
            } else {
                42 + (x / 48 * 3 + y / 48 * 5) % 22
            };
            luma << 2
        };
        source.y = (0..720)
            .flat_map(|y| (0..width as i32).map(move |x| sample(x, y) as u16))
            .collect();
        let mut clip = MultiFrameEncodeCell::translational(&source, 0, 0);
        if width == 720 && fast_decode && luma_drift == 0 {
            // Exercise coded global prediction with models inherited from prior frames.
            clip.frames.resize(4, clip.frames[0].clone());
        }
        // Rotate around the image center and add a one-pixel translation.
        for (index, frame) in clip.frames.iter_mut().enumerate().skip(1) {
            let step = index as i32;
            for (y, row) in frame.y.chunks_exact_mut(width).enumerate() {
                for (x, value) in row.iter_mut().enumerate() {
                    let x0 = x as i32 * 256 + step * ((y as i32 - 360) * 2 - 256);
                    let y0 = y as i32 * 256 - step * ((x as i32 - width as i32 / 2) * 2 + 256);
                    let (x, y) = (x0.div_euclid(256), y0.div_euclid(256));
                    let (fx, fy) = (x0.rem_euclid(256), y0.rem_euclid(256));
                    let top = (256 - fx) * sample(x, y) + fx * sample(x + 1, y);
                    let bottom = (256 - fx) * sample(x, y + 1) + fx * sample(x + 1, y + 1);
                    *value = ((((256 - fy) * top + fy * bottom + 32768) >> 16) as u16) + luma_drift;
                }
            }
        }
        let tools = LowDelayTestTools {
            global_motion: true,
            fast_decode,
            ..Default::default()
        };
        let oracle = libaom_lowdelay_fast_decode(&clip, false, 4, tools);
        let native = native_lowdelay_video(&clip, false, 4, tools);
        let c = parse_inter_2frame_reference(&oracle[..2].concat())
            .real_f1
            .global_motion;
        let rust = parse_inter_2frame_reference(&native[..2].concat())
            .real_f1
            .global_motion;
        assert_eq!(c.iter().any(|model| model.wmtype == 2), expect_model);
        assert_eq!(
            rust.map(|model| (model.wmtype, model.wmmat)),
            c.map(|model| (model.wmtype, model.wmmat)),
            "{width}x720, fast_decode={fast_decode}, luma_drift={luma_drift}"
        );
        let last = aom_sys_ref::ref_decode_av1_stream_frame(
            &native.concat(),
            clip.frames.len() - 1,
            width,
            720,
        );
        assert_eq!(last.info[0], 10);
    }
}

#[derive(Clone, Copy, Debug)]
struct LowDelayTestTools {
    temporal_mvs: bool,
    warped_motion: bool,
    obmc: bool,
    global_motion: bool,
    fast_decode: bool,
    sharpness: i32,
    lookahead: bool,
    keyframe_filter: bool,
}

impl Default for LowDelayTestTools {
    fn default() -> Self {
        Self {
            temporal_mvs: false,
            warped_motion: false,
            obmc: false,
            global_motion: false,
            fast_decode: true,
            sharpness: 0,
            lookahead: false,
            keyframe_filter: false,
        }
    }
}

fn assert_lowdelay_video_matches_libaom(
    clip: &MultiFrameEncodeCell,
    postfilters: bool,
    frame_limit: u32,
    tools: LowDelayTestTools,
) -> Vec<Vec<u8>> {
    let oracle = libaom_lowdelay_fast_decode(clip, postfilters, frame_limit as usize, tools);
    let stream = native_lowdelay_video(clip, postfilters, frame_limit, tools);
    for (index, (unit, expected)) in stream.iter().zip(&oracle).enumerate() {
        assert_eq!(
            unit, expected,
            "speed {}, frame {index}/{frame_limit}, postfilters={postfilters}, tools={tools:?}",
            clip.speed,
        );
    }
    let last = aom_sys_ref::ref_decode_av1_stream_frame(
        &stream.concat(),
        clip.frames.len() - 1,
        clip.w,
        clip.h,
    );
    let source = clip.frames.last().unwrap();
    assert_eq!(
        (last.y.len(), last.u.len(), last.v.len()),
        (source.y.len(), source.u.len(), source.v.len())
    );
    oracle
}

fn native_lowdelay_video(
    clip: &MultiFrameEncodeCell,
    postfilters: bool,
    frame_limit: u32,
    tools: LowDelayTestTools,
) -> Vec<Vec<u8>> {
    use aom_encode::key_frame::{EncodeConfig, KeyFrameConfig, KeyFramePlanes};
    use aom_encode::video::{LookaheadGoodEncoder, LowDelayGoodEncoder};

    let mut cfg = KeyFrameConfig::allintra_speed0(
        clip.w,
        clip.h,
        clip.bd,
        clip.mono,
        clip.ss_x,
        clip.ss_y,
        clip.cq_level,
    );
    cfg.cpu_used = clip.speed;
    cfg.sb_size_128 = true;
    cfg.enable_cdef = postfilters;
    cfg.enable_restoration = postfilters;
    cfg.quality.sharpness = tools.sharpness;
    let limit = std::num::NonZeroU32::new(frame_limit);
    let opts = EncodeConfig::new();
    if tools.lookahead {
        let mut encoder = LookaheadGoodEncoder::new(cfg, 30.0, tools.fast_decode, limit).unwrap();
        encoder
            .set_keyframe_temporal_filter(tools.keyframe_filter)
            .unwrap();
        encoder.set_reference_frame_mvs(tools.temporal_mvs).unwrap();
        encoder.set_warped_motion(tools.warped_motion).unwrap();
        encoder.set_obmc(tools.obmc).unwrap();
        encoder.set_global_motion(tools.global_motion).unwrap();
        let mut units = Vec::new();
        for source in &clip.frames {
            units.extend(
                encoder
                    .encode(KeyFramePlanes::new(&source.y, &source.u, &source.v), &opts)
                    .expect("queue the next lookahead picture"),
            );
        }
        units.extend(encoder.finish(&opts).expect("flush lookahead"));
        return units;
    }
    let mut encoder = LowDelayGoodEncoder::new(cfg, 30.0, tools.fast_decode, limit).unwrap();
    encoder.set_reference_frame_mvs(tools.temporal_mvs).unwrap();
    encoder.set_warped_motion(tools.warped_motion).unwrap();
    encoder.set_obmc(tools.obmc).unwrap();
    encoder.set_global_motion(tools.global_motion).unwrap();
    clip.frames
        .iter()
        .map(|source| {
            encoder
                .encode(KeyFramePlanes::new(&source.y, &source.u, &source.v), &opts)
                .expect("encode the next temporal unit")
        })
        .collect()
}

#[test]
fn native_good_fast_decode_hd_key_matches_libaom() {
    for (width, height, speed) in [(608, 720, 1), (608, 720, 2), (720, 720, 3)] {
        fast_decode_hd_key_case(width, height, speed, 8, true);
    }
}

#[test]
fn good_fast_decode_hd_p_matches_with_native_reference() {
    for (width, height, speed) in [(608, 720, 1), (608, 720, 2), (720, 720, 3)] {
        for postfilters in [false, true] {
            assert_fast_decode_hd_clip(width, height, speed, 8, postfilters);
        }
    }
}

#[test]
fn good_fast_decode_hd_highbd_matches_with_native_reference() {
    for bit_depth in [10, 12] {
        for speed in [1, 2] {
            assert_fast_decode_hd_clip(608, 720, speed, bit_depth, true);
        }
        assert_fast_decode_hd_clip(720, 720, 3, bit_depth, true);
    }
}

#[test]
fn good_fast_decode_hd_inter_coefficients_match_libaom() {
    for (postfilters, payload_len) in [(false, 30), (true, 33)] {
        let (clip, authored, reference) =
            fast_decode_hd_translated_clip(720, 720, 3, 10, postfilters, (0, 0), |p| {
                for row in 256..384 {
                    for sample in &mut p.y[row * 720..row * 720 + 128] {
                        *sample += 52;
                    }
                }
            });
        let oracle = parse_inter_2frame_reference(&reference);
        assert!(!oracle.real_f1.tx_mode_select);
        assert_eq!(oracle.f1_payload.len(), payload_len);

        let port_p = clip.port_encode_inter_p_from_reference(&authored, true);
        assert_eq!(
            port_p,
            &reference[authored.len()..],
            "postfilters={postfilters}"
        );
    }
}

#[test]
fn good_fast_decode_hd_moving_inter_matches_libaom() {
    for (width, speed, payload_len) in [(608, 1, 21), (608, 2, 21), (720, 3, 22)] {
        for postfilters in [false, true] {
            let (clip, authored, reference) =
                fast_decode_hd_translated_clip(width, 720, speed, 10, postfilters, (8, 0), |_| {});
            let oracle = parse_inter_2frame_reference(&reference);
            assert!(!oracle.real_f1.tx_mode_select);
            if !postfilters {
                assert_eq!(oracle.f1_payload.len(), payload_len);
            }
            let port_p = clip.port_encode_inter_p_from_reference(&authored, true);
            assert_eq!(
                port_p,
                &reference[authored.len()..],
                "speed={speed}, postfilters={postfilters}"
            );
        }
    }
}

#[test]
fn good_fast_decode_hd_fractional_motion_matches_libaom() {
    use aom_dsp::inter::{build_inter_predictor, scale::ScaleFactors};

    const SIZE: usize = 720;
    const SHIFT_EIGHTH_PEL: i32 = -68;
    let shift = |source: &[u16], subsampling| {
        let size = SIZE >> subsampling;
        let samples = size as i32;
        let scale = ScaleFactors::for_frame(samples, samples, samples, samples);
        let mut shifted = vec![0; source.len()];
        build_inter_predictor(
            source,
            size,
            size,
            size,
            &mut shifted,
            0,
            size,
            0,
            0,
            size,
            size,
            0,
            SHIFT_EIGHTH_PEL,
            0,
            SHIFT_EIGHTH_PEL,
            subsampling,
            subsampling,
            0,
            0,
            10,
            &scale,
        );
        shifted
    };
    for postfilters in [false, true] {
        let (clip, authored, reference) =
            fast_decode_hd_translated_clip(SIZE, SIZE, 3, 10, postfilters, (0, 0), |p| {
                p.y = shift(&p.y, 0);
                p.u = shift(&p.u, 1);
                p.v = shift(&p.v, 1);
            });
        let oracle = parse_inter_2frame_reference(&reference);
        assert!(!oracle.real_f1.tx_mode_select);
        if !postfilters {
            assert_eq!(oracle.f1_payload.len(), 36);
        }
        let port_p = clip.port_encode_inter_p_from_reference(&authored, true);
        assert_eq!(
            port_p,
            &reference[authored.len()..],
            "postfilters={postfilters}"
        );
    }
}

#[test]
fn good_fast_decode_hd_luma_motion_with_chroma_residual_matches_libaom() {
    const SHIFT: usize = 8;
    // Exercise aligned superblocks and cropped blocks at the right and bottom.
    for (width, height, speed, payload_lengths) in [
        (768, 768, 3, [Some(6095), None]),
        (720, 720, 3, [Some(5414), None]),
        (608, 720, 1, [Some(4642), Some(4629)]),
        (608, 720, 2, [Some(4583), Some(4569)]),
    ] {
        for (postfilters, payload_len) in [false, true].into_iter().zip(payload_lengths) {
            let (clip, authored, reference) = fast_decode_hd_translated_clip(
                width,
                height,
                speed,
                10,
                postfilters,
                (0, 0),
                |p| {
                    for row in p.y.chunks_exact_mut(width) {
                        let edge = row[0];
                        row.copy_within(..width - SHIFT, SHIFT);
                        row[..SHIFT].fill(edge);
                    }
                },
            );
            let oracle = parse_inter_2frame_reference(&reference);
            assert_eq!(oracle.real_f1.tx_mode_select, speed == 1 && postfilters);
            if let Some(payload_len) = payload_len {
                assert_eq!(oracle.f1_payload.len(), payload_len);
            }
            let port_p = clip.port_encode_inter_p_from_reference(&authored, true);
            let reference_p = &reference[authored.len()..];
            assert_eq!(
                port_p.len(),
                reference_p.len(),
                "{width}x{height}, speed={speed}, postfilters={postfilters}"
            );
            assert_eq!(
                port_p.iter().zip(reference_p).position(|(a, b)| a != b),
                None,
                "{width}x{height}, speed={speed}, postfilters={postfilters}"
            );
        }
    }
}

#[test]
fn good_fast_decode_hd_inter_transform_splits_match_libaom() {
    // Vary the residual in 4x4 patches so that both split and unsplit luma
    // transforms win inside inter blocks.
    for (width, speed, payload_lengths) in [
        (608, 1, [464, 458]),
        (608, 2, [451, 458]),
        (720, 3, [428, 410]),
    ] {
        for (postfilters, payload_len) in [false, true].into_iter().zip(payload_lengths) {
            let (clip, authored, reference) =
                fast_decode_hd_translated_clip(width, 720, speed, 10, postfilters, (0, 0), |p| {
                    for row in 256..352 {
                        for col in 256..352 {
                            let offset = row * width + col;
                            let wave = ((row / 4 * 11 + col / 4 * 13) % 9) as i32 - 4;
                            p.y[offset] =
                                (i32::from(p.y[offset]) + 32 * wave).clamp(0, 1023) as u16;
                        }
                    }
                });
            let oracle = parse_inter_2frame_reference(&reference);
            assert!(oracle.real_f1.tx_mode_select);
            assert_eq!(oracle.f1_payload.len(), payload_len);
            let port_p = clip.port_encode_inter_p_from_reference(&authored, true);
            assert_eq!(
                port_p,
                &reference[authored.len()..],
                "speed={speed}, postfilters={postfilters}"
            );
        }
    }
}

fn assert_fast_decode_hd_clip(
    width: usize,
    height: usize,
    speed: i32,
    bit_depth: u8,
    postfilters: bool,
) {
    let (clip, authored, reference) =
        fast_decode_hd_key_case(width, height, speed, bit_depth, postfilters);
    if postfilters && speed == 1 && bit_depth == 8 {
        use aom_dsp::entropy::lr::{RESTORE_NONE, RESTORE_SWITCHABLE};
        let expected = parse_inter_2frame_reference(&reference);
        assert_eq!(
            expected.real_f1.restoration.frame_restoration_type,
            [RESTORE_NONE, RESTORE_NONE, RESTORE_SWITCHABLE]
        );
        assert_eq!(expected.real_f1.restoration.restoration_unit_size[0], 128);
    }
    let port_p = clip.port_encode_inter_p_from_reference(&authored, true);
    let reference_p = &reference[authored.len()..];
    let first_difference = port_p
        .iter()
        .zip(reference_p)
        .position(|(port, c)| port != c);
    assert_eq!(
        (first_difference, port_p.len()),
        (None, reference_p.len()),
        "{width}x{height} {bit_depth}-bit speed {speed} fast-decode P-frame temporal unit, postfilters={postfilters}"
    );
}

fn fast_decode_hd_key_case(
    width: usize,
    height: usize,
    speed: i32,
    bit_depth: u8,
    postfilters: bool,
) -> (MultiFrameEncodeCell, Vec<u8>, Vec<u8>) {
    fast_decode_hd_translated_clip(width, height, speed, bit_depth, postfilters, (0, 0), |_| {})
}

fn fast_decode_hd_translated_clip(
    width: usize,
    height: usize,
    speed: i32,
    bit_depth: u8,
    postfilters: bool,
    (dx, dy): (i32, i32),
    modify_p: impl FnOnce(&mut FramePlanes),
) -> (MultiFrameEncodeCell, Vec<u8>, Vec<u8>) {
    use aom_encode::key_frame::{
        EncodeConfig, KeyFrameConfig, KeyFramePlanes, encode_lowdelay_good_key_frame,
    };

    let mut frame = base("native_good_fast_decode_hd", width, height, false, 42);
    frame.speed = speed;
    frame.bd = bit_depth;
    for sample in frame.y.iter_mut().chain(&mut frame.u).chain(&mut frame.v) {
        *sample <<= bit_depth - 8;
    }
    let mut clip = MultiFrameEncodeCell::translational(&frame, dx, dy);
    modify_p(&mut clip.frames[1]);
    let reference =
        libaom_lowdelay_fast_decode(&clip, postfilters, clip.frames.len(), Default::default());

    let mut cfg = KeyFrameConfig::allintra_speed0(frame.w, frame.h, bit_depth, false, 1, 1, 42);
    cfg.usage = 0;
    cfg.cpu_used = speed;
    cfg.sb_size_128 = true;
    cfg.enable_cdef = postfilters;
    cfg.enable_restoration = postfilters;
    let authored = encode_lowdelay_good_key_frame(
        KeyFramePlanes::new(&frame.y, &frame.u, &frame.v),
        &cfg,
        &EncodeConfig::new(),
        30.0,
        true,
    )
    .expect("encode the GOOD fast-decode key frame");
    let reference_key = &reference[0];
    assert_eq!(
        authored.len(),
        reference_key.len(),
        "{width}x{height} {bit_depth}-bit speed {speed} temporal unit length"
    );
    assert_eq!(
        authored.iter().zip(reference_key).position(|(a, b)| a != b),
        None,
        "first differing byte of the {width}x{height} {bit_depth}-bit speed {speed} key-frame temporal unit"
    );

    (clip, authored, reference.concat())
}

fn libaom_lowdelay_fast_decode(
    clip: &MultiFrameEncodeCell,
    postfilters: bool,
    frame_limit: usize,
    tools: LowDelayTestTools,
) -> Vec<Vec<u8>> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let (width, height, speed, bit_depth) = (clip.w, clip.h, clip.speed, clip.bd);
    let raw_frames = clip.frames.iter().map(|frame| {
        let pixels = frame.y.iter().chain(&frame.u).chain(&frame.v);
        if bit_depth == 8 {
            pixels.map(|&sample| sample as u8).collect::<Vec<_>>()
        } else {
            pixels.flat_map(|&sample| sample.to_le_bytes()).collect()
        }
    });
    let lookahead_args = [
        "--lag-in-frames=2",
        "--auto-alt-ref=0",
        if tools.keyframe_filter {
            "--arnr-maxframes=7"
        } else {
            "--arnr-maxframes=0"
        },
    ];
    let mut child = Command::new(env!("ZENAV1_AOMENC"))
        .args([
            "--quiet",
            "--good",
            "--passes=1",
            "--end-usage=q",
            "--fps=30/1",
            "--timebase=1/30",
            "--threads=1",
            "--i420",
            "--ivf",
            "--enable-interintra-comp=0",
            "--enable-masked-comp=0",
            "--enable-diff-wtd-comp=0",
            "--enable-dual-filter=0",
        ])
        .args(if tools.lookahead {
            &lookahead_args[..]
        } else {
            &["--lag-in-frames=0"][..]
        })
        .arg(format!("--limit={frame_limit}"))
        .arg(format!(
            "--enable-ref-frame-mvs={}",
            u8::from(tools.temporal_mvs)
        ))
        .arg(format!(
            "--enable-warped-motion={}",
            u8::from(tools.warped_motion)
        ))
        .arg(format!("--enable-obmc={}", u8::from(tools.obmc)))
        .arg(format!(
            "--enable-global-motion={}",
            u8::from(tools.global_motion)
        ))
        .arg(format!(
            "--enable-low-complexity-decode={}",
            u8::from(tools.fast_decode)
        ))
        .arg(format!("--cq-level={}", clip.cq_level))
        .arg(format!("--sharpness={}", tools.sharpness))
        .arg(format!("--cpu-used={speed}"))
        .arg(format!("--width={width}"))
        .arg(format!("--height={height}"))
        .arg(format!("--bit-depth={bit_depth}"))
        .arg(format!("--input-bit-depth={bit_depth}"))
        .arg(format!("--enable-cdef={}", u8::from(postfilters)))
        .arg(format!("--enable-restoration={}", u8::from(postfilters)))
        .args(["--output=-", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the pinned aomenc");
    let mut stdin = child.stdin.take().expect("aomenc stdin pipe");
    let output = std::thread::scope(|scope| {
        let writer = scope.spawn(move || {
            for raw_frame in raw_frames {
                stdin.write_all(&raw_frame)?;
            }
            Ok::<_, std::io::Error>(())
        });
        let output = child.wait_with_output().expect("read aomenc output");
        assert!(
            output.status.success(),
            "aomenc failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        writer.join().unwrap().expect("write source frames");
        output
    });
    let reference = aom_bench::ivf_temporal_units(&output.stdout);
    assert_eq!(reference.len(), clip.frames.len());
    reference
}

/// GOOD uses a different chroma trellis table from ALLINTRA. This fixture
/// exercises the GOOD key-frame search before checking both frame payloads.
#[test]
fn good_usage_key_and_p_frames_byte_exact() {
    let cell =
        MultiFrameEncodeCell::translational(&base("interp_f0_good", 64, 64, false, 60), 0, 0);
    let stream = cell.c_encode_inter(false, false);
    let r = parse_inter_2frame_reference(&stream);
    let port_f0 = cell.frame0_cell().port_encode(&stream);
    assert_eq!(port_f0, r.f0_payload, "GOOD key-frame payload");
    let port_f1 = cell.port_encode_inter_p(&stream);
    let port_stream = substitute_frame_payloads(&stream, &[&port_f0, &port_f1]);
    assert_eq!(port_stream, stream, "GOOD key and P frame payloads");
    assert_eq!(
        decode_both(&port_stream, &stream, 64).expect("both streams decode"),
        None
    );
}

/// The cq ladder at 64x64 — the cells that byte-match with the FULL landed
/// model set (inter RD + the switchable interp-filter rate model). Mono
/// exercises the luma-only path; mono cq40 was newly closed by the rs model.
#[test]
fn zero_mv_p_own_search_cq_ladder_byte_exact() {
    run_cell("interp_e2e_64_cq63_420", 64, 64, false, 63);
    for cq in [40, 60, 63] {
        run_cell(&format!("interp_e2e_64_cq{cq}_mono"), 64, 64, true, cq);
    }
}

/// LOW-CQ cells — PINNED OPEN (self-promoting): the next measured missing C
/// model is `av1_simple_motion_search_term_none` (partition_strategy.c:809 —
/// a LINEAR model over simple-motion-search + NONE-rd features that sets
/// `terminate_partition_search` after the NONE stage; GOOD-mode
/// `!frame_is_intra_only`, LIVE at speed 0). Measured at 64x64 cq20
/// (instrumented sibling C): C terminates after NONE (`INSTR-TERM
/// partition_strategy.c:809`, final part=NONE, rd 2,509,154 with the SHARP rs
/// 3931 in the NONE rate) and never evaluates SPLIT; the port searches SPLIT,
/// whose sub-leaves price cheap REGULAR filters (ctx 0 → rs 20), and SPLIT
/// wins — the port codes MORE bytes.
///
/// These three cells BYTE-MATCHED before the interp-filter rate model landed
/// — a two-wrongs-cancel: with rs=0 on every candidate the port's NONE also
/// won at low cq, hiding BOTH missing C models (the rs pricing AND the
/// term_none prune). The rs model is C-verified independently (curvfit
/// differential + the measured per-block filter/rs parity at cq20/cq60), so
/// the honest state is: rs landed, term_none pinned. Porting
/// `simple_motion_search_term_none` (the sms feature extraction over the
/// ported full-pel search + the 4 per-bsize linear models) is the named next
/// rung; when it lands these flip to byte-match and this test FAILS →
/// promote each into the ladder above.
#[test]
fn zero_mv_p_low_cq_term_none_prune_pinned_divergent() {
    for (mono, cq) in [(false, 20), (false, 40), (true, 20)] {
        let label = format!("interp_e2e_64_cq{cq}_{}", if mono { "mono" } else { "420" });
        let cell = MultiFrameEncodeCell::translational(&base(&label, 64, 64, mono, cq), 0, 0);
        let stream = cell.c_encode_inter(false, false);
        let r = parse_inter_2frame_reference(&stream);
        let port_f1 = cell.port_encode_inter_p(&stream);
        assert_ne!(
            port_f1, r.f1_payload,
            "{label} NOW BYTE-MATCHES — promote into the cq ladder gate"
        );
    }
}

/// MULTI-BLOCK 64x128 — PINNED OPEN (self-promoting), root FULLY MEASURED
/// via a byte-inert instrumented sibling libaom (throwaway, removed): the
/// residual is a SEARCH-SPACE gap, not a pack/CDF bug.
///
/// ## Measured facts (2026-07-23, instrumented C at the pinned v3.14.1 SHA)
///
/// 1. The §3 GOOD-mode stream codes **SB128** (`mib_size_log2 = 5` — libaom's
///    GOOD default at every speed), NOT SB64. A 64x128 frame is ONE
///    column-cropped 128x128 superblock whose root codes a gathered 2-way
///    SPLIT/VERT partition symbol (`write_partition`'s `has_rows && !has_cols`
///    arm) before the two visible 64x64 children. The old "two-superblock
///    tile" framing (and `inter_pack_tile_diff.rs`'s hand-rolled SB64 pin) was
///    WRONG about the walk shape; a 64x64 frame is degenerate (both walks emit
///    identical symbols), which is why the single-SB gates match either way.
///    `port_encode_inter_p` now drives the declared SB size.
/// 2. At the cropped root C evaluates SPLIT (rd 248,444,575; children rd
///    133,585,034 + 102,885,701, both NEARESTMV skip) then VERT. VERT's single
///    64x128 sub-block FAILS: `av1_txfm_search`'s final skip-guard
///    (tx_search.c:3893) computes tmprd 250,728,413 > the remaining budget
///    247,851,864 (SPLIT minus the VERT partition bit) → no codeable
///    candidate → SPLIT wins in C.
/// 3. The 64x128 candidate is over-priced because of the INTERP-FILTER search:
///    during encoding the frame filter is SWITCHABLE (the coded REGULAR header
///    value is a POST-encode selection), so every inter candidate pays
///    `rs = av1_get_switchable_rate(..)`. `use_more_sharp_interp = 1`
///    (speed_features.c:1139, GOOD base at EVERY speed, non-boosted frames)
///    gives SHARP a `mul = 90` (10%) RD discount in `interpolation_filter_rd`
///    (interp_search.c) — on the dist-heavy 64x128 model RD the discount lets
///    SHARP displace REGULAR, and its rate at ctx 3 is 3931 vs REGULAR's 109.
///    The children (smaller model RD) keep REGULAR (rs 109 each).
/// 4. The port models NO interp-filter rate on the inter arm (rs = 0), so its
///    64x128 VERT leaf is ~3822 rate units cheaper than C's and WINS the root:
///    port tile `[d7, a0]` (VERT, one block) vs aomenc `[f2, 24, 80]` (SPLIT,
///    two blocks).
///
/// ## The fix (next rung, bounded)
///
/// Model the §3 interp-filter search on the inter arm: the CURVFIT model-rd
/// (`MODELRD_TYPE_INTERP_FILTER = MODELRD_CURVFIT`, model_rd.h:31 — NOT the
/// ported lapndz model; needs `av1_model_rd_curvfit` + tables + a
/// differential), `av1_get_pred_context_switchable_interp`, the
/// switchable-interp cost table, and `interpolation_filter_rd`'s biased
/// accept (`tmp_rd * mul / 100 < *rd`, SHARP mul=90). At zero MV every
/// filter's prediction is identical, so the reduced search is a pure
/// rate/model compare — no convolution needed. The winner's rs then joins the
/// inter leaf's mode_rate (C: rate2_nocoeff) and the skip-guard rd.
///
/// PROMOTED 2026-07-23: the interp-filter rate model landed (curvfit
/// model-rd + `pick_interp_filter_zero_mv` + the per-leaf switchable ctx) and
/// the cell byte-matches — the pin flipped on the landing run, per its
/// self-promotion contract.
#[test]
fn zero_mv_p_own_search_64x128_cropped_sb128_byte_exact() {
    run_cell("interp_e2e_64x128_cq60_420", 64, 128, false, 60);
    run_cell("interp_e2e_64x128_cq20_420", 64, 128, false, 20);
}
