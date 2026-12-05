//! Differential harness for the highbd (10/12-bit) quantizers vs C libaom:
//! av1_highbd_quantize_fp + aom_highbd_quantize_b (no quant matrix), log_scale
//! 0/1/2. Wider coefficient range than lowbd (12-bit transform magnitudes).

use aom_dsp::quant::simd::av1_highbd_quantize_fp_no_qmatrix_dispatch;
use aom_dsp::quant::{aom_highbd_quantize_b_no_qmatrix, av1_highbd_quantize_fp_no_qmatrix};
use aom_sys_ref as c;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn coeff(&mut self) -> i32 {
        // 12-bit-depth transform magnitudes can exceed the 8-bit range.
        (self.next() % (1 << 23)) as i32 - (1 << 22)
    }
    fn i16r(&mut self, lo: i32, hi: i32) -> i16 {
        (lo + (self.next() % (hi - lo) as u64) as i32) as i16
    }
}

fn perm(rng: &mut Rng, n: usize) -> Vec<i16> {
    let mut v: Vec<i16> = (0..n as i16).collect();
    for i in (1..n).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
    v
}

#[test]
fn highbd_quantize_fp_differential() {
    let mut rng = Rng(0x_86bd_9e37_79b9_7c15);
    for &n in &[16usize, 64, 256, 1024] {
        for log_scale in 0..=2 {
            for _ in 0..2000 {
                let scan = perm(&mut rng, n);
                let coeff: Vec<i32> = (0..n).map(|_| rng.coeff()).collect();
                let round = [rng.i16r(1, 2000), rng.i16r(1, 2000)];
                let quant = [rng.i16r(1, 32767), rng.i16r(1, 32767)];
                let dequant = [rng.i16r(1, 8000), rng.i16r(1, 8000)];
                let mut q = vec![0i32; n];
                let mut dq = vec![0i32; n];
                let eob = av1_highbd_quantize_fp_no_qmatrix(
                    &quant, &dequant, &round, log_scale, &scan, &coeff, &mut q, &mut dq,
                );
                let (qw, dqw, ew) =
                    c::ref_highbd_quantize_fp(log_scale, &coeff, &round, &quant, &dequant, &scan);
                assert_eq!(eob, ew, "hbd fp eob n={n} ls={log_scale}");
                assert_eq!(q, qw, "hbd fp qcoeff n={n} ls={log_scale}");
                assert_eq!(dq, dqw, "hbd fp dqcoeff n={n} ls={log_scale}");
                let eob = av1_highbd_quantize_fp_no_qmatrix_dispatch(
                    &quant, &dequant, &round, log_scale, &scan, &coeff, &mut q, &mut dq,
                );
                assert_eq!(eob, ew, "hbd fp dispatch eob n={n} ls={log_scale}");
                assert_eq!(q, qw, "hbd fp dispatch qcoeff n={n} ls={log_scale}");
                assert_eq!(dq, dqw, "hbd fp dispatch dqcoeff n={n} ls={log_scale}");
            }
        }
    }
}

#[test]
fn highbd_quantize_fp_dispatch_preserves_sparse_eob_and_wrapping() {
    let mut rng = Rng(0x_86bd_70b3_9da4_1932);
    for scale in 0..=2 {
        for _ in 0..512 {
            let scan = perm(&mut rng, 64);
            let mut coeff = [0; 64];
            for c in coeff.iter_mut().step_by(7) {
                *c = rng.next() as i32;
            }
            coeff[13] = i32::MIN;
            let round = [rng.next() as i16, rng.next() as i16];
            let quant = [rng.next() as i16, rng.next() as i16];
            let dequant = [rng.next() as i16, rng.next() as i16];
            let mut q = [0; 64];
            let mut dq = [0; 64];
            let eob = av1_highbd_quantize_fp_no_qmatrix(
                &quant, &dequant, &round, scale, &scan, &coeff, &mut q, &mut dq,
            );
            let mut got_q = [i32::MAX; 64];
            let mut got_dq = [i32::MAX; 64];
            let got_eob = av1_highbd_quantize_fp_no_qmatrix_dispatch(
                &quant,
                &dequant,
                &round,
                scale,
                &scan,
                &coeff,
                &mut got_q,
                &mut got_dq,
            );
            assert_eq!((got_eob, got_q, got_dq), (eob, q, dq), "scale {scale}");
        }
    }
}

#[test]
fn highbd_quantize_b_differential() {
    let mut rng = Rng(0x_86bd_c057_0000_b111);
    for &n in &[16usize, 64, 256, 1024] {
        for log_scale in 0..=2 {
            for _ in 0..2000 {
                let scan = perm(&mut rng, n);
                let mut iscan = vec![0i16; n];
                for (i, &s) in scan.iter().enumerate() {
                    iscan[s as usize] = i as i16;
                }
                let mut coeff: Vec<i32> = (0..n).map(|_| rng.coeff()).collect();
                // Every ~64th iter pins the v3 kernel's overflow-guard lanes:
                // |coeff| past GUARD (2^26) forces the scalar chunk path, and
                // i32::MIN exercises the wrapped-abs lane.
                // x86-64 only: `abs_coeff * wt` and the wrapped abs of
                // i32::MIN are signed-overflow UB in `_c` that the port
                // mirrors as x86 clang emits it (e0a1b95); aarch64 clang
                // emits something else (CI aarch64 legs 2026-09-25: C gives
                // 0 where x86 gives 1064067850). Real coefficients stay
                // below 2^26 (KB-ARM-FLOAT root #3).
                if rng.next().is_multiple_of(64) && cfg!(target_arch = "x86_64") {
                    coeff[0] = i32::MIN;
                    coeff[n / 3] = i32::MAX;
                    coeff[2 * n / 3] = -(1 << 27);
                    coeff[n / 2] = (1 << 26) + 7;
                }
                let zbin = [rng.i16r(1, 1500), rng.i16r(1, 1500)];
                let round = [rng.i16r(1, 2000), rng.i16r(1, 2000)];
                let quant = [rng.i16r(1, 32767), rng.i16r(1, 32767)];
                let quant_shift = [rng.i16r(1, 32767), rng.i16r(1, 32767)];
                let dequant = [rng.i16r(1, 8000), rng.i16r(1, 8000)];
                let mut q = vec![0i32; n];
                let mut dq = vec![0i32; n];
                let eob = aom_highbd_quantize_b_no_qmatrix(
                    &zbin,
                    &round,
                    &quant,
                    &quant_shift,
                    &dequant,
                    log_scale,
                    &scan,
                    &iscan,
                    &coeff,
                    &mut q,
                    &mut dq,
                );
                let (qw, dqw, ew) = c::ref_highbd_quantize_b(
                    log_scale,
                    &coeff,
                    &zbin,
                    &round,
                    &quant,
                    &quant_shift,
                    &dequant,
                    &scan,
                );
                assert_eq!(eob, ew, "hbd b eob n={n} ls={log_scale}");
                assert_eq!(q, qw, "hbd b qcoeff n={n} ls={log_scale}");
                assert_eq!(dq, dqw, "hbd b dqcoeff n={n} ls={log_scale}");
            }
        }
    }
}
