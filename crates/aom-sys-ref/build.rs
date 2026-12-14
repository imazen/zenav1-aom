//! Cargo-driven build of the pinned C libaom oracle that aom-rs measures
//! bit-exactness against ("fresh-box easy mode", repo-reorg #3 Phase 1).
//!
//! A plain `cargo test` builds everything with no manual step:
//!   1. verify the C toolchain (cmake / nasm / a C compiler) is present, else
//!      panic with the one-line install — not a cryptic linker error;
//!   2. auto-init the `upstream/` git submodule (pinned libaom v3.15.3) if empty;
//!   3. build libaom ONCE via cmake in the deterministic single-thread oracle
//!      config (see reference/BUILD_CONFIG.md), cached by the submodule SHA so it
//!      never rebuilds on an unchanged tree;
//!   4. compile the aom-sys-ref shims against the libaom source + generated config;
//!   5. link the static archives.
//!
//! aom-sys-ref is a dev-dependency only, so this build.rs never runs for a
//! downstream consumer of a published crate (invariant A: dependency usage is
//! zero-C).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Pinned libaom oracle commit — must match `.gitmodules` / reference/BUILD_CONFIG.md.
/// Used only as a fallback stamp key if `git` can't report the checked-out SHA.
const PINNED_SHA: &str = "b141d9c45db236335351c8a4b2a14b3ade27c937";

/// Floating-point flags pinned on EVERY oracle translation unit (libaom itself
/// and the shims). See reference/BUILD_CONFIG.md §floating point.
///
/// `-ffp-contract=off` forbids the compiler from fusing `a*b + c` into a single
/// FMA. This is NOT a micro-optimisation knob — it is part of the oracle's
/// *definition*, in the same class as `CONFIG_MULTITHREAD=0`:
///
/// * clang defaults to `-ffp-contract=on` for C. On **aarch64** `fmadd` is
///   baseline, so the default silently contracts and every multiply-accumulate
///   kernel (NN inference, curve fitting, FFT, denoise) rounds ONCE instead of
///   twice. On **x86-64** the same source cannot contract, because the scalar
///   TUs are compiled without FMA — so the flag is a no-op there.
/// * Rust never contracts (there is no fast-math), so the port can only ever
///   produce the unfused value. Without this flag "bit-exact vs libaom" would
///   mean two different things depending on which host ran the differential.
///
/// Pinning it makes the oracle's float arithmetic strictly IEEE-per-operation
/// and therefore host-independent, which is the only form in which a
/// differential harness means anything. (KB-ARM-FLOAT.)
const ORACLE_FP_CFLAGS: &str = "-ffp-contract=off";

/// The oracle shims (aom-sys-ref/shim/*.c), compiled into libaom_shim.a.
const SHIMS: &[&str] = &[
    "entropy_shim",
    "intra_shim",
    "sadvar_shim",
    "convolve_shim",
    "cdef_shim",
    "highbd_intra_shim",
    "hbd_lpf_shim",
    "hbd_lpf_sse2_shim",
    "lowbd_lpf_sse2_shim",
    "hbd_sadvar_shim",
    "txb_shim",
    "intra_edge_shim",
    "quant_fp_shim",
    "qm_shim",
    "wb_shim",
    "modeinfo_shim",
    "avail_shim",
    "rd_shim",
    "hog_shim",
    "dec_shim",
    "pickrst_shim",
    "superres_shim",
    "prune_tx_shim",
    "inter_shim",
    "palette_shim",
    "warp_shim",
    "obmc_shim",
    "me_shim",
    "interintra_shim",
    "compound_shim",
    "compound_convolve_shim",
    "comp_pred_shim",
    "gm_shim",
    "enc_misc_shim",
    "rtcd_probe_shim",
    "cnn_cscalar",
    "rdopt_shim",
    "compound_type_shim",
    "refgop_shim",
    "tf_shim",
    "tf_static_shim",
    "vbp_shim",
    "vbp_static_shim",
    "nonrd_idtx_shim",
    "nonrd_pick_shim",
    "pass2_shim",
    "tpl_shim",
    "ratectrl_shim",
    "tpl_c_shim",
    "reconinter_enc_shim",
    "rcarchive_shim",
    "fp_shim",
    "fp_info_shim",
    "interp_params_shim",
];

/// Shims that need compile flags beyond the default `-O2 ORACLE_FP_CFLAGS`.
///
/// `cnn_cscalar` is the one shim that pulls a libaom .c (av1/encoder/cnn.c)
/// into the shim archive, to get a scalar-bound copy of the CNN engine on
/// targets where RTCD binds the convolve at compile time (KB-ARM-FLOAT root
/// #2). It is built with libaom's own Release flags so it is the same source
/// under the same settings as the copy inside libaom.a — see the header
/// comment in shim/cnn_cscalar.c.
fn extra_shim_cflags(name: &str) -> &'static [&'static str] {
    match name {
        "cnn_cscalar" => &["-O3", "-DNDEBUG"],
        // rdopt_shim pulls av1/encoder/rdopt.c into the shim archive to reach
        // its 95 file-static functions (only ten of rdopt.c's definitions are
        // exported). Same reason as cnn_cscalar for matching libaom's own
        // Release flags: it is the same source, so it should be built the same
        // way. See shim/rdopt_shim.c's header for the evidence-tier argument.
        "rdopt_shim" => &["-O3", "-DNDEBUG"],
        // compound_type_shim pulls av1/encoder/compound_type.c in for the same
        // reason: 32 of its 34 definitions are file-static (only
        // `av1_compound_type_rd` and `av1_handle_inter_intra_mode` are
        // exported). Same source, so it is built the same way.
        "compound_type_shim" => &["-O3", "-DNDEBUG"],
        // ratectrl_shim pulls av1/encoder/ratectrl.c in for the same reason:
        // none of its 31 exported symbols is on the qindex decision path below
        // av1_rc_pick_q_and_bounds, and the twelve minq lookup TABLES are
        // file-static too. Same source, so it is built the same way. -DNDEBUG
        // is doubly required here: rc_pick_q_and_bounds_q_mode ends in three
        // asserts on the qindex bounds. See shim/ratectrl_shim.c's header.
        "ratectrl_shim" => &["-O3", "-DNDEBUG"],
        // tpl_c_shim pulls av1/encoder/tpl_model.c in for the same reason:
        // 42 of its 63 definitions are file-static (only 21 are exported),
        // and the backward-propagation core is entirely in that half. Same
        // source, so it is built the same way.
        "tpl_c_shim" => &["-O3", "-DNDEBUG"],
        // fp_shim pulls av1/encoder/firstpass.c in for the same reason: 29 of
        // its 45 definitions are file-static (only 16 are exported). Same
        // source, so it is built the same way.
        "fp_shim" => &["-O3", "-DNDEBUG"],
        // tf_static_shim pulls av1/encoder/temporal_filter.c in for the same
        // reason: its per-block filter body, normalizer, partition decision and
        // self filter are all file-static. Same source, so it is built the same
        // way. See shim/tf_static_shim.c's header.
        "tf_static_shim" => &["-O3", "-DNDEBUG"],
        // reconinter_enc_shim pulls av1/encoder/reconinter_enc.c in for the
        // masked-compound assembly: `av1_build_wedge_inter_predictor_from_buf`
        // is the file's only exported entry into it, and the two functions
        // that do the work are static.
        "reconinter_enc_shim" => &["-O3", "-DNDEBUG"],
        // vbp_static_shim pulls av1/encoder/var_based_part.c in for the same
        // reason: only four of its definitions are exported, and the whole
        // INTER leaf fill is in the static half. Same source, so it is built
        // the same way. See shim/vbp_static_shim.c's header.
        "vbp_static_shim" => &["-O3", "-DNDEBUG"],
        // nonrd_pick_shim pulls av1/encoder/nonrd_pickmode.c in for the same
        // reason: only two of its definitions are exported, and every decision
        // helper of the speed 8/9 inter search is in the static half. Same
        // source, so it is built the same way. See that shim's header.
        "nonrd_pick_shim" => &["-O3", "-DNDEBUG"],
        // pass2_shim pulls av1/encoder/pass2_strategy.c in for the same
        // reason: seven of its 87 definitions are exported and the whole
        // error/boost model is in the static half. Same source, so it is built
        // the same way. See shim/pass2_shim.c's header on why -ffp-contract=off
        // matters more here than for the integer shims.
        "pass2_shim" => &["-O3", "-DNDEBUG"],
        _ => &[],
    }
}

fn main() {
    // env::var, not env! — the macro bakes in the path of whatever tree first
    // compiled this build script, and a shared CARGO_TARGET_DIR (the perf_arms
    // worktree build) will happily re-execute that stale binary with the
    // deleted path still inside it.
    let manifest = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is always set for builds"),
    );
    // Workspace root = two levels up from crates/aom-sys-ref.
    let workspace_root = manifest
        .join("../..")
        .canonicalize()
        .expect("cannot resolve workspace root from CARGO_MANIFEST_DIR");
    let upstream = workspace_root.join("upstream");

    // 1. Toolchain first — fail fast with a friendly message BEFORE any slow work.
    check_toolchain();

    // 2. Ensure the pinned libaom source is present (auto-init the submodule).
    ensure_submodule(&workspace_root, &upstream);

    // 3. Build libaom once (SHA-keyed cache), producing upstream/build/{libaom.a,...}.
    let build_dir = build_libaom(&upstream);
    let aomenc = if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        "aomenc.exe"
    } else {
        "aomenc"
    };
    println!(
        "cargo::metadata=aomenc={}",
        build_dir.join(aomenc).display()
    );

    // 4. Compile the shims against the libaom source + its generated config headers.
    let shim_lib_dir = compile_shims(&manifest, &upstream, &build_dir);

    // 5. Link: shims first, then libaom, then the C++/math/pthread runtimes.
    println!("cargo:rustc-link-search=native={}", shim_lib_dir.display());
    println!("cargo:rustc-link-lib=static=aom_shim");
    println!("cargo:rustc-link-search=native={}", build_dir.display());
    println!("cargo:rustc-link-lib=static=aom");
    // libaom is C, but the archive is linked by CXX; pull in the C++ runtime +
    // libm + pthread in case any TU needs them. The C++ runtime's NAME is
    // platform-specific: Apple ships libc++ (there is no libstdc++ to link, and
    // asking for it fails the link outright with "library 'stdc++' not found").
    // On Apple targets libm and libpthread are both part of libSystem, which is
    // always linked, so naming them is unnecessary there.
    if cfg!(target_vendor = "apple") {
        println!("cargo:rustc-link-lib=dylib=c++");
    } else {
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=m");
        println!("cargo:rustc-link-lib=dylib=pthread");
    }

    // Re-run when the pinned submodule commit changes (best-effort).
    if let Some(head) = submodule_head_file(&upstream) {
        println!("cargo:rerun-if-changed={}", head.display());
    }
    println!(
        "cargo:rerun-if-changed={}",
        build_dir.join("libaom.a").display()
    );
}

/// Verify the C-oracle build tools exist. Panic with the one-line install if not,
/// rather than letting cmake/the linker fail cryptically later.
///
/// `nasm` is only required on x86/x86_64; on aarch64 libaom uses C + NEON
/// intrinsics and never invokes an external assembler.
fn check_toolchain() {
    let require_nasm = match std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("x86") | Ok("x86_64") => true,
        Ok(_) => false,
        Err(_) => cfg!(any(target_arch = "x86", target_arch = "x86_64")),
    };
    let cmake = tool_ok("cmake", "--version");
    let nasm = !require_nasm || tool_ok("nasm", "--version");
    let cc = pick_c_compiler().is_some();

    if cmake && nasm && cc {
        return;
    }
    let mut missing = Vec::new();
    if !cmake {
        missing.push("cmake");
    }
    if !nasm {
        missing.push("nasm");
    }
    if !cc {
        missing.push("a C compiler (build-essential / clang)");
    }
    let (tools_desc, apt_pkgs) = if require_nasm {
        ("cmake + nasm + a C compiler", "cmake nasm build-essential")
    } else {
        ("cmake + a C compiler", "cmake build-essential")
    };
    panic!(
        "aom-sys-ref: missing C-oracle build tool(s): {}.\n\
         The pinned libaom oracle is built from source ({tools_desc}). \
         Install with:\n\
         \n    sudo apt-get install {apt_pkgs}\n\n\
         (see reference/BUILD_CONFIG.md for the oracle build config).",
        missing.join(", ")
    );
}

/// True if `<cmd> <arg>` runs and exits 0 (output suppressed).
fn tool_ok(cmd: &str, arg: &str) -> bool {
    Command::new(cmd)
        .arg(arg)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Pick a C compiler for the shims: prefer clang (what the shims were developed
/// against), else the platform `cc`, else gcc.
fn pick_c_compiler() -> Option<&'static str> {
    ["clang", "cc", "gcc"]
        .into_iter()
        .find(|&cc| tool_ok(cc, "--version"))
        .map(|v| v as _)
}

/// Ensure the `upstream/` libaom submodule is checked out. Auto-init if empty;
/// otherwise fail with the exact command to run.
fn ensure_submodule(workspace_root: &Path, upstream: &Path) {
    // libaom's source root has a CMakeLists.txt — use it as the "present" sentinel.
    let sentinel = upstream.join("CMakeLists.txt");
    if sentinel.exists() {
        return;
    }

    eprintln!(
        "aom-sys-ref: `upstream/` submodule is empty — running \
         `git submodule update --init upstream` ..."
    );
    let ran = Command::new("git")
        .args(["submodule", "update", "--init", "upstream"])
        .current_dir(workspace_root)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    if !ran || !sentinel.exists() {
        panic!(
            "aom-sys-ref: the pinned libaom C oracle submodule at `upstream/` is \
             not checked out, and auto-init failed. Run:\n\
             \n    git submodule update --init upstream\n\n\
             (or clone the repo with `git clone --recurse-submodules ...`)."
        );
    }
}

/// The cargo TARGET triple, and whether it differs from the HOST triple.
///
/// Cross-target builds exist so a differential can be executed on a SECOND ISA,
/// which is the only way to observe the shim contracts that are compiled away
/// on the host — see `docs/DIFFERENTIAL_PLAYBOOK.md` §3a. On an Apple Silicon
/// box `--target x86_64-apple-darwin` builds an x86 oracle and Rosetta runs it.
fn target_triple() -> (String, bool) {
    let target = std::env::var("TARGET").unwrap_or_default();
    let host = std::env::var("HOST").unwrap_or_default();
    let cross = !target.is_empty() && !host.is_empty() && target != host;
    (target, cross)
}

/// The libaom cmake toolchain file for a cross target, if the pinned tree ships
/// one. Returns `None` for the host target (cmake needs no toolchain then) and
/// for targets libaom has no toolchain for, which then fail loudly in cmake
/// rather than silently configuring for the host arch.
///
/// Measured 2026-08-31: passing only `-DCMAKE_OSX_ARCHITECTURES=x86_64` is NOT
/// enough — libaom derives `AOM_TARGET_CPU` itself and happily generated NEON
/// rtcd headers for an "x86_64" configure. The toolchain file is what actually
/// switches the arch.
fn cmake_toolchain_for(upstream: &Path, target: &str) -> Option<PathBuf> {
    let name = match target {
        "x86_64-apple-darwin" => "x86_64-macos.cmake",
        "aarch64-apple-darwin" => "arm64-macos.cmake",
        "i686-unknown-linux-gnu" => "x86-linux.cmake",
        _ => return None,
    };
    let p = upstream.join("cmake").join("toolchains").join(name);
    p.exists().then_some(p)
}

/// Build libaom once, cached on the checked-out submodule SHA. Returns the build
/// directory that holds libaom.a + the generated config headers.
///
/// The HOST target keeps the historical `upstream/build` path so an existing
/// cached oracle is reused unchanged; any other target gets its own
/// `upstream/build-<triple>` so a cross build cannot clobber it (the SHA stamp
/// alone would not notice, and linking aarch64 objects into an x86 binary fails
/// with an unrelated-looking error).
fn build_libaom(upstream: &Path) -> PathBuf {
    let (target, cross) = target_triple();
    let build_dir = if cross {
        upstream.join(format!("build-{target}"))
    } else {
        upstream.join("build")
    };
    let lib = build_dir.join("libaom.a");
    let stamp = build_dir.join(".aom-oracle-sha");
    // The stamp keys on the submodule SHA, the pinned FP flags AND a digest of
    // the submodule's working-tree diff, so a build dir produced before
    // ORACLE_FP_CFLAGS existed, with different flags, OR from an instrumented
    // tree (`just upstream-instrument`, docs/upstream-instrumentation/) rebuilds
    // instead of being silently reused. Found 2026-09-24: the SHA-only stamp
    // let a libaom.a compiled from 965 lines of env-gated `fprintf` traces
    // survive `git -C upstream checkout -- .`, so "pristine" linked the
    // instrumented oracle.
    let sha = format!(
        "{} {} {}",
        current_sha(upstream),
        ORACLE_FP_CFLAGS,
        worktree_digest(upstream)
    );

    // Cache (invariant C, the dominant cost): skip the minutes-long cmake build
    // when libaom.a already exists for the current submodule SHA.
    if lib.exists() {
        if let Ok(prev) = std::fs::read_to_string(&stamp) {
            if prev.trim() == sha {
                return build_dir;
            }
        }
    }

    std::fs::create_dir_all(&build_dir).expect("cannot create the oracle build dir");

    // Configure — the deterministic single-thread oracle config (BUILD_CONFIG.md).
    // CONFIG_MULTITHREAD=0 => deterministic encoder output target; this is the
    // definition against which aom-rs bit-exactness is measured. DO NOT change
    // these flags without updating BUILD_CONFIG.md and the CI cache salt.
    // The Apple toolchain files carry the arch in `CMAKE_C_FLAGS_INIT`, and a
    // command-line `-DCMAKE_C_FLAGS=` OVERRIDES `_INIT` — so passing
    // ORACLE_FP_CFLAGS on its own silently drops `-arch x86_64` from the COMPILE
    // step while the linker flags keep it, and cmake's compiler probe fails with
    // "found architecture 'arm64', required architecture 'x86_64'". Append the
    // arch here instead of losing it. (Measured 2026-08-31.)
    let arch_flag = if cross && target.ends_with("-apple-darwin") {
        match target.split('-').next() {
            Some("x86_64") => " -arch x86_64",
            Some("aarch64") => " -arch arm64",
            _ => "",
        }
    } else {
        ""
    };
    let c_flags = format!("{ORACLE_FP_CFLAGS}{arch_flag}");

    let mut configure_cmd = Command::new("cmake");
    if cross {
        let tc = cmake_toolchain_for(upstream, &target).unwrap_or_else(|| {
            panic!(
                "aom-sys-ref: no libaom cmake toolchain file for target `{target}`. \
                 A cross oracle build needs one — configuring without it silently \
                 produces HOST rtcd headers (measured). Add the mapping in \
                 `cmake_toolchain_for`."
            )
        });
        configure_cmd.arg(format!("-DCMAKE_TOOLCHAIN_FILE={}", tc.display()));
    }
    let configure = configure_cmd
        .arg("-S")
        .arg(upstream)
        .arg("-B")
        .arg(&build_dir)
        // CMAKE_C_FLAGS is empty in libaom's own build (it accumulates into
        // CMAKE_C_FLAGS_RELEASE), and cmake emits ${CMAKE_C_FLAGS} before
        // ${CMAKE_C_FLAGS_<CONFIG>}; libaom never sets -ffp-contract itself, so
        // this survives to every TU. See ORACLE_FP_CFLAGS.
        .arg(format!("-DCMAKE_C_FLAGS={c_flags}"))
        .args([
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCONFIG_MULTITHREAD=0",
            "-DENABLE_TESTS=1",
            "-DENABLE_EXAMPLES=1",
            "-DENABLE_APPS=1",
            "-DENABLE_TOOLS=1",
            "-DCONFIG_AV1_DECODER=1",
            "-DCONFIG_AV1_ENCODER=1",
        ])
        .status()
        .expect("failed to spawn cmake (configure) for the libaom oracle");
    assert!(
        configure.success(),
        "cmake configure of the libaom oracle failed"
    );

    // Build the library + the aomenc/aomdec tools (used by the conformance +
    // coverage xtasks). One build, reused by every test binary.
    // Honour cargo's own job budget (`cargo build -j N` exports NUM_JOBS) so the
    // oracle build cannot oversubscribe a box that is deliberately capped;
    // fall back to the host parallelism when it is absent.
    let jobs = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        })
        .to_string();
    let build = Command::new("cmake")
        .arg("--build")
        .arg(&build_dir)
        .arg("--target")
        .arg("aom")
        .arg("aomenc")
        .arg("aomdec")
        .arg("-j")
        .arg(&jobs)
        .status()
        .expect("failed to spawn cmake (build) for the libaom oracle");
    assert!(build.success(), "cmake build of the libaom oracle failed");

    assert!(
        lib.exists(),
        "libaom.a missing after the oracle build: {}",
        lib.display()
    );
    // Stamp the build so unchanged trees skip the rebuild next time.
    std::fs::write(&stamp, &sha).ok();
    build_dir
}

/// The checked-out submodule commit SHA, or the pinned constant if git can't tell.
fn current_sha(upstream: &Path) -> String {
    Command::new("git")
        .arg("-C")
        .arg(upstream)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| PINNED_SHA.to_string())
}

/// Stable digest of `git diff HEAD` in the submodule: `"clean"` for a pristine
/// tree, otherwise a hash of the tracked-file changes (an applied instrumentation
/// patch). Untracked files are not part of the oracle build and are ignored.
/// Falls back to `"unknown"` when git is unavailable, which only ever forces a
/// rebuild, never a stale reuse.
fn worktree_digest(upstream: &Path) -> String {
    use std::hash::{Hash, Hasher};
    let out = Command::new("git")
        .arg("-C")
        .arg(upstream)
        .args(["diff", "HEAD", "--", "."])
        .output()
        .ok()
        .filter(|o| o.status.success());
    match out {
        Some(o) if o.stdout.is_empty() => "clean".to_string(),
        Some(o) => {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            o.stdout.hash(&mut h);
            format!("dirty-{:016x}", h.finish())
        }
        None => "unknown".to_string(),
    }
}

/// Absolute path to the submodule's `HEAD` file (for rerun tracking), if resolvable.
fn submodule_head_file(upstream: &Path) -> Option<PathBuf> {
    let out = Command::new("git")
        .arg("-C")
        .arg(upstream)
        .args(["rev-parse", "--absolute-git-dir"])
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    let git_dir = String::from_utf8(out.stdout).ok()?;
    let head = PathBuf::from(git_dir.trim()).join("HEAD");
    head.exists().then_some(head)
}

/// Compile the oracle shims into libaom_shim.a against the libaom source and its
/// cmake-generated config headers. Returns the directory holding the archive.
fn compile_shims(manifest: &Path, upstream: &Path, build_dir: &Path) -> PathBuf {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let shim_dir = manifest.join("shim");
    let cc = pick_c_compiler().expect("no C compiler for the shims (checked earlier)");

    let mut objs = Vec::new();
    for name in SHIMS {
        let shim_c = shim_dir.join(format!("{name}.c"));
        let obj = out_dir.join(format!("{name}.o"));
        // `-DNDEBUG` is REQUIRED for ABI agreement, not just to silence asserts.
        // The oracle archive is built `CMAKE_BUILD_TYPE=Release`, i.e. with
        // NDEBUG, and `av1/encoder/block.h:1404` puts a `SetOffsetsLoc
        // last_set_offsets_loc` member inside `MACROBLOCK` under
        // `#ifndef NDEBUG`. Without this flag a shim's `MACROBLOCK` is LARGER
        // than libaom's, so every field of any struct that embeds one — most
        // importantly `AV1_COMP` — sits at a different offset in the shim than
        // in the archive. Measured 2026-08-31: a shim that filled
        // `cpi->common.seq_params` and called `av1_rc_bits_per_mb` segfaulted,
        // because libaom read `cpi->common` from the wrong offset. Shims that
        // only touch `MACROBLOCKD` (blockd.h, which has no NDEBUG-conditional
        // members) were unaffected, which is why this went unnoticed.
        // A cross build must compile the shim TU for the TARGET, not the host —
        // otherwise the objects are the wrong arch and the link fails late with
        // an error that names the symbol rather than the cause.
        let (target, cross) = target_triple();
        let mut cmd = Command::new(cc);
        if cross {
            cmd.arg(format!("--target={target}"));
        }
        let status = cmd
            .args(["-O2", "-DNDEBUG", ORACLE_FP_CFLAGS, "-c"])
            .args(extra_shim_cflags(name))
            .arg(&shim_c)
            .arg("-o")
            .arg(&obj)
            .arg(format!("-I{}", upstream.display()))
            .arg(format!("-I{}", build_dir.display()))
            .status()
            .unwrap_or_else(|e| panic!("failed to spawn {cc} for shim {name}: {e}"));
        assert!(status.success(), "{name} shim compile failed");
        println!("cargo:rerun-if-changed={}", shim_c.display());
        objs.push(obj);
    }

    let lib = out_dir.join("libaom_shim.a");
    let _ = std::fs::remove_file(&lib); // ar `crus` appends; start clean.
    let mut ar = Command::new("ar");
    ar.arg("crus").arg(&lib);
    for o in &objs {
        ar.arg(o);
    }
    assert!(
        ar.status().expect("failed to spawn ar").success(),
        "ar failed to build libaom_shim.a"
    );
    out_dir
}
