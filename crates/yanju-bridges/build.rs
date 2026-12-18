// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Build script: no-op unless the `gecode-bridge` feature is enabled.
//!
//! With the feature on, it looks for the Gecode headers (`GECODE_DIR`, then
//! common system prefixes), reads `GECODE_VERSION` from `gecode/support/config.hpp`
//! and compares the major version with the supported one. Problems never panic:
//! they become a `cargo:warning` plus a cfg (`gecode_not_found` /
//! `gecode_version_mismatch`) that the crate turns into runtime errors.
//!
//! When the headers are found with a supported version, the `extern "C"` C++
//! shim (`gecode-shim/gecode_shim.cpp`) is compiled with the `cc` crate and
//! linked against Gecode; success sets cfg `gecode_shim` (the real
//! `GecodeBridge`), failure only warns (cfg `gecode_shim_failed`, runtime
//! `Unavailable`), so `cargo check --features gecode-bridge` works without
//! Gecode. Hand-written shim instead of bindgen: Gecode's API is C++ and
//! bindgen would need libclang at build time.
//!
//! Environment:
//! - `GECODE_DIR`: install prefix (with `include/`) or include directory.
//! - `GECODE_LIB_DIR`: library directory (default: `<prefix>/lib`, `lib64`).
//! - `GECODE_LIBS`: libraries to link, comma/space separated (default:
//!   `gecode` if `libgecode.*` exists there, else
//!   `gecodesearch gecodeint gecodekernel gecodesupport`).
//! - `CXX` / `CXXSTDLIB` / `CXXFLAGS`: honoured by the `cc` crate (e.g.
//!   `CXXSTDLIB=c++` when Gecode was built against libc++).

use std::path::{Path, PathBuf};

const SUPPORTED_MAJOR: u32 = 6;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=gecode-shim/gecode_shim.cpp");
    for v in [
        "GECODE_DIR",
        "GECODE_LIB_DIR",
        "GECODE_LIBS",
        "CXX",
        "CXXSTDLIB",
    ] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    println!("cargo:rustc-check-cfg=cfg(gecode_not_found)");
    println!("cargo:rustc-check-cfg=cfg(gecode_version_mismatch)");
    println!("cargo:rustc-check-cfg=cfg(gecode_shim)");
    println!("cargo:rustc-check-cfg=cfg(gecode_shim_failed)");
    if std::env::var_os("CARGO_FEATURE_GECODE_BRIDGE").is_none() {
        return;
    }

    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(d) = std::env::var_os("GECODE_DIR") {
        roots.push(PathBuf::from(d));
    }
    for p in [
        "/usr/include",
        "/usr/local/include",
        "/opt/homebrew/include",
    ] {
        roots.push(PathBuf::from(p));
    }
    let candidates: Vec<PathBuf> = roots
        .iter()
        .flat_map(|r| {
            [
                r.join("gecode/support/config.hpp"),
                r.join("include/gecode/support/config.hpp"),
            ]
        })
        .collect();
    // Rerun when a probed header appears, changes or disappears. Only paths
    // that exist are emitted (a missing path is perpetually dirty); a directory
    // is rescanned by cargo, so watching the existing ancestors catches creation.
    for r in &roots {
        for sub in [
            "",
            "gecode",
            "gecode/support",
            "include",
            "include/gecode",
            "include/gecode/support",
        ] {
            let d = r.join(sub);
            if d.is_dir() {
                println!("cargo:rerun-if-changed={}", d.display());
            }
        }
    }
    let header = candidates.iter().find(|p| p.is_file()).cloned();

    let Some(header) = header else {
        println!("cargo:rustc-cfg=gecode_not_found");
        println!("cargo:warning=yanju-bridges: Gecode headers not found (set GECODE_DIR); GecodeBridge will return BridgeError::Unavailable at runtime");
        return;
    };
    println!("cargo:rerun-if-changed={}", header.display());
    let text = std::fs::read_to_string(&header).unwrap_or_default();
    let version = text
        .lines()
        .find(|l| l.contains("#define GECODE_VERSION "))
        .and_then(|l| l.split('"').nth(1))
        .map(str::to_owned);
    println!(
        "cargo:rustc-env=CP_GECODE_VERSION={}",
        version.as_deref().unwrap_or("unknown")
    );
    match version {
        Some(v)
            if v.split('.').next().and_then(|m| m.parse::<u32>().ok()) == Some(SUPPORTED_MAJOR) => {
        }
        other => {
            println!("cargo:rustc-cfg=gecode_version_mismatch");
            println!(
                "cargo:warning=yanju-bridges: Gecode version mismatch: found {:?}, supported major {SUPPORTED_MAJOR}.x",
                other
            );
            return;
        }
    }

    // `<include>/gecode/support/config.hpp` -> `<include>`.
    let include = header
        .ancestors()
        .nth(3)
        .map(Path::to_path_buf)
        .unwrap_or_default();
    #[cfg(feature = "gecode-bridge")]
    build_shim(&include);
    #[cfg(not(feature = "gecode-bridge"))]
    let _ = include;
}

#[cfg(feature = "gecode-bridge")]
fn lib_dir(include: &Path) -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("GECODE_LIB_DIR") {
        return Some(PathBuf::from(d));
    }
    let prefix = include.parent()?;
    ["lib", "lib64"]
        .iter()
        .map(|l| prefix.join(l))
        .find(|d| d.is_dir())
}

#[cfg(feature = "gecode-bridge")]
fn build_shim(include: &Path) {
    let mut b = cc::Build::new();
    b.cpp(true)
        .file("gecode-shim/gecode_shim.cpp")
        .include(include)
        .flag_if_supported("-std=c++17")
        .flag_if_supported("-w")
        .cargo_warnings(false)
        // Linked below, after the Gecode libraries (static link order).
        .cpp_link_stdlib(None);
    if let Err(e) = b.try_compile("cpbridges_gecode_shim") {
        println!("cargo:rustc-cfg=gecode_shim_failed");
        println!("cargo:warning=yanju-bridges: compiling the Gecode shim failed ({e}); GecodeBridge will return BridgeError::Unavailable at runtime");
        return;
    }
    let dir = lib_dir(include);
    if let Some(d) = &dir {
        println!("cargo:rustc-link-search=native={}", d.display());
    }
    let libs: Vec<String> = match std::env::var("GECODE_LIBS") {
        Ok(s) if !s.trim().is_empty() => s
            .split([',', ' '])
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect(),
        _ => {
            let single = dir.as_ref().is_some_and(|d| {
                ["libgecode.a", "libgecode.so", "libgecode.dylib"]
                    .iter()
                    .any(|f| d.join(f).is_file())
            });
            if single {
                vec!["gecode".into()]
            } else {
                ["gecodesearch", "gecodeint", "gecodekernel", "gecodesupport"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect()
            }
        }
    };
    for l in &libs {
        // Static when only `lib<l>.a` exists (some linkers refuse an archive
        // for a dynamic `-l`); otherwise let the linker pick.
        let only_static = !l.contains('=')
            && dir.as_ref().is_some_and(|d| {
                d.join(format!("lib{l}.a")).is_file()
                    && !["so", "dylib"]
                        .iter()
                        .any(|e| d.join(format!("lib{l}.{e}")).is_file())
            });
        if only_static {
            println!("cargo:rustc-link-lib=static={l}");
        } else {
            println!("cargo:rustc-link-lib={l}");
        }
    }
    let stdlib = match std::env::var("CXXSTDLIB") {
        Ok(s) => s,
        Err(_) if std::env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple") => {
            "c++".into()
        }
        Err(_) => "stdc++".into(),
    };
    if !stdlib.is_empty() {
        println!("cargo:rustc-link-lib={stdlib}");
    }
    // Gecode's search engines use threads.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-lib=pthread");
    }
    println!("cargo:rustc-cfg=gecode_shim");
}
