// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Private, integrity-checked on-disk cache for the compiled JVM glue classes
//! (used by [`crate::jvm`]; compiled for tests in every configuration so the
//! security checks are tested without a JDK).
//!
//! Threat model: the class files in the cache are loaded into the JVM and run
//! with the caller's privileges, so nobody else may be able to plant or alter
//! them. Design:
//!
//! - **Location**: a per-user directory, never a shared temp dir:
//!   `$CP_BRIDGES_CACHE_DIR`, else `$XDG_CACHE_HOME/yanju-bridges`, else
//!   `$HOME/.cache/yanju-bridges` (relative values are ignored). No usable
//!   variable is an error (`NotReady`), not a fallback to `/tmp`.
//! - **Ownership / permissions** (Unix): the cache root is created with mode
//!   0700 and must be a directory owned by the effective uid with no group or
//!   other write bit; otherwise the bridge refuses to use it (`NotReady` with
//!   the reason). Every directory and file of a cache entry must also be owned
//!   by the effective uid, must not be a symlink and must not be group/other
//!   writable. (Non-Unix: no owner/mode checks; the hashes below still apply.)
//! - **Atomic publication**: each entry is built in a fresh private
//!   (`create_dir`, mode 0700, unique name) temporary directory inside the
//!   cache root, its files are made non-group/other-writable, a `STAMP`
//!   manifest with the SHA-256 of every file is written, and the directory is
//!   renamed into place (`rename` of a directory is atomic; a concurrent
//!   writer that loses the race discards its copy and uses the winner's after
//!   verifying it).
//! - **Verification before every load**: the entry's file set must equal the
//!   manifest exactly (no extra class can be slipped in) and every file must
//!   hash to its recorded SHA-256. A failing entry is moved aside, deleted and
//!   rebuilt.
//!
//! The cache key (entry name) is a SHA-256 over everything that determines the
//! compiled output (see `jvm::compile_glue`): glue source, solver class path
//! (paths, sizes, mtimes) and the JDK identity (`javac` path and `javac
//! -version` output).

use crate::error::BridgeError;
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const STAMP: &str = "STAMP";
const CLASSES: &str = "classes";
const STAMP_HEADER: &str = "yanju-bridges-glue-v1";

fn err(m: String) -> BridgeError {
    BridgeError::NotReady(m)
}

// ---------------------------------------------------------------- SHA-256 --

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// SHA-256 of `data` (FIPS 180-4; small self-contained implementation, the
/// inputs are a few class files).
pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, c) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7]
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [
                t1.wrapping_add(t2),
                v[0],
                v[1],
                v[2],
                v[3].wrapping_add(t1),
                v[4],
                v[5],
                v[6],
            ];
        }
        for (a, b) in h.iter_mut().zip(v) {
            *a = a.wrapping_add(b);
        }
    }
    let mut out = [0u8; 32];
    for (i, x) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&x.to_be_bytes());
    }
    out
}

pub(crate) fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

// --------------------------------------------------------------- location --

/// The default cache root from the environment (see the module docs).
#[cfg_attr(not(feature = "jvm-bridge"), allow(dead_code))]
pub(crate) fn default_base() -> Result<PathBuf, BridgeError> {
    base_from(
        std::env::var_os("CP_BRIDGES_CACHE_DIR"),
        std::env::var_os("XDG_CACHE_HOME"),
        std::env::var_os("HOME"),
    )
}

pub(crate) fn base_from(
    explicit: Option<OsString>,
    xdg: Option<OsString>,
    home: Option<OsString>,
) -> Result<PathBuf, BridgeError> {
    let abs = |v: Option<OsString>| v.map(PathBuf::from).filter(|p| p.is_absolute());
    if let Some(p) = abs(explicit) {
        return Ok(p);
    }
    if let Some(p) = abs(xdg) {
        return Ok(p.join("yanju-bridges"));
    }
    if let Some(p) = abs(home) {
        return Ok(p.join(".cache").join("yanju-bridges"));
    }
    Err(err(
        "no per-user cache directory for the JVM glue classes: set CP_BRIDGES_CACHE_DIR, XDG_CACHE_HOME or HOME (absolute)".into(),
    ))
}

// ------------------------------------------------------ ownership / modes --

#[cfg(unix)]
pub(crate) fn current_uid() -> u32 {
    // SAFETY: `geteuid` has no preconditions and cannot fail.
    unsafe { libc::geteuid() }
}

/// Owner / mode policy for a cache path: owned by `uid`, no group/other write.
#[cfg(unix)]
fn check_meta(p: &Path, md: &std::fs::Metadata, uid: u32) -> Result<(), BridgeError> {
    use std::os::unix::fs::MetadataExt;
    if md.uid() != uid {
        return Err(err(format!(
            "refusing JVM glue cache path {}: owned by uid {}, not by the current user (uid {uid})",
            p.display(),
            md.uid()
        )));
    }
    if md.mode() & 0o022 != 0 {
        return Err(err(format!(
            "refusing JVM glue cache path {}: group- or world-writable (mode {:o}); run `chmod go-w` on it",
            p.display(),
            md.mode() & 0o7777
        )));
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_meta(_: &Path, _: &std::fs::Metadata, _: u32) -> Result<(), BridgeError> {
    Ok(())
}

#[cfg(not(unix))]
pub(crate) fn current_uid() -> u32 {
    0
}

fn mkdir_private(p: &Path) -> std::io::Result<()> {
    let mut b = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        b.mode(0o700);
    }
    b.create(p)
}

/// Create the cache root (and missing parents, mode 0700) and check it is a
/// directory owned by `uid` without group/other write.
pub(crate) fn ensure_root(root: &Path, uid: u32) -> Result<(), BridgeError> {
    if !root.exists() {
        let mut b = std::fs::DirBuilder::new();
        b.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            b.mode(0o700);
        }
        b.create(root)
            .map_err(|e| err(format!("cannot create {}: {e}", root.display())))?;
    }
    let md =
        std::fs::metadata(root).map_err(|e| err(format!("cannot stat {}: {e}", root.display())))?;
    if !md.is_dir() {
        return Err(err(format!(
            "JVM glue cache {} is not a directory",
            root.display()
        )));
    }
    check_meta(root, &md, uid)
}

// ------------------------------------------------------------ verification --

/// Every regular file below `dir`, relative path -> SHA-256 (hex); every
/// entry is checked against the owner/mode policy and symlinks are refused.
fn scan(
    dir: &Path,
    rel: &Path,
    uid: u32,
    out: &mut BTreeMap<String, String>,
) -> Result<(), BridgeError> {
    let md = std::fs::symlink_metadata(dir)
        .map_err(|e| err(format!("cannot stat {}: {e}", dir.display())))?;
    if !md.is_dir() {
        return Err(err(format!("{} is not a directory", dir.display())));
    }
    check_meta(dir, &md, uid)?;
    let rd =
        std::fs::read_dir(dir).map_err(|e| err(format!("cannot read {}: {e}", dir.display())))?;
    for e in rd {
        let e = e.map_err(|e| err(format!("cannot read {}: {e}", dir.display())))?;
        let p = e.path();
        let r = rel.join(e.file_name());
        let md = std::fs::symlink_metadata(&p)
            .map_err(|e| err(format!("cannot stat {}: {e}", p.display())))?;
        if md.is_dir() {
            scan(&p, &r, uid, out)?;
        } else if md.is_file() {
            check_meta(&p, &md, uid)?;
            let bytes =
                std::fs::read(&p).map_err(|e| err(format!("cannot read {}: {e}", p.display())))?;
            let key = r
                .to_str()
                .ok_or_else(|| err(format!("non-UTF-8 path {}", p.display())))?
                .replace('\\', "/");
            if key.contains(char::is_whitespace) {
                return Err(err(format!("unexpected file name {}", p.display())));
            }
            out.insert(key, hex(&sha256(&bytes)));
        } else {
            return Err(err(format!("unexpected non-regular file {}", p.display())));
        }
    }
    Ok(())
}

fn manifest(entries: &BTreeMap<String, String>) -> String {
    let mut s = format!("{STAMP_HEADER}\n");
    for (k, v) in entries {
        s.push_str(&format!("{v} {k}\n"));
    }
    s
}

/// Check a published entry: layout (`STAMP` + `classes/` only), owner/mode of
/// everything, and the file set + hashes of `classes/` against `STAMP`.
pub(crate) fn verify(entry: &Path, uid: u32) -> Result<(), BridgeError> {
    let md = std::fs::symlink_metadata(entry)
        .map_err(|e| err(format!("cannot stat {}: {e}", entry.display())))?;
    if !md.is_dir() {
        return Err(err(format!("{} is not a directory", entry.display())));
    }
    check_meta(entry, &md, uid)?;
    let names: Vec<OsString> = std::fs::read_dir(entry)
        .map_err(|e| err(format!("cannot read {}: {e}", entry.display())))?
        .map(|e| e.map(|e| e.file_name()))
        .collect::<Result<_, _>>()
        .map_err(|e| err(format!("cannot read {}: {e}", entry.display())))?;
    if names.len() != 2 || !names.iter().all(|n| n == STAMP || n == CLASSES) {
        return Err(err(format!("unexpected layout in {}", entry.display())));
    }
    let sp = entry.join(STAMP);
    let smd = std::fs::symlink_metadata(&sp)
        .map_err(|e| err(format!("cannot stat {}: {e}", sp.display())))?;
    if !smd.is_file() {
        return Err(err(format!("{} is not a regular file", sp.display())));
    }
    check_meta(&sp, &smd, uid)?;
    let stamp = std::fs::read_to_string(&sp)
        .map_err(|e| err(format!("cannot read {}: {e}", sp.display())))?;
    let mut found = BTreeMap::new();
    scan(&entry.join(CLASSES), Path::new(""), uid, &mut found)?;
    if found.is_empty() || manifest(&found) != stamp {
        return Err(err(format!(
            "{}: class files do not match the recorded SHA-256 manifest",
            entry.display()
        )));
    }
    Ok(())
}

/// Remove group/other write from everything below `p` (javac honours the
/// umask, which may be 002).
#[cfg(unix)]
fn tighten(p: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let md = std::fs::symlink_metadata(p)?;
    if md.file_type().is_symlink() {
        return Ok(());
    }
    let mode = md.permissions().mode() & 0o7777 & !0o022;
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(mode))?;
    if md.is_dir() {
        for e in std::fs::read_dir(p)? {
            tighten(&e?.path())?;
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn tighten(_: &Path) -> std::io::Result<()> {
    Ok(())
}

pub(crate) fn unique(root: &Path, prefix: &str) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    root.join(format!(
        ".{prefix}-{}-{}-{t}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ))
}

/// Move `p` aside (atomically) and delete it.
fn discard(root: &Path, p: &Path) {
    let trash = unique(root, "trash");
    if std::fs::rename(p, &trash).is_ok() {
        let _ = std::fs::remove_dir_all(&trash);
    }
}

/// Return the verified `classes/` directory of entry `key` under `root`,
/// building it with `build` when missing or invalid.
///
/// `build(tmp)` gets a fresh private directory and must leave the class files
/// in `tmp/classes/` (anything else it creates in `tmp` is removed before
/// publication).
pub(crate) fn ensure_entry(
    root: &Path,
    key: &str,
    uid: u32,
    mut build: impl FnMut(&Path) -> Result<(), BridgeError>,
) -> Result<PathBuf, BridgeError> {
    ensure_root(root, uid)?;
    let entry = root.join(format!("glue-{key}"));
    let mut last = None;
    for _ in 0..4 {
        if std::fs::symlink_metadata(&entry).is_ok() {
            match verify(&entry, uid) {
                Ok(()) => return Ok(entry.join(CLASSES)),
                Err(e) => {
                    last = Some(e);
                    discard(root, &entry);
                    if std::fs::symlink_metadata(&entry).is_ok() {
                        // Could not move it aside (e.g. a foreign entry in a
                        // directory we cannot modify): give up loudly.
                        break;
                    }
                }
            }
        }
        let tmp = unique(root, "tmp");
        mkdir_private(&tmp).map_err(|e| err(format!("cannot create {}: {e}", tmp.display())))?;
        let r = (|| {
            mkdir_private(&tmp.join(CLASSES))
                .map_err(|e| err(format!("cannot create {}/{CLASSES}: {e}", tmp.display())))?;
            build(&tmp)?;
            for e in std::fs::read_dir(&tmp).map_err(|e| err(e.to_string()))? {
                let e = e.map_err(|e| err(e.to_string()))?;
                if e.file_name() != CLASSES {
                    let p = e.path();
                    let _ = std::fs::remove_dir_all(&p).or_else(|_| std::fs::remove_file(&p));
                }
            }
            tighten(&tmp).map_err(|e| err(format!("cannot chmod {}: {e}", tmp.display())))?;
            let mut files = BTreeMap::new();
            scan(&tmp.join(CLASSES), Path::new(""), uid, &mut files)?;
            if files.is_empty() {
                return Err(err("the glue build produced no class file".into()));
            }
            let sp = tmp.join(STAMP);
            std::fs::write(&sp, manifest(&files))
                .map_err(|e| err(format!("cannot write {}: {e}", sp.display())))?;
            tighten(&sp).map_err(|e| err(format!("cannot chmod {}: {e}", sp.display())))?;
            Ok(())
        })();
        if let Err(e) = r {
            let _ = std::fs::remove_dir_all(&tmp);
            return Err(e);
        }
        match std::fs::rename(&tmp, &entry) {
            Ok(()) => {
                verify(&entry, uid)?;
                return Ok(entry.join(CLASSES));
            }
            Err(e) => {
                // Lost a race with a concurrent writer (or the target is
                // stuck): drop our copy and re-verify the published one.
                let _ = std::fs::remove_dir_all(&tmp);
                last = Some(err(format!("cannot publish {}: {e}", entry.display())));
            }
        }
    }
    Err(last.unwrap_or_else(|| err(format!("cannot prepare {}", entry.display()))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    #[test]
    fn sha256_vectors() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            hex(&sha256(&vec![b'a'; 1_000_000])),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn base_dir_is_per_user_never_tmp() {
        let o = |s: &str| Some(OsString::from(s));
        assert_eq!(
            base_from(o("/c"), o("/x"), o("/h")).unwrap(),
            PathBuf::from("/c")
        );
        assert_eq!(
            base_from(None, o("/x"), o("/h")).unwrap(),
            PathBuf::from("/x/yanju-bridges")
        );
        assert_eq!(
            base_from(o("rel"), o("rel2"), o("/h")).unwrap(),
            PathBuf::from("/h/.cache/yanju-bridges")
        );
        assert!(base_from(None, None, None).is_err());
        assert!(base_from(None, o("x"), o("y")).is_err());
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "cpb-cache-test-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn fake_build(calls: &AtomicUsize) -> impl FnMut(&Path) -> Result<(), BridgeError> + '_ {
        move |tmp: &Path| {
            calls.fetch_add(1, Ordering::SeqCst);
            std::fs::create_dir_all(tmp.join("src")).unwrap();
            std::fs::write(tmp.join("src/G.java"), "src").unwrap();
            std::fs::create_dir_all(tmp.join("classes/cpbridges")).unwrap();
            std::fs::write(tmp.join("classes/cpbridges/G.class"), b"good").unwrap();
            Ok(())
        }
    }

    #[test]
    fn builds_once_then_reuses_and_rejects_tampering() {
        let root = scratch("tamper").join("cache");
        let uid = current_uid();
        let calls = AtomicUsize::new(0);
        let c = ensure_entry(&root, "k", uid, fake_build(&calls)).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(std::fs::read(c.join("cpbridges/G.class")).unwrap(), b"good");
        assert!(!c.parent().unwrap().join("src").exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let m = std::fs::metadata(&root).unwrap().permissions().mode();
            assert_eq!(m & 0o777, 0o700, "{m:o}");
        }
        // Cached: no rebuild.
        ensure_entry(&root, "k", uid, fake_build(&calls)).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Planted class content (wrong hash): rejected and rebuilt.
        std::fs::write(c.join("cpbridges/G.class"), b"evil").unwrap();
        assert!(verify(c.parent().unwrap(), uid).is_err());
        let c = ensure_entry(&root, "k", uid, fake_build(&calls)).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(std::fs::read(c.join("cpbridges/G.class")).unwrap(), b"good");

        // Extra planted class (not in the manifest): rejected and rebuilt.
        std::fs::write(c.join("cpbridges/MaxiCpGlue.class"), b"evil").unwrap();
        let c = ensure_entry(&root, "k", uid, fake_build(&calls)).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert!(!c.join("cpbridges/MaxiCpGlue.class").exists());

        // A pre-planted entry with a forged stamp but mismatching hashes.
        let planted = root.join("glue-p");
        std::fs::create_dir_all(planted.join("classes/cpbridges")).unwrap();
        std::fs::write(planted.join("classes/cpbridges/G.class"), b"evil").unwrap();
        std::fs::write(
            planted.join(STAMP),
            format!(
                "{STAMP_HEADER}\n{} cpbridges/G.class\n",
                hex(&sha256(b"good"))
            ),
        )
        .unwrap();
        let c = ensure_entry(&root, "p", uid, fake_build(&calls)).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        assert_eq!(std::fs::read(c.join("cpbridges/G.class")).unwrap(), b"good");

        // An entry without a STAMP manifest (bare class files) is rejected too.
        let legacy = root.join("glue-l");
        std::fs::create_dir_all(legacy.join("classes")).unwrap();
        std::fs::write(legacy.join("classes/X.class"), b"evil").unwrap();
        ensure_entry(&root, "l", uid, fake_build(&calls)).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 5);
        // No temporary / trash directories left behind.
        let leftovers: Vec<_> = std::fs::read_dir(&root)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.starts_with('.'))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        let _ = std::fs::remove_dir_all(root.parent().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn unsafe_permissions_and_foreign_owner_are_refused() {
        use std::os::unix::fs::PermissionsExt;
        let top = scratch("perm");
        let root = top.join("cache");
        let uid = current_uid();
        let calls = AtomicUsize::new(0);
        ensure_entry(&root, "k", uid, fake_build(&calls)).unwrap();

        // World-writable root: refused with a clear error, nothing rebuilt.
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o777)).unwrap();
        let e = ensure_entry(&root, "k", uid, fake_build(&calls)).unwrap_err();
        assert!(e.to_string().contains("world-writable"), "{e}");
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o1777)).unwrap();
        assert!(ensure_entry(&root, "k", uid, fake_build(&calls)).is_err());
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o770)).unwrap();
        assert!(ensure_entry(&root, "k", uid, fake_build(&calls)).is_err());
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // "Foreign" owner (checked against another uid): refused.
        let e = ensure_entry(&root, "k", uid.wrapping_add(1), fake_build(&calls)).unwrap_err();
        assert!(e.to_string().contains("owned by uid"), "{e}");

        // A group-writable file inside an entry: the entry is rebuilt.
        let c = ensure_entry(&root, "k", uid, fake_build(&calls)).unwrap();
        let f = c.join("cpbridges/G.class");
        std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o666)).unwrap();
        ensure_entry(&root, "k", uid, fake_build(&calls)).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let m = std::fs::metadata(&f).unwrap().permissions().mode();
        assert_eq!(m & 0o022, 0, "{m:o}");

        // A symlinked class file is refused (rebuilt).
        let c = ensure_entry(&root, "k", uid, fake_build(&calls)).unwrap();
        std::fs::write(top.join("elsewhere"), b"good").unwrap();
        std::fs::remove_file(c.join("cpbridges/G.class")).unwrap();
        std::os::unix::fs::symlink(top.join("elsewhere"), c.join("cpbridges/G.class")).unwrap();
        ensure_entry(&root, "k", uid, fake_build(&calls)).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        let _ = std::fs::remove_dir_all(&top);
    }

    #[test]
    fn concurrent_first_use_is_safe() {
        let top = scratch("race");
        let root = Arc::new(top.join("cache"));
        let calls = Arc::new(AtomicUsize::new(0));
        let hs: Vec<_> = (0..8)
            .map(|i| {
                let (root, calls) = (Arc::clone(&root), Arc::clone(&calls));
                std::thread::spawn(move || {
                    ensure_entry(&root, "k", current_uid(), |tmp: &Path| {
                        calls.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(20 + 5 * i));
                        std::fs::create_dir_all(tmp.join("classes/cpbridges")).unwrap();
                        std::fs::write(tmp.join("classes/cpbridges/G.class"), b"good").unwrap();
                        Ok(())
                    })
                })
            })
            .collect();
        let dirs: Vec<PathBuf> = hs.into_iter().map(|h| h.join().unwrap().unwrap()).collect();
        assert!(dirs.windows(2).all(|w| w[0] == w[1]));
        verify(dirs[0].parent().unwrap(), current_uid()).unwrap();
        assert!(calls.load(Ordering::SeqCst) >= 1);
        let leftovers: Vec<_> = std::fs::read_dir(&*root)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.starts_with('.'))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        let _ = std::fs::remove_dir_all(&top);
    }
}
