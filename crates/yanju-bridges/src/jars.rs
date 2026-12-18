// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The solver jars of the JVM bridges, fetched from Maven Central when
//! `MAXICP_JAR` / `OSCAR_JAR` is not set (used by [`crate::jvm`]; compiled
//! for tests in every configuration so the checks run without a JDK).
//!
//! - **Versions are pinned**, each with the SHA-256 of the published jar
//!   (cross-checked against Maven Central's `.sha1` when pinned). A download
//!   whose hash differs is deleted and refused.
//! - **Location**: `jars/` under the private per-user cache of the glue
//!   classes (`glue_cache::default_base`: `$CP_BRIDGES_CACHE_DIR`, else
//!   `$XDG_CACHE_HOME/yanju-bridges`, else `~/.cache/yanju-bridges`), created with
//!   mode 0700 and owned by the user. A jar is downloaded into a temporary
//!   file there and renamed into place once its hash matches; later runs
//!   re-hash it when its size or modification time differs from the
//!   `.verified` stamp written next to it.
//! - **Download**: `curl` (present on macOS, Linux and Windows 10+), HTTPS
//!   only for `https://` mirrors. `CP_BRIDGES_MAVEN_URL` replaces the
//!   repository (default `https://repo1.maven.org/maven2`); the hashes still
//!   apply. `CP_BRIDGES_OFFLINE=1` disables downloads: the `*_JAR` variable
//!   must then be set.

use crate::error::BridgeError;
use crate::glue_cache::{self, hex, sha256};
use std::path::{Path, PathBuf};

/// One pinned Maven artifact.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Jar {
    /// Path under the repository root.
    pub path: &'static str,
    /// SHA-256 of the jar (hex).
    pub sha256: &'static str,
}

/// `org.maxicp:maxicp:1.0.0`.
pub(crate) const MAXICP: &[Jar] = &[Jar {
    path: "org/maxicp/maxicp/1.0.0/maxicp-1.0.0.jar",
    sha256: "76e76790a318bb869169b3a8dfc2fa38d93fe7c4a09d671fdfd1874ceb010671",
}];

/// `io.github.pschaus:oscar-cp_3:4.0.0` and the Scala 3 runtime it needs.
pub(crate) const OSCAR: &[Jar] = &[
    Jar {
        path: "io/github/pschaus/oscar-cp_3/4.0.0/oscar-cp_3-4.0.0.jar",
        sha256: "8c702ef8c5e231abb9b0792af6809f172644f2303f15f3a96ce1eeab2a11aa53",
    },
    Jar {
        path: "org/scala-lang/scala3-library_3/3.3.8/scala3-library_3-3.3.8.jar",
        sha256: "2c6eace9158df8ee4485a06128a479d968c1ebfc83ae9b1a394b58429f0d1492",
    },
    Jar {
        path: "org/scala-lang/scala-library/2.13.18/scala-library-2.13.18.jar",
        sha256: "4e85d96ff7bc7dc627985523c3541b9917aaa08e956391380c42db21a2c4e5a0",
    },
];

#[cfg_attr(not(feature = "jvm-bridge"), allow(dead_code))]
pub(crate) const DEFAULT_REPO: &str = "https://repo1.maven.org/maven2";

/// The pinned jars for a `*_JAR` variable name.
pub(crate) fn for_env(env: &str) -> Option<&'static [Jar]> {
    match env {
        "MAXICP_JAR" => Some(MAXICP),
        "OSCAR_JAR" => Some(OSCAR),
        _ => None,
    }
}

fn err(m: String) -> BridgeError {
    BridgeError::NotReady(m)
}

/// The class path of `jars` (in order), downloading what is missing into
/// `dir` from `repo`.
pub(crate) fn fetch(jars: &[Jar], dir: &Path, repo: &str) -> Result<Vec<PathBuf>, BridgeError> {
    glue_cache::ensure_root(dir, glue_cache::current_uid())?;
    jars.iter().map(|j| fetch_one(j, dir, repo)).collect()
}

/// [`fetch`] into the default cache, from `CP_BRIDGES_MAVEN_URL` or Maven
/// Central, unless `CP_BRIDGES_OFFLINE` is set. `env` names the variable to
/// set instead, for the error messages.
#[cfg_attr(not(feature = "jvm-bridge"), allow(dead_code))]
pub(crate) fn fetch_default(env: &str, jars: &[Jar]) -> Result<Vec<PathBuf>, BridgeError> {
    if std::env::var_os("CP_BRIDGES_OFFLINE").is_some_and(|v| !v.is_empty() && v != "0") {
        return Err(err(format!(
            "{env} env var not set and CP_BRIDGES_OFFLINE forbids downloading the solver jars"
        )));
    }
    let repo = std::env::var("CP_BRIDGES_MAVEN_URL")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| DEFAULT_REPO.into());
    let dir = glue_cache::default_base()?.join("jars");
    fetch(jars, &dir, &repo).map_err(|e| match e {
        BridgeError::NotReady(m) => err(format!("{env} env var not set, and {m}")),
        e => e,
    })
}

fn file_name(j: &Jar) -> &'static str {
    j.path.rsplit('/').next().unwrap_or(j.path)
}

/// `size mtime_ns` of `p`, the key of the `.verified` stamp.
fn signature(p: &Path) -> Option<String> {
    let md = std::fs::symlink_metadata(p).ok()?;
    if !md.is_file() {
        return None;
    }
    let t = md
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos();
    Some(format!("{} {t}", md.len()))
}

fn stamp_path(p: &Path) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(".verified");
    PathBuf::from(s)
}

fn hash_ok(p: &Path, want: &str) -> bool {
    std::fs::read(p).is_ok_and(|b| hex(&sha256(&b)) == want)
}

fn fetch_one(j: &Jar, dir: &Path, repo: &str) -> Result<PathBuf, BridgeError> {
    let dest = dir.join(file_name(j));
    let stamp = stamp_path(&dest);
    if let Some(sig) = signature(&dest) {
        let line = format!("{sig} {}", j.sha256);
        if std::fs::read_to_string(&stamp).is_ok_and(|s| s.trim() == line) {
            return Ok(dest);
        }
        if hash_ok(&dest, j.sha256) {
            let _ = std::fs::write(&stamp, line);
            return Ok(dest);
        }
        // Stale or corrupt: download again.
        let _ = std::fs::remove_file(&dest);
    }
    let url = format!("{}/{}", repo.trim_end_matches('/'), j.path);
    let tmp = glue_cache::unique(dir, "download");
    let mut cmd = std::process::Command::new("curl");
    cmd.args(["-fsSL", "--retry", "2", "-o"]).arg(&tmp);
    if url.starts_with("https://") {
        cmd.args(["--proto", "=https"]);
    }
    let out = cmd
        .arg(&url)
        .output()
        .map_err(|e| err(format!("cannot run curl to download {url}: {e}")))?;
    let fail = |m: String| {
        let _ = std::fs::remove_file(&tmp);
        Err(err(m))
    };
    if !out.status.success() {
        return fail(format!(
            "downloading {url} failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let bytes = match std::fs::read(&tmp) {
        Ok(b) => b,
        Err(e) => return fail(format!("cannot read the download of {url}: {e}")),
    };
    let got = hex(&sha256(&bytes));
    if got != j.sha256 {
        return fail(format!(
            "{url} has SHA-256 {got}, expected {}; refusing it",
            j.sha256
        ));
    }
    if let Err(e) = std::fs::rename(&tmp, &dest) {
        return fail(format!(
            "cannot move the download to {}: {e}",
            dest.display()
        ));
    }
    if let Some(sig) = signature(&dest) {
        let _ = std::fs::write(&stamp, format!("{sig} {}", j.sha256));
    }
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "yanju-bridges-jars-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A fake repository on disk served through `file://`.
    fn repo_with(path: &str, bytes: &[u8]) -> (PathBuf, String) {
        let root = tmpdir("repo");
        let f = root.join(path);
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(&f, bytes).unwrap();
        let url = format!("file://{}", root.display());
        (root, url)
    }

    fn curl_available() -> bool {
        std::process::Command::new("curl")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    }

    #[test]
    fn pinned_jars_are_well_formed() {
        for j in MAXICP.iter().chain(OSCAR) {
            assert_eq!(j.sha256.len(), 64);
            assert!(j.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(file_name(j).ends_with(".jar"));
        }
        assert!(for_env("MAXICP_JAR").is_some() && for_env("OSCAR_JAR").is_some());
        assert!(for_env("OTHER_JAR").is_none());
    }

    #[test]
    fn download_is_hash_checked_and_cached() {
        if !curl_available() {
            return;
        }
        let body = b"not really a jar";
        let jar = Jar {
            path: "g/a/1/a-1.jar",
            sha256: Box::leak(hex(&sha256(body)).into_boxed_str()),
        };
        let (root, url) = repo_with(jar.path, body);
        let cache = tmpdir("cache").join("jars");
        let got = fetch(&[jar], &cache, &url).unwrap();
        assert_eq!(std::fs::read(&got[0]).unwrap(), body);
        // Cached: works with the repository gone.
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(fetch(&[jar], &cache, &url).unwrap(), got);
        // A tampered cached jar is detected and fetched again (here: fails,
        // the repository is gone).
        std::fs::write(&got[0], b"tampered, longer than before").unwrap();
        assert!(fetch(&[jar], &cache, &url).is_err());
        assert!(!got[0].exists());
    }

    #[test]
    fn wrong_hash_is_refused_and_removed() {
        if !curl_available() {
            return;
        }
        let jar = Jar {
            path: "g/b/1/b-1.jar",
            sha256: "0000000000000000000000000000000000000000000000000000000000000000",
        };
        let (_root, url) = repo_with(jar.path, b"payload");
        let cache = tmpdir("cache").join("jars");
        let e = fetch(&[jar], &cache, &url).unwrap_err();
        assert!(e.to_string().contains("refusing"), "{e}");
        let left: Vec<_> = std::fs::read_dir(&cache).unwrap().collect();
        assert!(left.is_empty(), "download not cleaned up: {left:?}");
    }

    #[test]
    fn missing_artifact_is_not_ready() {
        if !curl_available() {
            return;
        }
        let jar = Jar {
            path: "g/c/1/c-1.jar",
            sha256: MAXICP[0].sha256,
        };
        let (_root, url) = repo_with("other/file.jar", b"x");
        let cache = tmpdir("cache").join("jars");
        assert!(matches!(
            fetch(&[jar], &cache, &url),
            Err(BridgeError::NotReady(_))
        ));
    }
}
