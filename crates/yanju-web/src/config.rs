// YAnJu CP Solver (Yet ANother JUstified) - yanju-web
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Command line, environment and temporary trace file of the server (see
//! the crate docs for the variables).

use crate::DEFAULT_TRACE_MAX_BYTES;
use std::net::SocketAddr;
use std::path::PathBuf;

const USAGE: &str = "usage: yanju-web [--port <N>]";

pub(crate) fn parse_addr_from(
    env_addr: Option<String>,
    args: impl IntoIterator<Item = String>,
) -> anyhow::Result<SocketAddr> {
    let mut addr: SocketAddr = env_addr
        .unwrap_or_else(|| "127.0.0.1:8080".into())
        .parse()?;
    let mut args = args.into_iter();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--port" => {
                let p = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--port needs a value\n{USAGE}"))?;
                addr.set_port(p.parse()?);
            }
            other => anyhow::bail!("unknown argument `{other}`\n{USAGE}"),
        }
    }
    anyhow::ensure!(addr.ip().is_loopback(), "yanju-web binds to loopback only");
    Ok(addr)
}

/// `CP_WEB_TRACE_MAX_BYTES`: unset -> default 1 GiB; anything but a positive integer is an error.
pub(crate) fn parse_trace_max_bytes(v: Result<String, std::env::VarError>) -> anyhow::Result<u64> {
    match v {
        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_TRACE_MAX_BYTES),
        Err(e) => anyhow::bail!("invalid CP_WEB_TRACE_MAX_BYTES: {e}"),
        Ok(s) => match s.trim().parse::<u64>() {
            Ok(n) if n > 0 => Ok(n),
            _ => anyhow::bail!("invalid CP_WEB_TRACE_MAX_BYTES {s:?}: need a positive integer"),
        },
    }
}

/// `CP_WEB_SNAPSHOT_MEM_BYTES` (positive, default
/// [`yanju_trace::DEFAULT_MAX_TOTAL_BYTES`]) and `CP_WEB_SNAPSHOT_SPILL_MAX_BYTES`
/// (non-negative, default [`yanju_trace::DEFAULT_MAX_SPILL_BYTES`], 0 = no spill).
/// Anything else is a startup error.
pub(crate) fn parse_snapshot_env(
    mem: Result<String, std::env::VarError>,
    spill: Result<String, std::env::VarError>,
) -> anyhow::Result<(usize, u64)> {
    let mem = match mem {
        Err(std::env::VarError::NotPresent) => yanju_trace::DEFAULT_MAX_TOTAL_BYTES,
        Err(e) => anyhow::bail!("invalid CP_WEB_SNAPSHOT_MEM_BYTES: {e}"),
        Ok(s) => match s.trim().parse::<usize>() {
            Ok(n) if n > 0 => n,
            _ => anyhow::bail!("invalid CP_WEB_SNAPSHOT_MEM_BYTES {s:?}: need a positive integer"),
        },
    };
    let spill = match spill {
        Err(std::env::VarError::NotPresent) => yanju_trace::DEFAULT_MAX_SPILL_BYTES,
        Err(e) => anyhow::bail!("invalid CP_WEB_SNAPSHOT_SPILL_MAX_BYTES: {e}"),
        Ok(s) => s.trim().parse::<u64>().map_err(|_| {
            anyhow::anyhow!(
                "invalid CP_WEB_SNAPSHOT_SPILL_MAX_BYTES {s:?}: need a non-negative integer (0 = no spill)"
            )
        })?,
    };
    Ok((mem, spill))
}

/// `CP_WEB_CATCHUP_MAX`: unset -> None; anything but a non-negative integer is an error.
pub(crate) fn parse_catchup_max(
    v: Result<String, std::env::VarError>,
) -> anyhow::Result<Option<usize>> {
    match v {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => anyhow::bail!("invalid CP_WEB_CATCHUP_MAX: {e}"),
        Ok(s) => s
            .trim()
            .parse()
            .map(Some)
            .map_err(|e| anyhow::anyhow!("invalid CP_WEB_CATCHUP_MAX {s:?}: {e}")),
    }
}

/// Removes the file at the path when dropped (best effort).
pub(crate) struct RemoveOnDrop(pub(crate) PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Create a fresh, private `.cptrace` file in `dir`: `create_new` (never
/// follows or reuses an existing path, so a planted symlink cannot redirect
/// it), mode 0600 on Unix, name `yanju-web-<pid>-<nanos>-<n>.cptrace`.
pub(crate) fn create_temp_trace_file(
    dir: &std::path::Path,
) -> anyhow::Result<(std::fs::File, PathBuf)> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let pid = std::process::id();
    for n in 0..16u32 {
        let path = dir.join(format!("yanju-web-{pid}-{nanos}-{n}.cptrace"));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&path) {
            Ok(f) => return Ok((f, path)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(anyhow::anyhow!(
                    "cannot create temporary trace file in {}: {e} \
                     (set CP_WEB_TRACE_FILE to a path, or to \"\" to disable)",
                    dir.display()
                ))
            }
        }
    }
    anyhow::bail!(
        "cannot create a unique temporary trace file in {}",
        dir.display()
    )
}
