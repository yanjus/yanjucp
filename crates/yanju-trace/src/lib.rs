// YAnJu CP Solver (Yet ANother JUstified) - yanju-trace
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! yanju-trace: tracing, ring buffer, `.cptrace` files, snapshots and replay.
//! See specs.md § Feature 6 — Tracing system.

pub mod events;
pub mod observer;
mod pio;
pub mod snapshot;

pub use events::{PropagResultTag, TraceEvent};
pub use observer::{TraceObserver, DEFAULT_FLUSH_EVERY};
pub use snapshot::{
    Snapshot, SnapshotBuffer, SnapshotError, SnapshotInfo, SnapshotOom, SnapshotStore, SpillConfig,
    SpillStatus, DEFAULT_MAX_SPILL_BYTES, DEFAULT_MAX_TOTAL_BYTES,
};

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Write};
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tokio::sync::broadcast;
use yanju_core::variables::VarId;

/// Capacity of the broadcast channel for streaming events to WebSocket clients.
const BROADCAST_CAPACITY: usize = 256;

/// Magic of a legacy (v1) `.cptrace` file: magic, then unframed bincode records.
const CPTRACE_MAGIC_V1: &[u8; 8] = b"CPTRACE1";

/// Magic of a v2 `.cptrace` file. Each record is framed:
/// `len: u32 LE | hcrc: u32 LE | payload (len bytes of bincode) | pcrc: u32 LE`
/// with `hcrc = crc32(len bytes)` and `pcrc = crc32(payload)` (IEEE CRC-32).
/// The header check makes a garbage length mid-file distinguishable from a
/// truncated tail (whose header is intact).
const CPTRACE_MAGIC: &[u8; 8] = b"CPTRACE2";

/// IEEE CRC-32 (reflected, poly 0xEDB88320), bitwise: no table, no dependency.
fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
        }
    }
    !c
}

/// Size of a v2 record header: `len` and its checksum.
const RECORD_HEADER_BYTES: usize = 8;

/// Encode one v2 record (see [`CPTRACE_MAGIC`]) into `out`, replacing its
/// contents (its capacity is reused, so a long-lived buffer makes framing
/// allocation-free). `false`, with `out` unspecified, if the event cannot be
/// encoded or exceeds `MAX_RECORD_BYTES` (such a record could never be read
/// back).
fn frame_record_into(event: &TraceEvent, out: &mut Vec<u8>) -> bool {
    out.clear();
    out.resize(RECORD_HEADER_BYTES, 0);
    if bincode::serialize_into(&mut *out, event).is_err() {
        return false;
    }
    let n = out.len() - RECORD_HEADER_BYTES;
    if n as u64 > MAX_RECORD_BYTES {
        return false;
    }
    let len = (n as u32).to_le_bytes();
    let pcrc = crc32(&out[RECORD_HEADER_BYTES..]);
    out[..4].copy_from_slice(&len);
    out[4..RECORD_HEADER_BYTES].copy_from_slice(&crc32(&len).to_le_bytes());
    out.extend_from_slice(&pcrc.to_le_bytes());
    true
}

/// [`frame_record_into`] into a fresh buffer.
#[cfg(test)]
fn frame_record(event: &TraceEvent) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    frame_record_into(event, &mut out).then_some(out)
}

/// Errors reading/writing `.cptrace` files.
#[derive(Debug, thiserror::Error)]
pub enum TraceError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("not a .cptrace file (bad magic header)")]
    BadMagic,
    #[error("corrupt record: {0}")]
    Corrupt(String),
}

/// Errors raised by replay.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ReplayError {
    #[error("snapshot {0} not found (evicted or never taken)")]
    SnapshotNotFound(u64),
    #[error("replay state mismatch: {0}")]
    StateMismatch(String),
    #[error("snapshot {id} could not be read back from the spill file: {reason}")]
    SnapshotUnreadable { id: u64, reason: String },
}

/// Minimal replayable solver state reconstructed from trace events.
/// Snapshots store its bincode encoding (see [`ReplayState::to_bytes`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayState {
    pub depth: u32,
    pub step: u64,
    pub assigned: HashMap<VarId, i64>,
    /// Search depth at which each assignment was made (`0` = root, never
    /// undone). Encoded by [`ReplayState::to_bytes`] as an optional trailer
    /// after the legacy fields, and skipped by plain serde, so legacy
    /// payloads without the trailer still decode (with this map empty).
    /// Use [`ReplayState::assign`] to keep it in sync with `assigned`.
    #[serde(skip)]
    pub assigned_depth: HashMap<VarId, u32>,
}

/// Wire-identical to the legacy `ReplayState` (a bincode map is a length +
/// pairs) but with the pairs sorted, so encoding is deterministic.
#[derive(Serialize)]
struct SortedState {
    depth: u32,
    step: u64,
    assigned: Vec<(VarId, i64)>,
}

/// Legacy payload prefix, decoded before the optional depth trailer.
#[derive(Deserialize)]
struct LegacyState {
    depth: u32,
    step: u64,
    assigned: HashMap<VarId, i64>,
}

fn bincode_opts() -> impl bincode::Options {
    use bincode::Options;
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .allow_trailing_bytes()
}

impl ReplayState {
    /// Assign `var = value` at the current `depth`, recording that depth so a
    /// replay from a snapshot of this state can undo it on backtracking.
    pub fn assign(&mut self, var: VarId, value: i64) {
        self.assigned.insert(var, value);
        self.assigned_depth.insert(var, self.depth);
    }

    /// True iff every assignment has a known depth `<= depth` (vacuously for
    /// a state without assignments): replay can then undo them on pops.
    pub fn has_depths(&self) -> bool {
        self.assigned
            .keys()
            .all(|v| self.assigned_depth.get(v).is_some_and(|d| *d <= self.depth))
    }

    /// Deterministic encoding: legacy fields (assignments sorted by variable
    /// id), followed, only when depths are recorded, by the trailer
    /// `Vec<(VarId, u32)>` sorted by variable id. A state without depths
    /// encodes byte-identically to the legacy format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut assigned: Vec<_> = self.assigned.iter().map(|(k, v)| (*k, *v)).collect();
        assigned.sort_by_key(|(k, _)| k.0);
        let mut out = bincode::serialize(&SortedState {
            depth: self.depth,
            step: self.step,
            assigned,
        })
        .expect("ReplayState serializes");
        if !self.assigned_depth.is_empty() {
            let mut depths: Vec<_> = self.assigned_depth.iter().map(|(k, v)| (*k, *v)).collect();
            depths.sort_by_key(|(k, _)| k.0);
            out.extend(bincode::serialize(&depths).expect("depths serialize"));
        }
        out
    }

    /// Decode a snapshot payload, legacy (no depths) or with the depth
    /// trailer; any other trailing bytes are rejected, and a trailer must
    /// cover exactly the assigned variables at depths `<= depth`.
    pub fn from_bytes(b: &[u8]) -> Result<Self, ReplayError> {
        use bincode::Options;
        let bad =
            |e: &dyn std::fmt::Display| ReplayError::StateMismatch(format!("bad snapshot: {e}"));
        let opts = || {
            bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .allow_trailing_bytes()
                .with_limit(b.len() as u64)
        };
        let mut r = b;
        let legacy: LegacyState = opts().deserialize_from(&mut r).map_err(|e| bad(&e))?;
        let mut st = ReplayState {
            depth: legacy.depth,
            step: legacy.step,
            assigned: legacy.assigned,
            assigned_depth: HashMap::new(),
        };
        if !r.is_empty() {
            let depths: Vec<(VarId, u32)> = opts().deserialize_from(&mut r).map_err(|e| bad(&e))?;
            if !r.is_empty() {
                return Err(bad(&"trailing bytes"));
            }
            st.assigned_depth = depths.into_iter().collect();
            if st.assigned_depth.len() != st.assigned.len() || !st.has_depths() {
                return Err(bad(&"depth trailer inconsistent with assignments"));
            }
        }
        Ok(st)
    }
}

/// Applies events to a [`ReplayState`], checking consistency and undoing
/// assignments on `SearchPop`.
///
/// If every assignment of the starting state carries its depth
/// ([`ReplayState::has_depths`]), pops undo those too and the cursor may
/// backtrack all the way to the root. Otherwise (legacy payload) starting
/// assignments cannot be undone, so a pop above the starting depth is
/// rejected with `StateMismatch`.
#[derive(Debug, Clone)]
pub struct ReplayCursor {
    pub state: ReplayState,
    /// `undo[d-1]` = variables assigned at depth `d`.
    undo: Vec<Vec<VarId>>,
    last_step: Option<u64>,
    /// Depth of the starting state; popping above it is rejected unless
    /// `depth_aware` (starting assignments would be wrongly kept).
    start_depth: u32,
    depth_aware: bool,
    /// State at construction (normalised): what `SearchStarted` resets to.
    initial: ReplayState,
}

/// `undo[d-1]` = variables assigned at depth `d` of `state` (empty lists when
/// the state carries no depths).
fn build_undo(state: &ReplayState, depth_aware: bool) -> Vec<Vec<VarId>> {
    let mut undo = vec![Vec::new(); state.depth as usize];
    if depth_aware {
        let mut by_depth: Vec<_> = state.assigned_depth.iter().map(|(v, d)| (*d, *v)).collect();
        by_depth.sort_by_key(|(d, v)| (*d, v.0));
        for (d, v) in by_depth {
            if d > 0 {
                undo[d as usize - 1].push(v);
            }
        }
    }
    undo
}

impl ReplayCursor {
    pub fn new(mut state: ReplayState) -> Self {
        let depth_aware = state.has_depths();
        if !depth_aware {
            state.assigned_depth.clear(); // partial/unusable: never trust half
        }
        let undo = build_undo(&state, depth_aware);
        Self {
            start_depth: state.depth,
            initial: state.clone(),
            state,
            undo,
            last_step: None,
            depth_aware,
        }
    }

    /// Whether pops can undo the starting state's assignments.
    pub fn is_depth_aware(&self) -> bool {
        self.depth_aware
    }

    /// Apply one event, checking it is consistent with the current state.
    pub fn apply(&mut self, ev: &TraceEvent) -> Result<(), ReplayError> {
        let mismatch = |m: String| Err(ReplayError::StateMismatch(m));
        let fixed = |st: &ReplayState, v: &VarId| st.assigned.get(v).copied();
        if let Some(l) = self.last_step.filter(|l| ev.step() <= *l) {
            return mismatch(format!("non-monotone step {} after {l}", ev.step()));
        }
        let st = &mut self.state;
        match ev {
            TraceEvent::SearchPushRemove { depth, .. } => {
                // Removing a value never contradicts the replayed state: if the
                // variable is fixed to it, the node simply fails.
                if *depth != st.depth + 1 {
                    return mismatch(format!("push to depth {depth} from depth {}", st.depth));
                }
                st.depth = *depth;
                self.undo.push(Vec::new());
            }
            TraceEvent::SearchPush {
                depth,
                decision_var,
                decision_value,
                ..
            } => {
                if *depth != st.depth + 1 {
                    return mismatch(format!("push to depth {depth} from depth {}", st.depth));
                }
                if let Some(old) = fixed(st, decision_var).filter(|o| o != decision_value) {
                    return mismatch(format!(
                        "decision {decision_var:?}={decision_value} but var is fixed to {old}"
                    ));
                }
                st.depth = *depth;
                self.undo.push(Vec::new());
            }
            TraceEvent::SearchPop { depth, .. } => {
                if st.depth == 0 || *depth != st.depth {
                    return mismatch(format!(
                        "pop at depth {depth} but state depth is {}",
                        st.depth
                    ));
                }
                if !self.depth_aware && st.depth <= self.start_depth {
                    return mismatch(format!(
                        "pop at depth {depth} leaves the starting state (depth {})",
                        self.start_depth
                    ));
                }
                st.depth -= 1;
                for v in self.undo.pop().unwrap_or_default() {
                    st.assigned.remove(&v);
                    st.assigned_depth.remove(&v);
                }
            }
            TraceEvent::SearchStarted { .. } => {
                // A new search call begins at the root: the previous call may
                // have ended at depth > 0 and its root assignments are not
                // undone. Back to the state the cursor was created with.
                *st = self.initial.clone();
                self.undo = build_undo(&self.initial, self.depth_aware);
            }
            TraceEvent::VarAssigned { var, value, .. } => match fixed(st, var) {
                Some(old) if old != *value => {
                    return mismatch(format!(
                        "{var:?} already fixed to {old}, event assigns {value}"
                    ));
                }
                Some(_) => {}
                None => {
                    st.assigned.insert(*var, *value);
                    if self.depth_aware {
                        st.assigned_depth.insert(*var, st.depth);
                    }
                    if let Some(top) = self.undo.last_mut() {
                        top.push(*var);
                    }
                }
            },
            TraceEvent::DomainPruned { var, value, .. } if fixed(st, var) == Some(*value) => {
                return mismatch(format!("{var:?} fixed to {value} but value pruned"));
            }
            TraceEvent::MinUpdated { var, new_min, .. }
                if fixed(st, var).is_some_and(|v| v < *new_min) =>
            {
                return mismatch(format!("{var:?} fixed below new min {new_min}"));
            }
            TraceEvent::MaxUpdated { var, new_max, .. }
                if fixed(st, var).is_some_and(|v| v > *new_max) =>
            {
                return mismatch(format!("{var:?} fixed above new max {new_max}"));
            }
            _ => {}
        }
        st.step = ev.step();
        self.last_step = Some(ev.step());
        Ok(())
    }
}

/// Builder: `replay_from(&store, id).with_var_fixed(x, 3).from_depth(5)`.
///
/// Where replay stops: if the snapshot payload carries per-assignment depths
/// ([`ReplayState::has_depths`]) the default is to replay *all* events after
/// the snapshot, backtracking above the snapshot's depth as needed;
/// `from_depth(d)` then stops when a pop would leave depth `d`. For legacy
/// payloads without depths replay never leaves the snapshot's subtree
/// (its assignments cannot be undone): default and `from_depth(d)` both stop
/// when a pop would leave `max(d, snapshot depth)`.
pub struct Replay {
    state: ReplayState,
    /// `Some(d)`: stop when a pop would leave depth `d`.
    from_depth: Option<u32>,
    snapshot_step: u64,
    error: Option<ReplayError>,
}

/// Start a replay from stored snapshot `snapshot_id`.
pub fn replay_from(store: &SnapshotStore, snapshot_id: u64) -> Replay {
    match store.try_get(snapshot_id) {
        Err(e) => Replay::failed(ReplayError::SnapshotUnreadable {
            id: snapshot_id,
            reason: e.to_string(),
        }),
        Ok(None) => Replay::failed(ReplayError::SnapshotNotFound(snapshot_id)),
        Ok(Some(s)) => match ReplayState::from_bytes(&s.data) {
            Ok(mut st) => {
                if st.depth != s.depth {
                    return Replay::failed(ReplayError::StateMismatch(format!(
                        "snapshot depth {} differs from payload depth {}",
                        s.depth, st.depth
                    )));
                }
                st.step = s.step;
                Replay {
                    from_depth: None,
                    snapshot_step: s.step,
                    state: st,
                    error: None,
                }
            }
            Err(e) => Replay::failed(e),
        },
    }
}

impl Replay {
    fn failed(e: ReplayError) -> Self {
        Replay {
            state: ReplayState::default(),
            from_depth: None,
            snapshot_step: 0,
            error: Some(e),
        }
    }

    /// Force `var = value` in the replayed state (at depth 0: never undone);
    /// conflicts with the snapshot (or later events) yield
    /// `ReplayError::StateMismatch`.
    pub fn with_var_fixed(mut self, var: VarId, value: i64) -> Self {
        if self.error.is_none() {
            match self.state.assigned.get(&var) {
                Some(old) if *old != value => {
                    self.error = Some(ReplayError::StateMismatch(format!(
                        "{var:?} is {old} in snapshot, cannot fix to {value}"
                    )))
                }
                _ => {
                    if self.state.has_depths() {
                        self.state.assigned_depth.entry(var).or_insert(0);
                    }
                    self.state.assigned.insert(var, value);
                }
            }
        }
        self
    }

    /// Replay only the part of the tree at depth >= `depth`: events are
    /// applied until a pop would leave that depth. `depth` must not exceed
    /// the snapshot's depth. For snapshots without per-assignment depths a
    /// shallower `depth` behaves like the default (stop when the snapshot's
    /// subtree is left); with depths it is honoured.
    pub fn from_depth(mut self, depth: u32) -> Self {
        if self.error.is_none() && depth > self.state.depth {
            self.error = Some(ReplayError::StateMismatch(format!(
                "from_depth({depth}) deeper than snapshot depth {}",
                self.state.depth
            )));
        }
        self.from_depth = Some(depth);
        self
    }

    /// Run over `events` (events with step <= the snapshot's are skipped) and
    /// return the final state.
    pub fn run(self, events: &[TraceEvent]) -> Result<ReplayState, ReplayError> {
        if let Some(e) = self.error {
            return Err(e);
        }
        let mut cur = ReplayCursor::new(self.state);
        let min_depth = match (cur.is_depth_aware(), self.from_depth) {
            (true, d) => d.unwrap_or(0),
            (false, d) => d.unwrap_or(0).max(cur.state.depth),
        };
        for ev in events.iter().filter(|e| e.step() > self.snapshot_step) {
            // A snapshot belongs to one search call: stop where it ends.
            if matches!(
                ev,
                TraceEvent::SearchEnded { .. } | TraceEvent::SearchStarted { .. }
            ) {
                break;
            }
            if let TraceEvent::SearchPop { depth, .. } = ev {
                if *depth == min_depth && min_depth > 0 {
                    break;
                }
            }
            cur.apply(ev)?;
        }
        Ok(cur.state)
    }
}

/// Records between two entries of the tracer's file index.
const FILE_INDEX_EVERY: u64 = 4096;

/// Upper bound on the encoded size of one record; larger claimed lengths are
/// treated as corruption (prevents huge allocations from crafted files).
const MAX_RECORD_BYTES: u64 = 16 * 1024 * 1024;

/// Stream the events of a `.cptrace` file through `f`. EOF inside the last
/// record (writer crashed mid-write) ends the stream cleanly. In v2 files
/// every record is length-framed and checksummed, so garbage anywhere but a
/// truncated tail is `Corrupt`; in legacy v1 files (unframed) a garbage
/// length mid-file whose claimed size is within `MAX_RECORD_BYTES` is
/// indistinguishable from a truncated tail, anything else undecodable is
/// `Corrupt`.
fn scan_cptrace(path: impl AsRef<Path>, mut f: impl FnMut(TraceEvent)) -> Result<(), TraceError> {
    scan_cptrace_until(path, |e| {
        f(e);
        ControlFlow::Continue(())
    })
}

/// Read up to `buf.len()` bytes; returns how many were read (< len only at EOF).
fn read_full(r: &mut impl io::Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

/// Stream the events of a `.cptrace` file through `f` without collecting
/// them (constant memory, records bounded by `MAX_RECORD_BYTES`); `f`
/// returns `ControlFlow::Break` to stop early. Reads v1 and v2 files; same
/// truncation / corruption rules as [`read_cptrace`].
pub fn scan_cptrace_until(
    path: impl AsRef<Path>,
    mut f: impl FnMut(TraceEvent) -> ControlFlow<()>,
) -> Result<(), TraceError> {
    use bincode::Options;
    use std::io::Read;
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).map_err(|_| TraceError::BadMagic)?;
    if &magic == CPTRACE_MAGIC {
        return scan_v2_records(&mut r, f);
    }
    if &magic != CPTRACE_MAGIC_V1 {
        return Err(TraceError::BadMagic);
    }
    loop {
        let opts = bincode_opts().with_limit(MAX_RECORD_BYTES);
        match opts.deserialize_from::<_, TraceEvent>(&mut r) {
            Ok(ev) => {
                if f(ev).is_break() {
                    return Ok(());
                }
            }
            Err(e) => match *e {
                bincode::ErrorKind::Io(ref io) if io.kind() == io::ErrorKind::UnexpectedEof => {
                    return Ok(())
                }
                other => return Err(TraceError::Corrupt(other.to_string())),
            },
        }
    }
}

/// The record loop of a v2 `.cptrace` stream, from a record boundary.
fn scan_v2_records(
    r: &mut impl io::Read,
    mut f: impl FnMut(TraceEvent) -> ControlFlow<()>,
) -> Result<(), TraceError> {
    use bincode::Options;
    use std::io::Read;
    let corrupt = |m: &str| TraceError::Corrupt(m.to_string());
    let mut payload = Vec::new();
    loop {
        let mut hdr = [0u8; 8];
        if read_full(r, &mut hdr)? < 8 {
            return Ok(()); // clean EOF or torn header
        }
        let len_bytes = [hdr[0], hdr[1], hdr[2], hdr[3]];
        if u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) != crc32(&len_bytes) {
            return Err(corrupt("record header checksum mismatch"));
        }
        let len = u64::from(u32::from_le_bytes(len_bytes));
        if len > MAX_RECORD_BYTES {
            return Err(corrupt("record length exceeds limit"));
        }
        payload.clear();
        (&mut *r).take(len).read_to_end(&mut payload)?;
        let mut crc = [0u8; 4];
        if (payload.len() as u64) < len || read_full(r, &mut crc)? < 4 {
            return Ok(()); // truncated final record
        }
        if u32::from_le_bytes(crc) != crc32(&payload) {
            return Err(corrupt("record checksum mismatch"));
        }
        let ev = bincode_opts()
            .reject_trailing_bytes()
            .with_limit(len)
            .deserialize::<TraceEvent>(&payload)
            .map_err(|e| TraceError::Corrupt(format!("undecodable record: {e}")))?;
        if f(ev).is_break() {
            return Ok(());
        }
    }
}

/// Stream the events of a v2 `.cptrace` file held open as `file`, starting
/// at byte `offset`, which must be 0 (whole file, header checked) or a record
/// boundary such as one returned by [`Tracer::file_offset_at_or_before`].
/// Positional reads: `file` may be shared by concurrent scanners, and the
/// path may already be unlinked. Same corruption rules as
/// [`scan_cptrace_until`]; legacy v1 files are not supported here.
pub fn scan_cptrace_file_from(
    file: &File,
    offset: u64,
    f: impl FnMut(TraceEvent) -> ControlFlow<()>,
) -> Result<(), TraceError> {
    use std::io::Read;
    let mut r = BufReader::new(pio::PosReader { file, pos: offset });
    if offset == 0 {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|_| TraceError::BadMagic)?;
        if &magic != CPTRACE_MAGIC {
            return Err(TraceError::BadMagic);
        }
    }
    scan_v2_records(&mut r, f)
}

/// Read every complete event of a `.cptrace` file. A truncated trailing
/// record (writer crashed mid-write) is ignored.
pub fn read_cptrace(path: impl AsRef<Path>) -> Result<Vec<TraceEvent>, TraceError> {
    let mut out = Vec::new();
    scan_cptrace(path, |e| out.push(e))?;
    Ok(out)
}

/// Events from a `.cptrace` file with `step >= from_step`: what a client
/// that reconnected after missing events needs to catch up. Streams the file;
/// only matching events are kept in memory.
pub fn read_cptrace_since(
    path: impl AsRef<Path>,
    from_step: u64,
) -> Result<Vec<TraceEvent>, TraceError> {
    let mut out = Vec::new();
    scan_cptrace(path, |e| {
        if e.step() >= from_step {
            out.push(e)
        }
    })?;
    Ok(out)
}

/// The global tracer: collects events, stores them in a ring buffer,
/// broadcasts each event to subscribed WebSocket clients and (optionally)
/// appends them to a `.cptrace` file so nothing is lost while no client is
/// connected.
/// The file sink is buffered: flushed on `SolutionFound`, snapshot events,
/// `flush()` and drop, not after every event.
pub struct Tracer {
    buffer: SnapshotBuffer,
    snapshots: SnapshotStore,
    sender: broadcast::Sender<TraceEvent>,
    sink: Option<BufWriter<File>>,
    /// Reused buffer of the record being framed for the sink.
    scratch: Vec<u8>,
    /// Bytes written to the sink so far (header included).
    file_bytes: u64,
    max_file_bytes: Option<u64>,
    /// Step of the first event not written because of the cap.
    file_full_at: Option<u64>,
    /// Step of the first event missing from the file for any reason (cap or
    /// write failure): resync can never supply steps from here on.
    file_missing_from: Option<u64>,
    /// `(step, offset)` of every `FILE_INDEX_EVERY`-th record written, so a
    /// reader can seek close to a step instead of scanning from the start.
    file_index: Vec<(u64, u64)>,
    /// Records written to the file.
    file_records: u64,
    step: u64,
    enabled: bool,
    max_snapshot_bytes: Option<usize>,
}

impl Tracer {
    /// Create a new tracer (default ring buffer capacity: 1000).
    pub fn new() -> Self {
        let (sender, _) = broadcast::channel(BROADCAST_CAPACITY);
        Self {
            buffer: SnapshotBuffer::new(),
            snapshots: {
                let mut st = SnapshotStore::new();
                st.set_spill(Some(SpillConfig::temp()));
                st
            },
            sender,
            sink: None,
            scratch: Vec::new(),
            file_bytes: 0,
            max_file_bytes: None,
            file_full_at: None,
            file_missing_from: None,
            file_index: Vec::new(),
            file_records: 0,
            step: 0,
            enabled: true,
            max_snapshot_bytes: None,
        }
    }

    /// Create a tracer that also appends every event to a new `.cptrace` file.
    pub fn with_file(path: impl AsRef<Path>) -> Result<Self, TraceError> {
        let f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        Self::with_open_file(f)
    }

    /// Like [`Tracer::with_file`], on a file the caller already opened (for
    /// example with `create_new` and restricted permissions). The file must be
    /// empty and positioned at its start; the `.cptrace` header is written
    /// first.
    pub fn with_open_file(mut f: File) -> Result<Self, TraceError> {
        debug_assert_eq!(
            f.metadata().map(|m| m.len()).unwrap_or(0),
            0,
            "file must be empty"
        );
        f.write_all(CPTRACE_MAGIC)?;
        let mut t = Self::new();
        t.sink = Some(BufWriter::new(f));
        t.file_bytes = CPTRACE_MAGIC.len() as u64;
        Ok(t)
    }

    /// Replace the broadcast channel with one of `capacity` (min 1, default
    /// 256) events per subscriber; existing subscribers are disconnected, so
    /// call this before [`Tracer::subscribe`].
    pub fn set_broadcast_capacity(&mut self, capacity: usize) {
        self.sender = broadcast::channel(capacity.max(1)).0;
    }

    /// Refuse snapshots larger than `bytes` (treated as an allocation failure:
    /// skipped and reported via `TraceEvent::SnapshotSkipped`).
    pub fn set_max_snapshot_bytes(&mut self, bytes: Option<usize>) {
        self.max_snapshot_bytes = bytes;
    }

    /// Create a subscriber that receives all future events broadcast by this tracer.
    pub fn subscribe(&self) -> broadcast::Receiver<TraceEvent> {
        self.sender.subscribe()
    }

    /// Record an event: stamps the step, pushes to the ring buffer, appends to
    /// the file sink and broadcasts. Does nothing when tracing is disabled.
    pub fn record(&mut self, mut event: TraceEvent) {
        if !self.enabled {
            return;
        }
        event.set_step(self.step);
        self.step += 1;
        if let Some(f) = self.sink.as_mut() {
            let framed = frame_record_into(&event, &mut self.scratch);
            let len = if framed { self.scratch.len() as u64 } else { 0 };
            if self
                .max_file_bytes
                .is_some_and(|m| self.file_bytes + len > m)
            {
                // Cap reached: keep a valid prefix and stop writing for good.
                let _ = f.flush();
                self.file_full_at = Some(event.step());
                self.file_missing_from = Some(event.step());
                self.sink = None;
            } else {
                let mut ok = if framed {
                    if self.file_records % FILE_INDEX_EVERY == 0 {
                        self.file_index.push((event.step(), self.file_bytes));
                    }
                    self.file_records += 1;
                    self.file_bytes += len;
                    f.write_all(&self.scratch).is_ok()
                } else {
                    true // oversized record: not representable on disk, skipped
                };
                if ok
                    && matches!(
                        event,
                        TraceEvent::SolutionFound { .. }
                            | TraceEvent::SnapshotTaken { .. }
                            | TraceEvent::SnapshotSkipped { .. }
                    )
                {
                    ok = f.flush().is_ok();
                }
                if !ok {
                    // Disk failure: stop writing, keep tracing in memory. This
                    // event may be partly on disk; readers stop before it.
                    self.sink = None;
                    self.file_missing_from = Some(event.step());
                }
            }
        }
        self.buffer.push(event.clone());
        let _ = self.sender.send(event); // no receivers is fine
    }

    /// Cap the `.cptrace` file at `bytes` (header and v2 framing included).
    /// The first event that would exceed it is not written, nor any later one:
    /// the file stays a valid prefix, while the ring buffer and broadcast go on.
    pub fn set_max_file_bytes(&mut self, bytes: Option<u64>) {
        self.max_file_bytes = bytes;
    }

    /// Bytes written to the `.cptrace` file so far (0 without a file sink).
    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    /// True once the file cap stopped the file sink.
    pub fn file_full(&self) -> bool {
        self.file_full_at.is_some()
    }

    /// Step of the first event left out of the file by the cap, if any.
    pub fn file_full_at(&self) -> Option<u64> {
        self.file_full_at
    }

    /// Step of the first event missing from the file (cap reached or write
    /// failure), if any: the file can supply only earlier steps.
    pub fn file_missing_from(&self) -> Option<u64> {
        self.file_missing_from
    }

    /// Byte offset of a record boundary at or before the record of `step`
    /// (0 = from the header when no indexed record precedes it), for
    /// [`scan_cptrace_file_from`]. One index entry per 4096 records.
    pub fn file_offset_at_or_before(&self, step: u64) -> u64 {
        let i = self.file_index.partition_point(|&(s, _)| s <= step);
        if i == 0 {
            0
        } else {
            self.file_index[i - 1].1
        }
    }

    /// Flush the buffered `.cptrace` sink (no-op without a file sink).
    pub fn flush(&mut self) -> io::Result<()> {
        match self.sink.as_mut() {
            Some(f) => f.flush(),
            None => Ok(()),
        }
    }

    /// Snapshot a [`ReplayState`] (depth taken from `state.depth`, assignment
    /// depths included). Same semantics as [`Tracer::take_snapshot`].
    pub fn take_replay_snapshot(&mut self, state: &ReplayState) -> Option<u64> {
        self.take_snapshot(state.depth, &state.to_bytes())
    }

    /// Take a snapshot of serialized solver `state` at `depth`. For replay the
    /// bytes should be [`ReplayState::to_bytes`] of a state built with
    /// [`ReplayState::assign`] (so assignments carry their depth and replay can
    /// backtrack above the snapshot); see [`Tracer::take_replay_snapshot`].
    /// While tracing is disabled nothing is stored and `None` is returned (no
    /// event either). On success emits `SnapshotTaken` and returns the id; if the snapshot cannot be
    /// allocated (or exceeds the configured limit) it is skipped, a
    /// `SnapshotSkipped` event is emitted and `None` is returned.
    pub fn take_snapshot(&mut self, depth: u32, state: &[u8]) -> Option<u64> {
        if !self.enabled {
            return None;
        }
        let too_big = self.max_snapshot_bytes.is_some_and(|m| state.len() > m);
        let res = if too_big {
            Err(SnapshotOom { bytes: state.len() }.into())
        } else {
            self.snapshots.take(depth, self.step, state)
        };
        match res {
            Ok(id) => {
                self.record(TraceEvent::SnapshotTaken {
                    snapshot_id: id,
                    depth,
                    step: 0,
                });
                Some(id)
            }
            Err(e) => {
                self.record(TraceEvent::SnapshotSkipped {
                    depth,
                    reason: e.to_string(),
                    step: 0,
                });
                None
            }
        }
    }

    /// Keep at most `cap` snapshots (min 1; default 1000), evicting the
    /// oldest stored ones if needed (see [`SnapshotStore::set_capacity`]).
    pub fn set_snapshot_capacity(&mut self, cap: usize) {
        self.snapshots.set_capacity(cap);
    }

    /// In-memory budget of the stored snapshots' payloads (default
    /// [`DEFAULT_MAX_TOTAL_BYTES`] = 256 MiB). Beyond it the oldest
    /// snapshots are spilled to disk (see [`Tracer::set_snapshot_spill`]),
    /// or evicted when spilling is off or its file is full. Lowering it
    /// applies immediately.
    pub fn set_snapshot_memory_budget(&mut self, bytes: usize) {
        self.snapshots.set_max_total_bytes(bytes);
    }

    /// Where snapshots overflowing the memory budget go: `Some(cfg)` (the
    /// default is [`SpillConfig::temp`]: system temp dir, 1 GiB cap) or
    /// `None` to evict them instead. The spill file is created on the first
    /// overflow (with a `tracing::warn!`) and removed with the tracer.
    pub fn set_snapshot_spill(&mut self, cfg: Option<SpillConfig>) {
        self.snapshots.set_spill(cfg);
    }

    /// Snapshot spill activity (see [`SpillStatus`]).
    pub fn snapshot_spill_status(&self) -> &SpillStatus {
        self.snapshots.spill_status()
    }

    /// The stored snapshots.
    pub fn snapshots(&self) -> &SnapshotStore {
        &self.snapshots
    }

    /// Disable event recording (no-op for all subsequent record() calls).
    pub fn disable(&mut self) {
        self.enabled = false;
    }

    /// Enable event recording.
    pub fn enable(&mut self) {
        self.enabled = true;
    }

    /// Return whether tracing is currently enabled.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Return the current step counter value.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// Return a reference to the underlying event ring buffer.
    pub fn buffer(&self) -> &SnapshotBuffer {
        &self.buffer
    }

    /// Drain buffered events (see SnapshotBuffer::drain).
    pub fn drain_events(&mut self) -> Vec<TraceEvent> {
        self.buffer.drain()
    }
}

impl Drop for Tracer {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

impl Default for Tracer {
    fn default() -> Self {
        Self::new()
    }
}

/// Thread-safe wrapper around a Tracer, suitable for sharing across threads.
pub type SharedTracer = Arc<Mutex<Tracer>>;

/// Create a new SharedTracer.
pub fn new_shared_tracer() -> SharedTracer {
    Arc::new(Mutex::new(Tracer::new()))
}

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use yanju_core::variables::VarId;

    fn domain_pruned(step_hint: u64) -> TraceEvent {
        // The actual step will be overwritten by Tracer::record
        TraceEvent::DomainPruned {
            var: VarId(0),
            value: 5,
            step: step_hint,
        }
    }

    #[test]
    fn test_tracer_new_starts_at_step_zero() {
        let t = Tracer::new();
        assert_eq!(t.step(), 0);
    }

    #[test]
    fn test_tracer_record_increments_step() {
        let mut t = Tracer::new();
        t.record(domain_pruned(0));
        assert_eq!(t.step(), 1);
        t.record(domain_pruned(0));
        assert_eq!(t.step(), 2);
    }

    #[test]
    fn test_tracer_record_stores_in_buffer() {
        let mut t = Tracer::new();
        t.record(domain_pruned(0));
        t.record(domain_pruned(0));
        assert_eq!(t.buffer().len(), 2);
    }

    #[test]
    fn test_tracer_disable_stops_recording() {
        let mut t = Tracer::new();
        t.disable();
        assert!(!t.is_enabled());
        t.record(domain_pruned(0));
        assert_eq!(t.step(), 0, "disabled tracer must not advance step");
        assert_eq!(t.buffer().len(), 0);
    }

    #[test]
    fn test_tracer_enable_resumes_recording() {
        let mut t = Tracer::new();
        t.disable();
        t.enable();
        assert!(t.is_enabled());
        t.record(domain_pruned(0));
        assert_eq!(t.step(), 1);
    }

    #[test]
    fn test_tracer_record_sets_step_on_event() {
        let mut t = Tracer::new();
        t.record(domain_pruned(999)); // step hint 999 should be overwritten to 0
                                      // The event stored in the buffer should have step = 0 (the tracer's step before record)
        let events = t.buffer().events();
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0].step(),
            0,
            "tracer must overwrite event step with its own counter"
        );
    }

    #[test]
    fn test_tracer_broadcast_reaches_subscriber() {
        let mut t = Tracer::new();
        let mut rx = t.subscribe();
        t.record(TraceEvent::SolutionFound {
            step: 0,
            objective: Some(42),
        });
        let received = rx.try_recv().expect("subscriber should receive the event");
        assert!(matches!(received, TraceEvent::SolutionFound { .. }));
    }

    #[test]
    fn test_tracer_drain_clears_buffer() {
        let mut t = Tracer::new();
        for _ in 0..5 {
            t.record(domain_pruned(0));
        }
        let events = t.drain_events();
        assert_eq!(events.len(), 5);
        assert_eq!(t.buffer().len(), 0, "buffer should be empty after drain");
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("cptrace-{}-{name}", std::process::id()))
    }

    #[test]
    fn test_file_cap_keeps_valid_prefix_and_stops_writing() {
        let p = tmp("cap");
        let push = || TraceEvent::SearchPush {
            depth: 1,
            decision_var: VarId(1),
            decision_value: 2,
            step: 0,
        };
        let one = frame_record(&push()).unwrap().len() as u64;
        let mut t = Tracer::with_file(&p).unwrap();
        assert_eq!(t.file_bytes(), 8);
        let mut rx = t.subscribe();
        // Header + exactly 3 records fit; the 4th would exceed by one byte.
        t.set_max_file_bytes(Some(8 + 3 * one));
        for _ in 0..3 {
            t.record(push());
        }
        assert!(!t.file_full());
        assert_eq!(t.file_bytes(), 8 + 3 * one);
        for _ in 0..5 {
            t.record(push());
        }
        assert!(t.file_full());
        assert_eq!(t.file_full_at(), Some(3));
        assert_eq!(t.file_bytes(), 8 + 3 * one);
        // Memory and broadcast went on.
        assert_eq!(t.step(), 8);
        assert_eq!(t.buffer().events().len(), 8);
        assert_eq!(rx.try_recv().unwrap().step(), 0);
        t.flush().unwrap();
        assert_eq!(std::fs::metadata(&p).unwrap().len(), 8 + 3 * one);
        assert_eq!(read_cptrace(&p).unwrap().len(), 3);
        drop(t);
        assert_eq!(std::fs::metadata(&p).unwrap().len(), 8 + 3 * one);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn test_cptrace_file_roundtrip_exact() {
        let p = tmp("rt");
        let mut t = Tracer::with_file(&p).unwrap();
        t.record(TraceEvent::SearchPush {
            depth: 1,
            decision_var: VarId(1),
            decision_value: 2,
            step: 0,
        });
        t.record(TraceEvent::SolutionFound {
            step: 0,
            objective: Some(-7),
        });
        t.record(TraceEvent::PropagationFinished {
            propagator_name: "p".into(),
            result: PropagResultTag::Failure,
            step: 0,
        });
        t.flush().unwrap();
        let mem: Vec<TraceEvent> = t.buffer().events().into_iter().cloned().collect();
        assert_eq!(read_cptrace(&p).unwrap(), mem);
        assert_eq!(read_cptrace_since(&p, 2).unwrap().len(), 1);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn test_cptrace_truncated_tail_and_bad_magic() {
        let p = tmp("trunc");
        let mut t = Tracer::with_file(&p).unwrap();
        t.record(domain_pruned(0));
        t.record(domain_pruned(0));
        drop(t);
        let len = std::fs::metadata(&p).unwrap().len();
        let f = OpenOptions::new().write(true).open(&p).unwrap();
        f.set_len(len - 3).unwrap();
        assert_eq!(read_cptrace(&p).unwrap().len(), 1);
        std::fs::write(&p, b"garbage!!").unwrap();
        assert!(matches!(read_cptrace(&p), Err(TraceError::BadMagic)));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn test_disconnect_buffers_in_file_and_replays() {
        let p = tmp("disc");
        let mut t = Tracer::with_file(&p).unwrap();
        let mut rx = t.subscribe();
        t.record(domain_pruned(0));
        assert!(rx.try_recv().is_ok());
        drop(rx); // client disconnects
        t.record(domain_pruned(0));
        t.record(domain_pruned(0));
        t.flush().unwrap();
        let missed = read_cptrace_since(&p, 1).unwrap();
        assert_eq!(missed.len(), 2);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn test_snapshot_skipped_when_too_big() {
        let mut t = Tracer::new();
        t.set_max_snapshot_bytes(Some(4));
        assert!(t.take_snapshot(2, &[0u8; 16]).is_none());
        assert!(t.snapshots().is_empty());
        assert!(matches!(
            t.buffer().last(),
            Some(TraceEvent::SnapshotSkipped { depth: 2, .. })
        ));
        let id = t.take_snapshot(2, &[0u8; 2]).unwrap();
        assert!(
            matches!(t.buffer().last(), Some(TraceEvent::SnapshotTaken { snapshot_id, .. }) if *snapshot_id == id)
        );
    }

    fn push(d: u32, s: u64) -> TraceEvent {
        TraceEvent::SearchPush {
            depth: d,
            decision_var: VarId(100), // fresh var: must not clash with snapshot assignments
            decision_value: 0,
            step: s,
        }
    }

    #[test]
    fn test_replay_ok_and_mismatch() {
        let mut t = Tracer::new();
        let st = ReplayState {
            depth: 2,
            step: 0,
            assigned: HashMap::from([(VarId(0), 1)]),
            ..Default::default()
        };
        let id = t.take_snapshot(2, &st.to_bytes()).unwrap();
        let snap_step = t.snapshots().get(id).unwrap().step;
        let evs = vec![
            push(3, snap_step + 1),
            TraceEvent::VarAssigned {
                var: VarId(1),
                value: 4,
                step: snap_step + 2,
            },
        ];
        let out = replay_from(t.snapshots(), id)
            .with_var_fixed(VarId(5), 3)
            .run(&evs)
            .unwrap();
        assert_eq!(out.depth, 3);
        assert_eq!(out.assigned[&VarId(5)], 3);
        assert_eq!(out.assigned[&VarId(1)], 4);

        let bad = vec![push(7, snap_step + 1)];
        assert!(matches!(
            replay_from(t.snapshots(), id).run(&bad),
            Err(ReplayError::StateMismatch(_))
        ));
        assert!(matches!(
            replay_from(t.snapshots(), id)
                .with_var_fixed(VarId(0), 9)
                .run(&[]),
            Err(ReplayError::StateMismatch(_))
        ));
        assert!(matches!(
            replay_from(t.snapshots(), id).from_depth(5).run(&[]),
            Err(ReplayError::StateMismatch(_))
        ));
        assert_eq!(
            replay_from(t.snapshots(), 99).run(&[]),
            Err(ReplayError::SnapshotNotFound(99))
        );
    }

    #[test]
    fn test_tracer_is_send_sync() {
        fn ok<T: Send + Sync>() {}
        ok::<Tracer>();
        ok::<SharedTracer>();
    }

    // ---- Replay, file-format and snapshot-budget edge cases ----

    fn pushv(d: u32, var: u32, val: i64, s: u64) -> TraceEvent {
        TraceEvent::SearchPush {
            depth: d,
            decision_var: VarId(var),
            decision_value: val,
            step: s,
        }
    }
    fn pop(d: u32, s: u64) -> TraceEvent {
        TraceEvent::SearchPop { depth: d, step: s }
    }
    fn asg(var: u32, val: i64, s: u64) -> TraceEvent {
        TraceEvent::VarAssigned {
            var: VarId(var),
            value: val,
            step: s,
        }
    }
    fn root_snapshot() -> (Tracer, u64, u64) {
        let mut t = Tracer::new();
        let id = t
            .take_snapshot(0, &ReplayState::default().to_bytes())
            .unwrap();
        let s = t.snapshots().get(id).unwrap().step;
        (t, id, s)
    }

    fn crafted(len: u64) -> Vec<u8> {
        let mut b = CPTRACE_MAGIC.to_vec();
        b.extend_from_slice(&4u32.to_le_bytes()); // PropagationStarted
        b.extend_from_slice(&len.to_le_bytes());
        b.extend_from_slice(b"abc");
        b
    }

    /// A crafted huge length prefix is reported as `Corrupt`, without a huge
    /// allocation.
    #[test]
    fn t1_crafted_length_prefix_is_clean_error() {
        let p = tmp("t1");
        for len in [u64::MAX, 1 << 40, 1 << 31] {
            std::fs::write(&p, crafted(len)).unwrap();
            assert!(
                matches!(read_cptrace(&p), Err(TraceError::Corrupt(_))),
                "{len}"
            );
        }
        let _ = std::fs::remove_file(&p);
    }

    /// A pop undoes the assignments made below it.
    #[test]
    fn t2_replay_unassigns_on_pop() {
        let (t, id, s) = root_snapshot();
        let evs = vec![
            pushv(1, 0, 1, s + 1),
            asg(0, 1, s + 2),
            pop(1, s + 3),
            pushv(1, 0, 2, s + 4),
            asg(0, 2, s + 5),
        ];
        let st = replay_from(t.snapshots(), id).run(&evs).unwrap();
        assert_eq!(st.assigned[&VarId(0)], 2);
        // popped assignment is gone
        let st = replay_from(t.snapshots(), id).run(&evs[..3]).unwrap();
        assert!(st.assigned.is_empty());
    }

    /// Without per-assignment depths, replay never backtracks above the
    /// snapshot (its assignments could not be undone).
    #[test]
    fn n2_snapshot_replay_never_backtracks_above_snapshot() {
        // Snapshot at depth 1 with x0 = 0 (assignment carries no depth).
        let mut t = Tracer::new();
        let mut st = ReplayState {
            depth: 1,
            ..Default::default()
        };
        st.assigned.insert(VarId(0), 0);
        let id = t.take_snapshot(1, &st.to_bytes()).unwrap();
        let s = t.snapshots().get(id).unwrap().step;
        let evs = vec![
            pushv(2, 1, 4, s + 1),
            asg(1, 4, s + 2),
            pop(2, s + 3),
            pop(1, s + 4), // leaves the snapshot subtree
            pushv(1, 0, 1, s + 5),
            asg(0, 1, s + 6),
        ];
        // Default: replay stops when the snapshot subtree is left.
        let end = replay_from(t.snapshots(), id).run(&evs).unwrap();
        assert_eq!(end.depth, 1);
        assert_eq!(end.assigned.get(&VarId(0)), Some(&0));
        assert_eq!(end.assigned.get(&VarId(1)), None);
        // A shallower from_depth cannot go above the snapshot either.
        let end = replay_from(t.snapshots(), id)
            .from_depth(0)
            .run(&evs)
            .unwrap();
        assert_eq!(end.assigned.get(&VarId(0)), Some(&0));
        // Raw cursor: popping above the start is a mismatch, not a wrong state.
        let mut cur = ReplayCursor::new(st);
        assert!(matches!(
            cur.apply(&pop(1, s + 1)),
            Err(ReplayError::StateMismatch(_))
        ));
    }

    /// Events contradicting the replayed state, non-monotone steps, a depth
    /// mismatch and trailing payload bytes are all `StateMismatch`.
    #[test]
    fn t3_replay_detects_inconsistencies() {
        let (t, id, s) = root_snapshot();
        let run = |fix: bool, evs: &[TraceEvent]| {
            let r = replay_from(t.snapshots(), id);
            if fix {
                r.with_var_fixed(VarId(0), 3)
            } else {
                r
            }
            .run(evs)
        };
        let bad = |r: Result<ReplayState, ReplayError>| {
            assert!(matches!(r, Err(ReplayError::StateMismatch(_))), "{r:?}")
        };
        bad(run(true, &[pushv(1, 0, 5, s + 1)]));
        bad(run(
            true,
            &[TraceEvent::DomainPruned {
                var: VarId(0),
                value: 3,
                step: s + 1,
            }],
        ));
        bad(run(
            true,
            &[TraceEvent::MinUpdated {
                var: VarId(0),
                old_min: 0,
                new_min: 10,
                step: s + 1,
            }],
        ));
        bad(run(
            true,
            &[TraceEvent::MaxUpdated {
                var: VarId(0),
                old_max: 9,
                new_max: 1,
                step: s + 1,
            }],
        ));
        bad(run(false, &[pushv(1, 0, 1, s + 10), pushv(2, 1, 1, s + 5)]));
        // snapshot depth metadata vs payload
        let mut t2 = Tracer::new();
        let st = ReplayState {
            depth: 2,
            ..Default::default()
        };
        let id2 = t2.take_snapshot(5, &st.to_bytes()).unwrap();
        bad(replay_from(t2.snapshots(), id2).from_depth(1).run(&[]));
        // trailing bytes in payload
        let mut b = ReplayState::default().to_bytes();
        b.extend_from_slice(b"GARBAGE");
        let id3 = t2.take_snapshot(0, &b).unwrap();
        bad(replay_from(t2.snapshots(), id3).run(&[]));
    }

    /// Garbage after a valid record (unknown tag, bad UTF-8) is `Corrupt`,
    /// not a truncated tail.
    #[test]
    fn t4_midfile_garbage_is_corrupt() {
        let p = tmp("t4");
        let mut t = Tracer::with_file(&p).unwrap();
        t.record(asg(0, 1, 0));
        drop(t);
        let good = std::fs::read(&p).unwrap();
        // unknown tag mid-file
        let mut b = good.clone();
        b.extend_from_slice(&99u32.to_le_bytes());
        b.extend_from_slice(&[0; 16]);
        std::fs::write(&p, &b).unwrap();
        assert!(matches!(read_cptrace(&p), Err(TraceError::Corrupt(_))));
        // bad utf-8
        let mut b = good;
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&[0xff, 0xfe]);
        b.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&p, &b).unwrap();
        assert!(matches!(read_cptrace(&p), Err(TraceError::Corrupt(_))));
        let _ = std::fs::remove_file(&p);
    }

    /// The file sink is buffered and flushed at solutions, on `flush()` and
    /// on drop.
    #[test]
    fn t5_file_sink_is_buffered_and_flushes() {
        let p = tmp("t5");
        let mut t = Tracer::with_file(&p).unwrap();
        t.record(domain_pruned(0));
        assert_eq!(
            read_cptrace(&p).unwrap().len(),
            0,
            "buffered, not per-event"
        );
        t.record(TraceEvent::SolutionFound {
            step: 0,
            objective: None,
        });
        assert_eq!(read_cptrace(&p).unwrap().len(), 2, "flushed on solution");
        t.record(domain_pruned(0));
        t.flush().unwrap();
        assert_eq!(read_cptrace(&p).unwrap().len(), 3);
        t.record(domain_pruned(0));
        drop(t);
        assert_eq!(read_cptrace(&p).unwrap().len(), 4, "flushed on drop");
        let _ = std::fs::remove_file(&p);
    }

    /// `read_cptrace_since` returns exactly the events from the given step.
    #[test]
    fn t6_read_since_filters_while_streaming() {
        let p = tmp("t6");
        let mut t = Tracer::with_file(&p).unwrap();
        for _ in 0..10 {
            t.record(domain_pruned(0));
        }
        drop(t);
        let v = read_cptrace_since(&p, 7).unwrap();
        assert_eq!(
            v.iter().map(|e| e.step()).collect::<Vec<_>>(),
            vec![7, 8, 9]
        );
        let _ = std::fs::remove_file(&p);
    }

    /// The snapshot byte budget evicts the oldest snapshots; a snapshot
    /// larger than the whole budget is refused and evicts nothing.
    #[test]
    fn t7_snapshot_total_bytes_budget() {
        let mut t = Tracer::new();
        t.snapshots = SnapshotStore::with_limits(100, 10);
        let a = t.take_snapshot(0, &[0; 6]).unwrap();
        let b = t.take_snapshot(0, &[0; 6]).unwrap();
        assert!(t.snapshots().get(a).is_none(), "oldest evicted");
        assert!(t.snapshots().get(b).is_some());
        assert!(t.take_snapshot(0, &[0; 11]).is_none());
        assert!(matches!(
            t.buffer().last(),
            Some(TraceEvent::SnapshotSkipped { .. })
        ));
        assert!(
            t.snapshots().get(b).is_some(),
            "oversized refusal evicts nothing"
        );
        assert_eq!(t.snapshots().total_bytes(), 6);
    }

    /// A disabled tracer stores no snapshot.
    #[test]
    fn nit_take_snapshot_while_disabled_is_none() {
        let mut t = Tracer::new();
        t.disable();
        assert!(t.take_snapshot(0, &[1]).is_none());
        assert!(t.snapshots().is_empty());
    }

    /// `ReplayState::to_bytes` is deterministic and, without depths,
    /// identical to the plain serde encoding.
    #[test]
    fn nit_replay_state_bytes_deterministic_and_compatible() {
        let st = ReplayState {
            depth: 1,
            step: 2,
            assigned: (0..50).map(|i| (VarId(i), i64::from(i))).collect(),
            ..Default::default()
        };
        let first = st.to_bytes();
        for _ in 0..10 {
            let clone = ReplayState {
                assigned: st.assigned.clone(),
                ..st.clone()
            };
            assert_eq!(clone.to_bytes(), first);
        }
        assert_eq!(
            bincode::serialize(&ReplayState::default()).unwrap(),
            ReplayState::default().to_bytes()
        );
        assert_eq!(ReplayState::from_bytes(&first).unwrap(), st);
    }

    // ---- v2 framing and per-variable depths ----

    fn v1_file(events: &[TraceEvent]) -> Vec<u8> {
        let mut b = CPTRACE_MAGIC_V1.to_vec();
        for e in events {
            bincode::serialize_into(&mut b, e).unwrap();
        }
        b
    }

    fn v2_file(n: u64) -> (std::path::PathBuf, Vec<u8>) {
        let p = tmp(&format!("v2-{n}-{:?}", std::thread::current().id()));
        let mut t = Tracer::with_file(&p).unwrap();
        for _ in 0..n {
            t.record(asg(0, 1, 0));
        }
        drop(t);
        let b = std::fs::read(&p).unwrap();
        (p, b)
    }

    #[test]
    fn crc32_known_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn v2_writer_emits_magic_and_framing() {
        let (p, b) = v2_file(1);
        assert_eq!(&b[..8], b"CPTRACE2");
        let len = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
        assert_eq!(b.len(), 8 + 8 + len + 4);
        assert_eq!(read_cptrace(&p).unwrap().len(), 1);
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn search_boundary_variants_are_appended_and_old_v2_files_decode() {
        // Bincode encodes the enum index as u32 LE: the search-boundary
        // variants must come after the 11 of the base .cptrace v1/v2 set.
        let idx = |e: &TraceEvent| {
            u32::from_le_bytes(bincode::serialize(e).unwrap()[..4].try_into().unwrap())
        };
        assert_eq!(
            idx(&TraceEvent::SnapshotSkipped {
                depth: 0,
                reason: String::new(),
                step: 0
            }),
            10
        );
        assert_eq!(idx(&TraceEvent::SearchStarted { step: 0 }), 11);
        assert_eq!(
            idx(&TraceEvent::SearchEnded {
                step: 0,
                status: String::new()
            }),
            12
        );
        assert_eq!(
            idx(&TraceEvent::SearchPushRemove {
                depth: 1,
                decision_var: VarId(0),
                decision_value: 0,
                step: 0
            }),
            13
        );

        // A v2 file using only the base set, hand-encoded: VarAssigned (1),
        // SearchPop (7), SolutionFound with Some(3) objective (8).
        let mut payloads: Vec<Vec<u8>> = Vec::new();
        let mut p = 1u32.to_le_bytes().to_vec();
        p.extend(2u32.to_le_bytes()); // VarId(2)
        p.extend(7i64.to_le_bytes());
        p.extend(0u64.to_le_bytes());
        payloads.push(p);
        let mut p = 7u32.to_le_bytes().to_vec();
        p.extend(1u32.to_le_bytes()); // depth
        p.extend(1u64.to_le_bytes());
        payloads.push(p);
        let mut p = 8u32.to_le_bytes().to_vec();
        p.extend(2u64.to_le_bytes());
        p.push(1); // Some
        p.extend(3i64.to_le_bytes());
        payloads.push(p);
        let mut bytes = CPTRACE_MAGIC.to_vec();
        for p in &payloads {
            let len = (p.len() as u32).to_le_bytes();
            bytes.extend(len);
            bytes.extend(crc32(&len).to_le_bytes());
            bytes.extend(p);
            bytes.extend(crc32(p).to_le_bytes());
        }
        let path = tmp("old-v2");
        std::fs::write(&path, &bytes).unwrap();
        let evs = read_cptrace(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(
            evs,
            vec![
                asg(2, 7, 0),
                pop(1, 1),
                TraceEvent::SolutionFound {
                    step: 2,
                    objective: Some(3)
                }
            ]
        );
    }

    #[test]
    fn v1_files_still_readable() {
        let p = tmp("v1");
        let evs = vec![asg(0, 1, 0), pushv(1, 1, 2, 1), pop(1, 2)];
        let mut b = v1_file(&evs);
        std::fs::write(&p, &b).unwrap();
        assert_eq!(read_cptrace(&p).unwrap(), evs);
        assert_eq!(read_cptrace_since(&p, 1).unwrap(), evs[1..]);
        // v1 truncated tail is clean
        b.truncate(b.len() - 3);
        std::fs::write(&p, &b).unwrap();
        assert_eq!(read_cptrace(&p).unwrap(), evs[..2]);
        // v1 crafted length is Corrupt
        let mut c = CPTRACE_MAGIC_V1.to_vec();
        c.extend_from_slice(&4u32.to_le_bytes());
        c.extend_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(&p, &c).unwrap();
        assert!(matches!(read_cptrace(&p), Err(TraceError::Corrupt(_))));
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn v2_truncation_at_every_byte_is_clean_tail() {
        let (p, b) = v2_file(3);
        let rec = (b.len() - 8) / 3;
        for cut in 8..=b.len() {
            std::fs::write(&p, &b[..cut]).unwrap();
            let got = read_cptrace(&p).unwrap_or_else(|e| panic!("cut {cut}: {e}"));
            assert_eq!(got.len(), (cut - 8) / rec, "cut {cut}");
        }
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn v2_midfile_corruption_is_detected() {
        let (p, b) = v2_file(3);
        let rec = (b.len() - 8) / 3;
        let corrupt = |bytes: &[u8]| {
            std::fs::write(&p, bytes).unwrap();
            matches!(read_cptrace(&p), Err(TraceError::Corrupt(_)))
        };
        // flip every single byte of the middle record (header, payload, crc)
        for i in 8 + rec..8 + 2 * rec {
            let mut c = b.clone();
            c[i] ^= 0x40;
            assert!(corrupt(&c), "flip at {i}");
        }
        // garbage length claiming more than remains, mid-file, is NOT a tail
        let mut c = b.clone();
        c[8 + rec..8 + rec + 4].copy_from_slice(&(1u32 << 20).to_le_bytes());
        assert!(corrupt(&c));
        // oversized length
        let mut c = b.clone();
        c[8 + rec..8 + rec + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(corrupt(&c));
        // valid frame whose payload does not decode to exactly `len` bytes
        let payload = [99u8, 0, 0, 0, 1, 2, 3];
        let mut c = b[..8 + rec].to_vec();
        c.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        c.extend_from_slice(&crc32(&(payload.len() as u32).to_le_bytes()).to_le_bytes());
        c.extend_from_slice(&payload);
        c.extend_from_slice(&crc32(&payload).to_le_bytes());
        assert!(corrupt(&c), "bad tag with valid CRC");
        // trailing payload bytes after a valid event
        let mut payload = bincode::serialize(&asg(0, 1, 0)).unwrap();
        payload.push(0);
        let mut c = b[..8 + rec].to_vec();
        c.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        c.extend_from_slice(&crc32(&(payload.len() as u32).to_le_bytes()).to_le_bytes());
        c.extend_from_slice(&payload);
        c.extend_from_slice(&crc32(&payload).to_le_bytes());
        assert!(corrupt(&c), "payload longer than event");
        let _ = std::fs::remove_file(p);
    }

    fn depth_snapshot() -> (Tracer, u64, u64) {
        // snapshot at depth 1 with x0 = 0 made at depth 1
        let mut st = ReplayState {
            depth: 1,
            ..Default::default()
        };
        st.assign(VarId(0), 0);
        let mut t = Tracer::new();
        let id = t.take_replay_snapshot(&st).unwrap();
        let s = t.snapshots().get(id).unwrap().step;
        (t, id, s)
    }

    #[test]
    fn depth_aware_replay_continues_past_snapshot_subtree() {
        let (t, id, s) = depth_snapshot();
        let evs = vec![pop(1, s + 1), pushv(1, 0, 1, s + 2), asg(0, 1, s + 3)];
        let end = replay_from(t.snapshots(), id).run(&evs).unwrap();
        assert_eq!(end.depth, 1);
        assert_eq!(end.assigned[&VarId(0)], 1);
        assert_eq!(end.assigned_depth[&VarId(0)], 1);
        // pop to root removes the snapshot assignment
        let end = replay_from(t.snapshots(), id).run(&evs[..1]).unwrap();
        assert_eq!(
            (end.depth, end.assigned.len(), end.assigned_depth.len()),
            (0, 0, 0)
        );
        // from_depth(1) stops when the snapshot's subtree is left
        let end = replay_from(t.snapshots(), id)
            .from_depth(1)
            .run(&evs)
            .unwrap();
        assert_eq!(end.assigned[&VarId(0)], 0);
        // a pop at root is still an error
        let mut more = evs[..1].to_vec();
        more.push(pop(1, s + 2));
        assert!(replay_from(t.snapshots(), id).run(&more).is_err());
    }

    #[test]
    fn depth_aware_mixed_depths_and_fixed_vars() {
        let mut st = ReplayState::default();
        st.assign(VarId(5), 7); // root
        st.depth = 2;
        st.assign(VarId(1), 1); // depth 2
        let mut t = Tracer::new();
        let id = t.take_replay_snapshot(&st).unwrap();
        let s = t.snapshots().get(id).unwrap().step;
        let end = replay_from(t.snapshots(), id)
            .with_var_fixed(VarId(9), 3)
            .run(&[pop(2, s + 1), pop(1, s + 2)])
            .unwrap();
        assert_eq!(end.depth, 0);
        assert_eq!(end.assigned.get(&VarId(5)), Some(&7));
        assert_eq!(
            end.assigned.get(&VarId(9)),
            Some(&3),
            "fixed vars are root-level"
        );
        assert_eq!(end.assigned.get(&VarId(1)), None);
    }

    #[test]
    fn legacy_payload_without_depths_decodes_and_stops_at_snapshot() {
        let mut st = ReplayState {
            depth: 1,
            ..Default::default()
        };
        st.assigned.insert(VarId(0), 0);
        // legacy encoding == plain serde encoding (assigned_depth is skipped)
        let legacy = bincode::serialize(&st).unwrap();
        assert_eq!(legacy, st.to_bytes());
        let back = ReplayState::from_bytes(&legacy).unwrap();
        assert_eq!(back, st);
        assert!(!back.has_depths());
        let mut t = Tracer::new();
        let id = t.take_snapshot(1, &legacy).unwrap();
        let s = t.snapshots().get(id).unwrap().step;
        let end = replay_from(t.snapshots(), id)
            .run(&[pop(1, s + 1), pushv(1, 0, 1, s + 2), asg(0, 1, s + 3)])
            .unwrap();
        assert_eq!(end.assigned[&VarId(0)], 0, "stops at snapshot subtree");
    }

    #[test]
    fn depth_trailer_roundtrip_and_validation() {
        let mut st = ReplayState::default();
        st.assign(VarId(3), 1);
        st.depth = 2;
        st.assign(VarId(1), 5);
        let b = st.to_bytes();
        assert_eq!(ReplayState::from_bytes(&b).unwrap(), st);
        assert_eq!(b, st.to_bytes(), "deterministic");
        // trailing garbage after the trailer
        let mut bad = b.clone();
        bad.push(0);
        assert!(ReplayState::from_bytes(&bad).is_err());
        // trailer depth deeper than state depth
        let mut deep = st.clone();
        deep.assigned_depth.insert(VarId(1), 9);
        assert!(ReplayState::from_bytes(&deep.to_bytes()).is_err());
        // trailer missing an assigned var
        let mut partial = st.clone();
        partial.assigned_depth.remove(&VarId(3));
        assert!(ReplayState::from_bytes(&partial.to_bytes()).is_err());
    }

    #[test]
    fn indexed_positional_scan_matches_the_full_read() {
        let p = std::env::temp_dir().join(format!("cptrace-index-{}", std::process::id()));
        let mut t = Tracer::with_file(&p).unwrap();
        for _ in 0..10_000 {
            t.record(TraceEvent::SearchPop { depth: 1, step: 0 });
        }
        t.flush().unwrap();
        let all = read_cptrace(&p).unwrap();
        let f = File::open(&p).unwrap();
        let mut from0 = Vec::new();
        scan_cptrace_file_from(&f, 0, |e| {
            from0.push(e);
            ControlFlow::Continue(())
        })
        .unwrap();
        assert_eq!(from0, all);
        for target in [0u64, 1, 4095, 4096, 4097, 9000, 9999] {
            let off = t.file_offset_at_or_before(target);
            let mut first = None;
            let mut seen = Vec::new();
            scan_cptrace_file_from(&f, off, |e| {
                first.get_or_insert(e.step());
                if e.step() >= target {
                    seen.push(e.step());
                }
                ControlFlow::Continue(())
            })
            .unwrap();
            assert!(first.unwrap() <= target, "{target}");
            assert!(target - first.unwrap() < 4096, "seeks close to {target}");
            assert_eq!(seen, (target..10_000).collect::<Vec<_>>());
        }
        assert_eq!(t.file_missing_from(), None);
        t.set_max_file_bytes(Some(t.file_bytes()));
        t.record(TraceEvent::SearchPop { depth: 1, step: 0 });
        assert_eq!(t.file_missing_from(), Some(10_000));
        let _ = std::fs::remove_file(&p);
    }
}
