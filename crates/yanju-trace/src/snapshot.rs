// YAnJu CP Solver (Yet ANother JUstified) - yanju-trace
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Snapshot ring buffer for trace events.
//! See specs.md § Feature 6 — Tracing: ring buffer, capacity 1000.
//! Unit tests: #[cfg(test)] at bottom.

use crate::events::TraceEvent;
use crate::pio::{read_exact_at, write_all_at};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

/// Default ring-buffer capacity (events and snapshots), per specs.
pub const DEFAULT_CAPACITY: usize = 1000;

/// Fixed-capacity ring buffer storing the most recent N trace events.
/// When full, the oldest event is overwritten (circular behaviour).
///
/// Capacity is set at construction time (default: 1000, per specs).
pub struct SnapshotBuffer {
    /// Grows lazily up to `capacity`, then is overwritten circularly.
    buf: Vec<TraceEvent>,
    capacity: usize,
    head: usize, // next write position
    len: usize,  // number of valid entries (<= capacity)
}

impl SnapshotBuffer {
    /// Create a new buffer with the default capacity (1000).
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_CAPACITY)
    }

    /// Create a buffer with a custom capacity (clamped to at least 1).
    /// Storage is allocated lazily, so huge capacities are harmless.
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::new(),
            capacity: cap.max(1),
            head: 0,
            len: 0,
        }
    }

    /// Push an event into the buffer.
    /// If the buffer is full the oldest event is silently dropped.
    pub fn push(&mut self, event: TraceEvent) {
        if self.buf.len() < self.capacity {
            self.buf.push(event);
        } else {
            self.buf[self.head] = event;
        }
        self.head = if self.head + 1 >= self.capacity {
            0
        } else {
            self.head + 1
        };
        self.len = self.buf.len();
    }

    /// Return the number of events currently stored.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Return true iff no events are stored.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return true iff the buffer is at capacity.
    pub fn is_full(&self) -> bool {
        self.len() == self.capacity
    }

    /// Index of the oldest event.
    fn start(&self) -> usize {
        if self.is_full() {
            self.head
        } else {
            0
        }
    }

    /// Stored events, oldest-first.
    pub fn events(&self) -> Vec<&TraceEvent> {
        let (a, b) = self.buf.split_at(self.start());
        b.iter().chain(a.iter()).collect()
    }

    /// Drain all events, returning them oldest-first.  Clears the buffer.
    pub fn drain(&mut self) -> Vec<TraceEvent> {
        let start = self.start();
        let mut out = std::mem::take(&mut self.buf);
        out.rotate_left(start);
        self.head = 0;
        self.len = 0;
        out
    }

    /// Return the most recently pushed event, if any.
    pub fn last(&self) -> Option<&TraceEvent> {
        let i = if self.head == 0 {
            self.buf.len()
        } else {
            self.head
        };
        self.buf.get(i.checked_sub(1)?)
    }
}

impl Default for SnapshotBuffer {
    fn default() -> Self {
        Self::new()
    }
}

/// A serialized solver-state snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Snapshot {
    pub id: u64,
    pub depth: u32,
    /// Event step counter when the snapshot was taken.
    pub step: u64,
    /// bincode-serialized solver state.
    pub data: Vec<u8>,
}

/// Snapshot allocation failed; the snapshot was skipped.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("snapshot skipped: could not allocate {bytes} bytes")]
pub struct SnapshotOom {
    pub bytes: usize,
}

/// Why [`SnapshotStore::take`] refused a snapshot (nothing was stored).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SnapshotError {
    /// Too large for the budget(s), or the allocation failed.
    #[error(transparent)]
    Oom(#[from] SnapshotOom),
    /// It had to go to the spill file and the write failed.
    #[error("snapshot skipped: spilling {bytes} bytes to disk failed: {error}")]
    Spill { bytes: usize, error: String },
}

/// Default total-bytes budget of a [`SnapshotStore`] held in memory (256 MiB).
pub const DEFAULT_MAX_TOTAL_BYTES: usize = 256 * 1024 * 1024;

/// Default cap on the spill file of a [`SnapshotStore`] (1 GiB).
pub const DEFAULT_MAX_SPILL_BYTES: u64 = 1 << 30;

/// Where and how much a [`SnapshotStore`] may spill to disk once its
/// in-memory budget is exceeded (see [`SnapshotStore::set_spill`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpillConfig {
    /// Directory of the spill file (created lazily, on the first spill).
    pub dir: PathBuf,
    /// Maximum size of the spill file. The file is append-only, so once it
    /// is reached no further snapshot is spilled (memory eviction resumes).
    pub max_disk_bytes: u64,
}

impl SpillConfig {
    /// The system temp dir, [`DEFAULT_MAX_SPILL_BYTES`].
    pub fn temp() -> Self {
        SpillConfig {
            dir: std::env::temp_dir(),
            max_disk_bytes: DEFAULT_MAX_SPILL_BYTES,
        }
    }
}

/// Spill activity of a [`SnapshotStore`]; all zero / `false` / `None` until
/// the in-memory budget is first exceeded.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct SpillStatus {
    /// Snapshots written to the spill file so far.
    pub spilled: u64,
    /// Bytes written to the spill file.
    pub disk_bytes: u64,
    /// The spill file reached `max_disk_bytes` (or failed): later overflow
    /// evicts the oldest in-memory snapshots again.
    pub exhausted: bool,
    /// The I/O error that stopped spilling, if any.
    pub error: Option<String>,
    /// The spill file's name, once created (on Unix it is unlinked right
    /// after creation, so it does not show up in the directory).
    pub path: Option<PathBuf>,
}

/// Lightweight description of a stored snapshot (see [`SnapshotStore::iter`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotInfo {
    pub id: u64,
    pub depth: u32,
    pub step: u64,
    /// Payload size.
    pub bytes: usize,
    /// The payload lives in the spill file.
    pub on_disk: bool,
}

enum Entry {
    Mem(Snapshot),
    Disk {
        id: u64,
        depth: u32,
        step: u64,
        offset: u64,
        len: usize,
    },
}

impl Entry {
    fn id(&self) -> u64 {
        match self {
            Entry::Mem(s) => s.id,
            Entry::Disk { id, .. } => *id,
        }
    }
}

/// The spill file; removed when dropped.
struct SpillFile {
    file: File,
    path: PathBuf,
}

impl Drop for SpillFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Ring buffer of the most recent K snapshots (default 1000), bounded in
/// memory by a total payload-bytes budget ([`DEFAULT_MAX_TOTAL_BYTES`],
/// see [`SnapshotStore::set_max_total_bytes`]).
///
/// Overflow of the memory budget evicts the oldest snapshots, unless
/// spilling is configured ([`SnapshotStore::set_spill`]): then the oldest
/// in-memory snapshots are moved to an append-only spill file (private,
/// created with `create_new`, mode 0600 on Unix, removed when the store is
/// dropped) and stay retrievable with [`SnapshotStore::get`]. The first
/// spill, and the spill file reaching its cap, are logged with
/// `tracing::warn!`; [`SnapshotStore::spill_status`] reports the activity.
/// The count bound K always evicts, in memory and on disk alike.
pub struct SnapshotStore {
    /// Ascending ids (evictions keep the order, ids may have holes).
    entries: VecDeque<Entry>,
    capacity: usize,
    next_id: u64,
    /// In-memory payload bytes.
    total_bytes: usize,
    max_total_bytes: usize,
    spill_cfg: Option<SpillConfig>,
    spill: Option<SpillFile>,
    status: SpillStatus,
}

impl std::fmt::Debug for SnapshotStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SnapshotStore")
            .field("len", &self.entries.len())
            .field("capacity", &self.capacity)
            .field("total_bytes", &self.total_bytes)
            .field("max_total_bytes", &self.max_total_bytes)
            .field("spill", &self.spill_cfg)
            .field("status", &self.status)
            .finish()
    }
}

impl SnapshotStore {
    /// [`DEFAULT_CAPACITY`] snapshots, [`DEFAULT_MAX_TOTAL_BYTES`], no spill.
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_CAPACITY)
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self::with_limits(cap, DEFAULT_MAX_TOTAL_BYTES)
    }

    /// Store at most `cap` snapshots totalling at most `max_total_bytes` in
    /// memory (no spill until [`SnapshotStore::set_spill`]).
    pub fn with_limits(cap: usize, max_total_bytes: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            capacity: cap.max(1),
            next_id: 0,
            total_bytes: 0,
            max_total_bytes,
            spill_cfg: None,
            spill: None,
            status: SpillStatus::default(),
        }
    }

    /// Change the maximum number of stored snapshots (min 1), evicting the
    /// oldest ones if more are stored. Ids are unaffected.
    pub fn set_capacity(&mut self, cap: usize) {
        self.capacity = cap.max(1);
        while self.entries.len() > self.capacity {
            self.evict_front();
        }
    }

    /// Maximum number of stored snapshots.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Change the in-memory payload budget; if lowered below what is held,
    /// the oldest in-memory snapshots are spilled (or evicted) right away.
    pub fn set_max_total_bytes(&mut self, bytes: usize) {
        self.max_total_bytes = bytes;
        self.shrink_to(bytes);
    }

    /// The in-memory payload budget.
    pub fn max_total_bytes(&self) -> usize {
        self.max_total_bytes
    }

    /// Enable (`Some`) or disable (`None`) spilling. Disabling keeps already
    /// spilled snapshots readable. `Some` clears a previous error or full
    /// state and retries on the next overflow; `dir` applies when no spill
    /// file exists yet (an existing one keeps being used, under the new cap).
    pub fn set_spill(&mut self, cfg: Option<SpillConfig>) {
        if let Some(c) = &cfg {
            self.status.error = None;
            self.status.exhausted = self.status.disk_bytes >= c.max_disk_bytes;
            if self.status.exhausted {
                tracing::warn!(
                    max_disk_bytes = c.max_disk_bytes,
                    disk_bytes = self.status.disk_bytes,
                    "snapshot spill cap is below the spill file size: no further spill"
                );
            }
        }
        self.spill_cfg = cfg;
    }

    /// Spill activity so far.
    pub fn spill_status(&self) -> &SpillStatus {
        &self.status
    }

    /// Total payload bytes currently stored in memory.
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    fn evict_front(&mut self) {
        match self.entries.pop_front() {
            Some(Entry::Mem(s)) => self.total_bytes -= s.data.len(),
            Some(Entry::Disk { .. }) => self.reclaim_if_no_disk_entry(),
            None => {}
        }
    }

    /// Count-bound eviction right after writing a new entry to the file
    /// (which must not be truncated before the entry is pushed).
    fn evict_front_keep_file(&mut self) {
        if let Some(Entry::Mem(s)) = self.entries.pop_front() {
            self.total_bytes -= s.data.len();
        }
    }

    /// The spill file is append-only; once no stored snapshot lives in it,
    /// truncate it and start over, so a long-lived store (e.g. yanju-web's
    /// tracer) does not run out of spill space for good.
    fn reclaim_if_no_disk_entry(&mut self) {
        if self.status.disk_bytes == 0
            || self.entries.iter().any(|e| matches!(e, Entry::Disk { .. }))
        {
            return;
        }
        let Some(spill) = &self.spill else { return };
        match spill.file.set_len(0) {
            Ok(()) => {
                self.status.disk_bytes = 0;
                if self.status.error.is_none() {
                    self.status.exhausted = false;
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, "could not truncate the snapshot spill file");
            }
        }
    }

    /// Store a copy of the serialized `state`. Over the count bound the
    /// oldest snapshot is evicted; over the memory budget the oldest
    /// in-memory snapshots are spilled (or evicted without spill). A
    /// snapshot larger than the whole memory budget goes straight to the
    /// spill file when it fits there; otherwise it is refused, as is one that
    /// cannot be allocated, and nothing is stored or evicted.
    pub fn take(&mut self, depth: u32, step: u64, state: &[u8]) -> Result<u64, SnapshotError> {
        let oom = || SnapshotOom { bytes: state.len() };
        if state.len() > self.max_total_bytes {
            if !self.can_spill(state.len()) {
                return Err(oom().into());
            }
            // Write first: a failed write must leave the store untouched.
            let offset = self
                .spill_write(state)
                .ok_or_else(|| SnapshotError::Spill {
                    bytes: state.len(),
                    error: self.status.error.clone().unwrap_or_default(),
                })?;
            while self.entries.len() >= self.capacity {
                self.evict_front_keep_file();
            }
            let id = self.next_id;
            self.next_id += 1;
            self.entries.push_back(Entry::Disk {
                id,
                depth,
                step,
                offset,
                len: state.len(),
            });
            return Ok(id);
        }
        let mut data = Vec::new();
        data.try_reserve_exact(state.len()).map_err(|_| oom())?;
        data.extend_from_slice(state);
        while self.entries.len() >= self.capacity {
            self.evict_front();
        }
        self.shrink_to(self.max_total_bytes - data.len());
        let id = self.next_id;
        self.next_id += 1;
        self.total_bytes += data.len();
        self.entries.push_back(Entry::Mem(Snapshot {
            id,
            depth,
            step,
            data,
        }));
        Ok(id)
    }

    /// Spill (or evict) the oldest in-memory snapshots until at most `budget`
    /// payload bytes are held in memory.
    fn shrink_to(&mut self, budget: usize) {
        while self.total_bytes > budget {
            let Some(i) = self
                .entries
                .iter()
                .position(|e| matches!(e, Entry::Mem(s) if !s.data.is_empty()))
            else {
                break;
            };
            let Entry::Mem(s) = &mut self.entries[i] else {
                unreachable!("position() found an in-memory entry")
            };
            let (id, depth, step) = (s.id, s.depth, s.step);
            let data = std::mem::take(&mut s.data);
            let len = data.len();
            self.total_bytes -= len;
            let offset = if self.can_spill(len) {
                self.spill_write(&data)
            } else {
                None
            };
            match offset {
                Some(offset) => {
                    self.entries[i] = Entry::Disk {
                        id,
                        depth,
                        step,
                        offset,
                        len,
                    }
                }
                None => {
                    self.entries.remove(i);
                }
            }
        }
    }

    /// Spilling is configured, has not failed, and `len` more bytes fit;
    /// marks the store exhausted (once, with a warning) when they do not.
    fn can_spill(&mut self, len: usize) -> bool {
        let Some(cfg) = &self.spill_cfg else {
            return false;
        };
        if self.status.exhausted {
            return false;
        }
        let len = len as u64;
        if len > cfg.max_disk_bytes {
            return false; // this one never fits; later smaller ones may
        }
        if self.status.disk_bytes.saturating_add(len) > cfg.max_disk_bytes {
            self.status.exhausted = true;
            tracing::warn!(
                max_disk_bytes = cfg.max_disk_bytes,
                spilled = self.status.spilled,
                "snapshot spill file is full: the oldest in-memory snapshots are evicted again"
            );
            return false;
        }
        true
    }

    /// Append `data` to the spill file (created on first use); the offset,
    /// or `None` after an I/O error (spilling is then stopped, with a warning).
    fn spill_write(&mut self, data: &[u8]) -> Option<u64> {
        match self.try_spill_write(data) {
            Ok(offset) => Some(offset),
            Err(e) => {
                tracing::warn!(error = %e, "snapshot spill failed: spilling stopped");
                self.status.error = Some(e.to_string());
                self.status.exhausted = true;
                None
            }
        }
    }

    fn try_spill_write(&mut self, data: &[u8]) -> io::Result<u64> {
        if self.spill.is_none() {
            let dir = self
                .spill_cfg
                .as_ref()
                .map(|c| c.dir.clone())
                .unwrap_or_default();
            let spill = create_spill_file(&dir)?;
            tracing::warn!(
                path = %spill.path.display(),
                max_total_bytes = self.max_total_bytes,
                "snapshot memory budget exceeded: spilling the oldest snapshots to disk"
            );
            self.status.path = Some(spill.path.clone());
            self.spill = Some(spill);
        }
        let offset = self.status.disk_bytes;
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or_else(|| io::Error::other("spill offset overflow"))?;
        let spill = self.spill.as_mut().expect("spill file just created");
        write_all_at(&spill.file, data, offset)?;
        self.status.disk_bytes = end;
        self.status.spilled += 1;
        Ok(offset)
    }

    fn index_of(&self, id: u64) -> Option<usize> {
        self.entries.binary_search_by_key(&id, Entry::id).ok()
    }

    /// The snapshot `id`, borrowed from memory or read back from the spill
    /// file; `None` if it was evicted, never taken, or cannot be read (see
    /// [`SnapshotStore::try_get`]). O(log K).
    pub fn get(&self, id: u64) -> Option<Cow<'_, Snapshot>> {
        self.try_get(id).ok().flatten()
    }

    /// Like [`SnapshotStore::get`], reporting a spill-file read error.
    pub fn try_get(&self, id: u64) -> io::Result<Option<Cow<'_, Snapshot>>> {
        let Some(i) = self.index_of(id) else {
            return Ok(None);
        };
        match &self.entries[i] {
            Entry::Mem(s) => Ok(Some(Cow::Borrowed(s))),
            &Entry::Disk {
                id,
                depth,
                step,
                offset,
                len,
            } => {
                let spill = self
                    .spill
                    .as_ref()
                    .ok_or_else(|| io::Error::other("spill file missing"))?;
                let mut data = Vec::new();
                data.try_reserve_exact(len).map_err(|_| {
                    io::Error::new(io::ErrorKind::OutOfMemory, "snapshot too large")
                })?;
                data.resize(len, 0);
                read_exact_at(&spill.file, &mut data, offset)?;
                Ok(Some(Cow::Owned(Snapshot {
                    id,
                    depth,
                    step,
                    data,
                })))
            }
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Stored snapshots, oldest first (metadata only: no payload is read).
    pub fn iter(&self) -> impl Iterator<Item = SnapshotInfo> + '_ {
        self.entries.iter().map(|e| match e {
            Entry::Mem(s) => SnapshotInfo {
                id: s.id,
                depth: s.depth,
                step: s.step,
                bytes: s.data.len(),
                on_disk: false,
            },
            &Entry::Disk {
                id,
                depth,
                step,
                len,
                ..
            } => SnapshotInfo {
                id,
                depth,
                step,
                bytes: len,
                on_disk: true,
            },
        })
    }
}

/// A fresh, private spill file in `dir`: `create_new` (never follows or
/// reuses an existing path), mode 0600 on Unix. On Unix the name is unlinked
/// right away (the open descriptor keeps the data), so nothing is left behind
/// even on SIGKILL or abort; elsewhere it is removed on drop.
fn create_spill_file(dir: &Path) -> io::Result<SpillFile> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let pid = std::process::id();
    let mut last = None;
    for n in 0..16u32 {
        let path = dir.join(format!("yanju-trace-snapshots-{pid}-{nanos}-{n}.spill"));
        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&path) {
            Ok(file) => {
                #[cfg(unix)]
                let _ = std::fs::remove_file(&path);
                return Ok(SpillFile { file, path });
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => last = Some(e),
            Err(e) => return Err(e),
        }
    }
    Err(last.unwrap_or_else(|| io::Error::other("no unique spill file name")))
}

impl Default for SnapshotStore {
    fn default() -> Self {
        Self::new()
    }
}

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::TraceEvent;

    fn make_event(step: u64) -> TraceEvent {
        TraceEvent::SearchPop { depth: 0, step }
    }

    #[test]
    fn test_snapshot_buffer_new_is_empty() {
        let buf = SnapshotBuffer::new();
        assert_eq!(buf.len(), 0);
        assert!(buf.is_empty());
        assert!(!buf.is_full());
    }

    #[test]
    fn test_snapshot_buffer_push_increases_len() {
        let mut buf = SnapshotBuffer::with_capacity(4);
        buf.push(make_event(1));
        assert_eq!(buf.len(), 1);
        buf.push(make_event(2));
        assert_eq!(buf.len(), 2);
    }

    #[test]
    fn test_snapshot_buffer_full_does_not_exceed_capacity() {
        let cap = 5;
        let mut buf = SnapshotBuffer::with_capacity(cap);
        for i in 0..20u64 {
            buf.push(make_event(i));
        }
        assert_eq!(buf.len(), cap, "len should be capped at capacity");
        assert!(buf.is_full());
    }

    #[test]
    fn test_snapshot_buffer_overwrites_oldest_when_full() {
        let mut buf = SnapshotBuffer::with_capacity(3);
        buf.push(make_event(10));
        buf.push(make_event(20));
        buf.push(make_event(30)); // now full
        buf.push(make_event(40)); // overwrites step=10

        let steps: Vec<u64> = buf.events().iter().map(|e| e.step()).collect();
        assert!(
            !steps.contains(&10),
            "oldest event (step=10) should have been overwritten"
        );
        assert!(
            steps.contains(&40),
            "newest event (step=40) should be present"
        );
    }

    #[test]
    fn test_snapshot_buffer_events_oldest_first() {
        let mut buf = SnapshotBuffer::with_capacity(5);
        for i in 1..=4u64 {
            buf.push(make_event(i));
        }
        let steps: Vec<u64> = buf.events().iter().map(|e| e.step()).collect();
        assert_eq!(steps, vec![1, 2, 3, 4], "events must be oldest-first");
    }

    #[test]
    fn test_snapshot_buffer_drain_clears_buffer() {
        let mut buf = SnapshotBuffer::with_capacity(4);
        buf.push(make_event(1));
        buf.push(make_event(2));
        let drained = buf.drain();
        assert_eq!(drained.len(), 2);
        assert!(buf.is_empty(), "buffer should be empty after drain");
    }

    #[test]
    fn test_snapshot_buffer_last_returns_most_recent() {
        let mut buf = SnapshotBuffer::with_capacity(4);
        buf.push(make_event(1));
        buf.push(make_event(99));
        assert_eq!(buf.last().map(|e| e.step()), Some(99));
    }

    #[test]
    fn test_snapshot_buffer_last_none_when_empty() {
        let buf = SnapshotBuffer::with_capacity(4);
        assert!(buf.last().is_none());
    }

    #[test]
    fn test_snapshot_buffer_default_capacity_is_1000() {
        let mut b = SnapshotBuffer::new();
        for i in 0..999u64 {
            b.push(make_event(i));
        }
        assert!(!b.is_full(), "999 events must not fill the default buffer");
        b.push(make_event(999));
        assert!(
            b.is_full(),
            "default buffer should be full after 1000 pushes"
        );
        b.push(make_event(1000));
        assert_eq!(b.len(), 1000, "a full buffer evicts instead of growing");
    }

    #[test]
    fn test_snapshot_store_ring_evicts_oldest() {
        let mut st = SnapshotStore::with_capacity(2);
        let a = st.take(0, 0, b"a").unwrap();
        st.take(1, 1, b"b").unwrap();
        let c = st.take(2, 2, b"c").unwrap();
        assert_eq!(st.len(), 2);
        assert!(st.get(a).is_none());
        assert_eq!(st.get(c).unwrap().data, b"c");
    }

    #[test]
    fn test_snapshot_buffer_wraparound_drain_order() {
        let mut buf = SnapshotBuffer::with_capacity(3);
        for i in 0..5u64 {
            buf.push(make_event(i));
        }
        let steps: Vec<u64> = buf.drain().iter().map(|e| e.step()).collect();
        assert_eq!(steps, vec![2, 3, 4]);
    }
}

#[cfg(test)]
mod regression_tests {
    use super::*;

    /// A huge capacity is harmless: storage is allocated lazily.
    #[test]
    fn nit_huge_buffer_capacity_does_not_panic() {
        let mut b = SnapshotBuffer::with_capacity(usize::MAX);
        b.push(TraceEvent::SearchPop { depth: 0, step: 1 });
        assert_eq!(b.len(), 1);
        assert_eq!(b.last().map(|e| e.step()), Some(1));
        assert_eq!(b.drain().len(), 1);
    }

    /// Lookup by id stays correct after the count bound evicted older
    /// snapshots (ids then have holes at the front).
    #[test]
    fn store_get_by_id_after_eviction() {
        let mut st = SnapshotStore::with_capacity(3);
        let ids: Vec<u64> = (0..10).map(|i| st.take(0, i, b"x").unwrap()).collect();
        assert!(st.get(ids[6]).is_none());
        for &i in &ids[7..] {
            assert_eq!(st.get(i).unwrap().id, i);
        }
        assert!(st.get(99).is_none());
    }

    fn spill_dir(name: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("yanju-trace-spill-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn spilling(name: &str, cap: usize, mem: usize, disk: u64) -> (SnapshotStore, PathBuf) {
        let dir = spill_dir(name);
        let mut st = SnapshotStore::with_limits(cap, mem);
        st.set_spill(Some(SpillConfig {
            dir: dir.clone(),
            max_disk_bytes: disk,
        }));
        (st, dir)
    }

    fn payload(i: u64) -> Vec<u8> {
        vec![i as u8; 10]
    }

    #[test]
    fn over_budget_snapshots_spill_and_read_back_identical() {
        let (mut st, dir) = spilling("roundtrip", 100, 25, u64::MAX);
        let ids: Vec<u64> = (0..8)
            .map(|i| st.take(i as u32, i, &payload(i)).unwrap())
            .collect();
        assert!(st.total_bytes() <= 25);
        assert_eq!(st.len(), 8, "nothing evicted");
        let s = st.spill_status().clone();
        assert_eq!(s.spilled, 6);
        assert_eq!(s.disk_bytes, 60);
        let on_disk: Vec<bool> = st.iter().map(|i| i.on_disk).collect();
        assert_eq!(on_disk, [true, true, true, true, true, true, false, false]);
        for (k, &id) in ids.iter().enumerate() {
            let snap = st.get(id).unwrap();
            assert_eq!(snap.data, payload(k as u64));
            assert_eq!((snap.depth, snap.step), (k as u32, k as u64));
            assert_eq!(matches!(snap, Cow::Owned(_)), on_disk[k]);
        }
        let path = s.path.unwrap();
        assert!(path.starts_with(&dir));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let f = &st.spill.as_ref().unwrap().file;
            let mode = f.metadata().unwrap().permissions().mode();
            assert_eq!(mode & 0o077, 0, "{mode:o}");
            assert!(!path.exists(), "unlinked right after creation");
        }
        drop(st);
        assert!(!path.exists(), "spill file removed with the store");
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn full_spill_file_falls_back_to_eviction() {
        let (mut st, dir) = spilling("full", 100, 20, 30);
        let ids: Vec<u64> = (0..8)
            .map(|i| st.take(0, i, &payload(i)).unwrap())
            .collect();
        let s = st.spill_status();
        assert!(s.exhausted && s.error.is_none());
        assert_eq!((s.spilled, s.disk_bytes), (3, 30));
        assert!(st.total_bytes() <= 20);
        // The three spilled ones stay readable; the next ones were evicted.
        for &id in &ids[..3] {
            assert_eq!(st.get(id).unwrap().data, payload(id));
        }
        for &id in &ids[3..6] {
            assert!(st.get(id).is_none(), "{id} evicted");
        }
        for &id in &ids[6..] {
            assert_eq!(st.get(id).unwrap().data, payload(id));
        }
        drop(st);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn snapshot_larger_than_the_memory_budget_goes_straight_to_disk() {
        let (mut st, dir) = spilling("big", 100, 5, u64::MAX);
        let id = st.take(1, 2, &payload(7)).unwrap();
        assert_eq!(st.total_bytes(), 0);
        assert_eq!(st.get(id).unwrap().data, payload(7));
        // Without spilling it is refused.
        let mut plain = SnapshotStore::with_limits(100, 5);
        assert_eq!(
            plain.take(0, 0, &payload(7)),
            Err(SnapshotOom { bytes: 10 }.into())
        );
        drop(st);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn count_bound_evicts_spilled_snapshots_too() {
        let (mut st, dir) = spilling("count", 3, 15, u64::MAX);
        let ids: Vec<u64> = (0..6)
            .map(|i| st.take(0, i, &payload(i)).unwrap())
            .collect();
        assert_eq!(st.len(), 3);
        assert!(st.get(ids[2]).is_none());
        let kept: Vec<u64> = st.iter().map(|i| i.id).collect();
        assert_eq!(kept, ids[3..]);
        for &id in &ids[3..] {
            assert_eq!(st.get(id).unwrap().data, payload(id));
        }
        drop(st);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn lowering_the_budget_spills_immediately() {
        let (mut st, dir) = spilling("lower", 100, 1000, u64::MAX);
        for i in 0..5 {
            st.take(0, i, &payload(i)).unwrap();
        }
        assert_eq!(st.spill_status().spilled, 0);
        st.set_max_total_bytes(20);
        assert!(st.total_bytes() <= 20);
        assert_eq!(st.spill_status().spilled, 3);
        assert_eq!(st.len(), 5);
        drop(st);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unwritable_spill_dir_reports_and_evicts() {
        let missing = std::env::temp_dir().join(format!(
            "yanju-trace-spill-missing-{}/nope",
            std::process::id()
        ));
        let mut st = SnapshotStore::with_limits(100, 20);
        st.set_spill(Some(SpillConfig {
            dir: missing,
            max_disk_bytes: u64::MAX,
        }));
        let ids: Vec<u64> = (0..4)
            .map(|i| st.take(0, i, &payload(i)).unwrap())
            .collect();
        let s = st.spill_status();
        assert!(s.exhausted && s.error.is_some() && s.path.is_none());
        assert!(st.total_bytes() <= 20);
        assert!(st.get(ids[0]).is_none());
        assert_eq!(st.get(ids[3]).unwrap().data, payload(3));
    }

    #[test]
    fn concurrent_readers_get_their_own_bytes() {
        let (mut st, dir) = spilling("concurrent", 100, 1, u64::MAX);
        let ids: Vec<u64> = (0..32u64)
            .map(|i| st.take(0, i, &vec![i as u8; 4096]).unwrap())
            .collect();
        assert!(st.iter().all(|i| i.on_disk));
        std::thread::scope(|sc| {
            for t in 0..8 {
                let (st, ids) = (&st, &ids);
                sc.spawn(move || {
                    for k in 0..500 {
                        let id = ids[(k * 7 + t) % ids.len()];
                        let snap = st.try_get(id).unwrap().unwrap();
                        assert!(snap.data.iter().all(|&b| b == id as u8), "snapshot {id}");
                    }
                });
            }
        });
        drop(st);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn spill_space_is_reclaimed_once_no_snapshot_lives_on_disk() {
        // Count bound 2 keeps evicting spilled entries; the file must restart
        // instead of exhausting its 50-byte cap after 5 lifetime spills.
        let (mut st, dir) = spilling("reclaim", 2, 10, 50);
        for i in 0..40 {
            st.take(0, i, &payload(i)).unwrap();
        }
        let s = st.spill_status();
        assert!(!s.exhausted, "{s:?}");
        assert!(s.disk_bytes <= 50);
        assert!(s.spilled > 5, "{s:?}");
        for i in st.iter().collect::<Vec<_>>() {
            assert_eq!(st.get(i.id).unwrap().data, payload(i.id));
        }
        drop(st);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn one_oversized_snapshot_does_not_disable_spilling() {
        let (mut st, dir) = spilling("oversized", 100, 10, 100);
        assert_eq!(
            st.take(0, 0, &[1u8; 200]),
            Err(SnapshotOom { bytes: 200 }.into())
        );
        assert!(!st.spill_status().exhausted);
        for i in 0..3 {
            st.take(0, i, &payload(i)).unwrap();
        }
        assert_eq!(st.spill_status().spilled, 2);
        drop(st);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn set_spill_recovers_after_an_error_and_failed_direct_take_evicts_nothing() {
        let bad = std::env::temp_dir().join(format!(
            "yanju-trace-spill-missing2-{}/nope",
            std::process::id()
        ));
        let mut st = SnapshotStore::with_limits(2, 5);
        st.take(0, 0, b"ab").unwrap();
        st.take(0, 1, b"cd").unwrap();
        st.set_spill(Some(SpillConfig {
            dir: bad,
            max_disk_bytes: u64::MAX,
        }));
        // Over the memory budget: straight to disk, which fails.
        let e = st.take(0, 2, &payload(2)).unwrap_err();
        assert!(matches!(e, SnapshotError::Spill { bytes: 10, .. }), "{e}");
        assert!(e.to_string().contains("disk"), "{e}");
        assert_eq!(st.len(), 2, "a refused snapshot evicts nothing");
        assert!(st.spill_status().error.is_some());
        // Pointing at a working directory re-enables spilling.
        let dir = spill_dir("recover");
        st.set_spill(Some(SpillConfig {
            dir: dir.clone(),
            max_disk_bytes: u64::MAX,
        }));
        assert!(st.spill_status().error.is_none() && !st.spill_status().exhausted);
        let id = st.take(0, 3, &payload(3)).unwrap();
        assert_eq!(st.get(id).unwrap().data, payload(3));
        drop(st);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
