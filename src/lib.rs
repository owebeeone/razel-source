//! `razel-source` — the source-graph foundation node-kinds, the bottom of the Bazel-surface map:
//!   * `FILE_STATE` — a LEAF that reflects a path's stat identity (or its absence). It reads the OS directly
//!     (no deps) and is the `Diff.changed_leaves` entry point. Its value carries NO content digest —
//!     stat ≠ content (REQ-SYSTEM-013).
//!   * `FILE` — depends on `FILE_STATE`; if the file exists it reads the bytes and yields a CONTENT digest.
//!     So a *touch* (mtime change, same bytes) re-stats + re-reads but the content digest is unchanged →
//!     the engine's value-equality early cutoff stops propagation. Content ≠ stat is the whole point.
//!
//! Build-domain logic keyed by LOGICAL paths (`razel-ids::RootRelativePath`) — host paths stay at the OS
//! edge. Depends on the APIs + spine only; the engine/OS IMPLs are wired by a composition root (`razel-host`).

use razel_core::{Digest, Key, KindId, NodeKey, Value, ValuePolicy};
use razel_engine_api::{ComputeResult, Demand, DemandContext, DemandEngine, NodeFunction};
use razel_ids::RootRelativePath;
use razel_os_api::{FileKind, HostPath, OsError, System};
use std::any::Any;
use std::sync::Arc;

pub mod mock;

pub const FILE_STATE: KindId = KindId(10);
pub const FILE: KindId = KindId(11);
pub const DIRECTORY_LISTING: KindId = KindId(12);
pub const GLOB: KindId = KindId(13);

// ──────────────── keys (logical, root-relative paths; never host paths) ────────────────
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct FileStateKey(pub RootRelativePath);
impl Key for FileStateKey {
    fn kind(&self) -> KindId { FILE_STATE }
    fn encode(&self) -> Vec<u8> { self.0 .0.clone().into_bytes() }
}
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct FileKey(pub RootRelativePath);
impl Key for FileKey {
    fn kind(&self) -> KindId { FILE }
    fn encode(&self) -> Vec<u8> { self.0 .0.clone().into_bytes() }
}

fn rel_of(key: &NodeKey) -> RootRelativePath {
    RootRelativePath(String::from_utf8(key.canonical().to_vec()).expect("node-key path must be utf-8"))
}

/// Map a logical root-relative path to a host path. The empty path is the root itself — joining with `/`
/// would make `<root>/`, whose trailing slash breaks prefix-scan `list_dir` (the root-package glob bug).
/// `pub` so sibling logic crates (e.g. `razel-load`) reuse the same guarded join rather than re-derive it.
pub fn join_root(root: &HostPath, rel: &RootRelativePath) -> HostPath {
    if rel.0.is_empty() {
        root.clone()
    } else {
        HostPath::new(format!("{}/{}", root.as_str(), rel.0))
    }
}

// ──────────────── values ────────────────
/// FILE_STATE value: the file's stat identity, or its absence. Deliberately NO content digest.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum FileState {
    Nonexistent,
    Exists { len: u64, mtime_nanos: i128, file_id: u64, is_dir: bool },
}
impl FileState {
    fn id_bytes(&self) -> Vec<u8> {
        match self {
            FileState::Nonexistent => vec![0xFF],
            FileState::Exists { len, mtime_nanos, file_id, is_dir } => {
                let mut b = Vec::with_capacity(26);
                b.push(if *is_dir { 1 } else { 0 });
                b.extend_from_slice(&len.to_be_bytes());
                b.extend_from_slice(&mtime_nanos.to_be_bytes());
                b.extend_from_slice(&file_id.to_be_bytes());
                b
            }
        }
    }
}
impl Value for FileState {
    fn policy(&self) -> ValuePolicy {
        ValuePolicy { comparable: true, always_dirty: false, shareable: true, serializable: true, process_local: false }
    }
    fn value_eq(&self, other: &dyn Value) -> bool {
        other.as_any().downcast_ref::<FileState>().is_some_and(|o| o == self)
    }
    fn content_digest(&self) -> Digest { Digest::of(&self.id_bytes()) }
    fn as_any(&self) -> &dyn Any { self }
}

/// FILE value: existence + a CONTENT digest (computed by reading bytes, never derived from stat).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FileValue {
    pub exists: bool,
    pub content: Digest,
}
impl Value for FileValue {
    fn policy(&self) -> ValuePolicy {
        ValuePolicy { comparable: true, always_dirty: false, shareable: true, serializable: true, process_local: false }
    }
    fn value_eq(&self, other: &dyn Value) -> bool {
        other.as_any().downcast_ref::<FileValue>().is_some_and(|o| o == self)
    }
    fn content_digest(&self) -> Digest { self.content }
    fn as_any(&self) -> &dyn Any { self }
}

// ──────────────── node functions ────────────────
fn map_os(e: OsError) -> razel_core::Error {
    // NotFound is handled as a VALUE (Nonexistent) by the caller; anything else is a real, loud failure.
    razel_core::Error::Invalid { what: "os".into(), detail: format!("{e:?}") }
}

/// `FILE_STATE`: stat the path. A missing path is the VALUE `Nonexistent` (not an error); other OS errors
/// are loud. Requests nothing — it's a leaf fed by `Diff.changed_leaves`.
pub struct FileStateFn {
    sys: Arc<dyn System>,
    root: HostPath,
}
impl FileStateFn {
    pub fn new(sys: Arc<dyn System>, root: HostPath) -> Self { Self { sys, root } }
    fn host(&self, rel: &RootRelativePath) -> HostPath { join_root(&self.root, rel) }
}
impl NodeFunction for FileStateFn {
    fn compute(&self, key: &NodeKey, _ctx: &mut dyn DemandContext) -> ComputeResult {
        let rel = rel_of(key);
        match self.sys.stat(&self.host(&rel)) {
            Ok(m) => ComputeResult::Ready(Arc::new(FileState::Exists {
                len: m.len,
                mtime_nanos: m.mtime_nanos,
                file_id: m.file_id,
                is_dir: matches!(m.kind, FileKind::Dir),
            })),
            Err(e @ OsError::NotFound { .. }) => {
                if cfg!(feature = "mutant_source_absence_as_error") {
                    // MUTANT: absence leaks as a loud error instead of the VALUE `Nonexistent` —
                    // turns `source_absence_is_value_not_restart` RED (REQ-SOURCELEAF-002).
                    ComputeResult::Error(map_os(e))
                } else {
                    ComputeResult::Ready(Arc::new(FileState::Nonexistent))
                }
            }
            Err(e) => ComputeResult::Error(map_os(e)),
        }
    }
}

/// `FILE`: depends on `FILE_STATE`; reads content and yields a content digest for existing regular files.
pub struct FileFn {
    sys: Arc<dyn System>,
    root: HostPath,
}
impl FileFn {
    pub fn new(sys: Arc<dyn System>, root: HostPath) -> Self { Self { sys, root } }
    fn host(&self, rel: &RootRelativePath) -> HostPath { join_root(&self.root, rel) }
}
impl NodeFunction for FileFn {
    fn compute(&self, key: &NodeKey, ctx: &mut dyn DemandContext) -> ComputeResult {
        let rel = rel_of(key);
        let fs_key = NodeKey::from_key(&FileStateKey(rel.clone()));
        let state = match ctx.request(&fs_key) {
            Demand::Missing => return ComputeResult::Missing { recorded_dep_keys: vec![fs_key] },
            Demand::Ready(v) => v,
        };
        let st = match state.as_any().downcast_ref::<FileState>() {
            Some(s) => s,
            None => return ComputeResult::Error(razel_core::Error::Invalid {
                what: "FILE_STATE value".into(),
                detail: "dependency was not a FileState".into(),
            }),
        };
        match st {
            FileState::Nonexistent => ComputeResult::Ready(Arc::new(FileValue { exists: false, content: Digest::of(&[]) })),
            FileState::Exists { is_dir: true, .. } => {
                ComputeResult::Ready(Arc::new(FileValue { exists: true, content: Digest::of(b"<dir>") }))
            }
            FileState::Exists { mtime_nanos, .. } => match self.sys.read(&self.host(&rel)) {
                Ok(bytes) => {
                    let content = if cfg!(feature = "mutant_file_hashes_stat") {
                        // MUTANT: fold the stat's mtime into the content digest → a touch wrongly changes FILE.
                        let mut b = bytes.clone();
                        b.extend_from_slice(&mtime_nanos.to_be_bytes());
                        Digest::of(&b)
                    } else {
                        Digest::of(&bytes)
                    };
                    ComputeResult::Ready(Arc::new(FileValue { exists: true, content }))
                }
                Err(e) => {
                    if cfg!(feature = "mutant_read_missing_as_empty") && matches!(e, OsError::NotFound { .. }) {
                        // MUTANT: a byte-read of an absent path absorbs into "exists, empty content"
                        // instead of a typed loud error — turns
                        // `read_missing_file_returns_notfound_not_compute_missing` RED
                        // (REQ-SOURCELEAF-002; the REQ-FILESYSTEM-004 probe fail-closed law).
                        ComputeResult::Ready(Arc::new(FileValue { exists: true, content: Digest::of(&[]) }))
                    } else {
                        ComputeResult::Error(map_os(e))
                    }
                }
            },
        }
    }
}

// ──────────────── DIRECTORY_LISTING + GLOB (the next layer up) ────────────────
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct DirListingKey(pub RootRelativePath);
impl Key for DirListingKey {
    fn kind(&self) -> KindId { DIRECTORY_LISTING }
    fn encode(&self) -> Vec<u8> { self.0 .0.clone().into_bytes() }
}
/// Key for a single-directory glob: the directory + a wildcard pattern (`*` supported).
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct GlobKey {
    pub dir: RootRelativePath,
    pub pattern: String,
}
impl Key for GlobKey {
    fn kind(&self) -> KindId { GLOB }
    fn encode(&self) -> Vec<u8> {
        let mut b = self.dir.0.clone().into_bytes();
        b.push(0); // NUL separator — neither a path nor a pattern contains it
        b.extend_from_slice(self.pattern.as_bytes());
        b
    }
}
fn decode_glob(key: &NodeKey) -> (RootRelativePath, String) {
    let raw = key.canonical();
    let split = raw.iter().position(|&b| b == 0).expect("glob key has a NUL separator");
    let dir = String::from_utf8(raw[..split].to_vec()).expect("utf-8 dir");
    let pattern = String::from_utf8(raw[split + 1..].to_vec()).expect("utf-8 pattern");
    (RootRelativePath(dir), pattern)
}

/// DIRECTORY_LISTING value: the directory's entries as sorted `(name, is_dir)` — names + kinds, NO content.
/// A file's content changing does not change this value, so a glob over it is naturally insulated.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DirListing(pub Vec<(String, bool)>);
impl Value for DirListing {
    fn policy(&self) -> ValuePolicy {
        ValuePolicy { comparable: true, always_dirty: false, shareable: true, serializable: true, process_local: false }
    }
    fn value_eq(&self, other: &dyn Value) -> bool {
        other.as_any().downcast_ref::<DirListing>().is_some_and(|o| o == self)
    }
    fn content_digest(&self) -> Digest {
        let mut b = Vec::new();
        for (n, d) in &self.0 {
            b.push(if *d { 1 } else { 0 });
            b.extend_from_slice(n.as_bytes());
            b.push(0);
        }
        Digest::of(&b)
    }
    fn as_any(&self) -> &dyn Any { self }
}

/// GLOB value: the sorted root-relative paths of the matched files.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GlobMatch(pub Vec<String>);
impl Value for GlobMatch {
    fn policy(&self) -> ValuePolicy {
        ValuePolicy { comparable: true, always_dirty: false, shareable: true, serializable: true, process_local: false }
    }
    fn value_eq(&self, other: &dyn Value) -> bool {
        other.as_any().downcast_ref::<GlobMatch>().is_some_and(|o| o == self)
    }
    fn content_digest(&self) -> Digest { Digest::of(self.0.join("\0").as_bytes()) }
    fn as_any(&self) -> &dyn Any { self }
}

/// Minimal wildcard matcher: `*` matches any run (incl. empty); every other byte is literal. No `?`/`**`.
pub fn glob_match(pat: &[u8], s: &[u8]) -> bool {
    let (mut p, mut t) = (0usize, 0usize);
    let (mut star, mut mark) = (None, 0usize);
    while t < s.len() {
        // Check the wildcard BEFORE literal equality: a '*' in the pattern is always a wildcard, even when
        // the name byte is itself a literal '*' (0x2a) — otherwise the backtrack anchor is never set.
        if p < pat.len() && pat[p] == b'*' {
            star = Some(p);
            mark = t;
            p += 1;
        } else if p < pat.len() && pat[p] == s[t] {
            p += 1;
            t += 1;
        } else if let Some(sp) = star {
            p = sp + 1;
            mark += 1;
            t = mark;
        } else {
            return false;
        }
    }
    while p < pat.len() && pat[p] == b'*' {
        p += 1;
    }
    p == pat.len()
}

/// `DIRECTORY_LISTING`: a leaf that lists a directory (`list_dir` + stat each entry for its kind). A missing
/// directory is the empty listing (not an error). Invalidated by `Diff` when the dir's entry set changes.
pub struct DirListingFn {
    sys: Arc<dyn System>,
    root: HostPath,
}
impl DirListingFn {
    pub fn new(sys: Arc<dyn System>, root: HostPath) -> Self { Self { sys, root } }
    fn host(&self, rel: &RootRelativePath) -> HostPath { join_root(&self.root, rel) }
}
impl NodeFunction for DirListingFn {
    fn compute(&self, key: &NodeKey, _ctx: &mut dyn DemandContext) -> ComputeResult {
        let rel = rel_of(key);
        let dir_host = self.host(&rel);
        let frags = match self.sys.list_dir(&dir_host) {
            Ok(f) => f,
            Err(OsError::NotFound { .. }) => return ComputeResult::Ready(Arc::new(DirListing(Vec::new()))),
            Err(e) => return ComputeResult::Error(map_os(e)),
        };
        let mut entries: Vec<(String, bool)> = Vec::with_capacity(frags.len());
        for frag in &frags {
            let entry_host = dir_host.join(frag); // reuse the OS seam's join (don't re-format the separator)
            match self.sys.stat(&entry_host) {
                Ok(m) => entries.push((frag.as_str().to_string(), matches!(m.kind, FileKind::Dir))),
                Err(OsError::NotFound { .. }) => continue, // raced away between listing and stat
                Err(e) => return ComputeResult::Error(map_os(e)),
            }
        }
        entries.sort();
        ComputeResult::Ready(Arc::new(DirListing(entries)))
    }
}

/// `GLOB`: depends on `DIRECTORY_LISTING(dir)` only (NOT on file content), filters entries by the pattern
/// and to regular files, and yields their sorted root-relative paths.
pub struct GlobFn;
impl NodeFunction for GlobFn {
    fn compute(&self, key: &NodeKey, ctx: &mut dyn DemandContext) -> ComputeResult {
        let (dir, pattern) = decode_glob(key);
        let dl_key = NodeKey::from_key(&DirListingKey(dir.clone()));
        let listing = match ctx.request(&dl_key) {
            Demand::Missing => return ComputeResult::Missing { recorded_dep_keys: vec![dl_key] },
            Demand::Ready(v) => v,
        };
        let dl = match listing.as_any().downcast_ref::<DirListing>() {
            Some(d) => d,
            None => return ComputeResult::Error(razel_core::Error::Invalid {
                what: "DIRECTORY_LISTING value".into(),
                detail: "dependency was not a DirListing".into(),
            }),
        };
        let pat = pattern.as_bytes();
        let mut matched: Vec<String> = dl.0.iter()
            .filter(|(name, is_dir)| !*is_dir && glob_match(pat, name.as_bytes()))
            .map(|(name, _)| if dir.0.is_empty() { name.clone() } else { format!("{}/{}", dir.0, name) })
            .collect();
        if cfg!(feature = "mutant_glob_depends_on_content") {
            // MUTANT: the glob wrongly demands each match's FILE content — the insulation break; a
            // content-only edit now re-runs the glob. Turns `glob_value_derives_from_listings_not_content`
            // (unit) and razel-host's `content_change_does_not_disturb_glob` RED (REQ-SOURCE-002).
            for m in &matched {
                let fk = NodeKey::from_key(&FileKey(RootRelativePath(m.clone())));
                if let Demand::Missing = ctx.request(&fk) {
                    return ComputeResult::Missing { recorded_dep_keys: vec![fk] };
                }
            }
        }
        if cfg!(feature = "mutant_glob_unsorted_matches") {
            // MUTANT: skip the deterministic output sort — turns `glob_matches_deterministic_order` RED
            // (REQ-SOURCE-005).
        } else {
            matched.sort();
        }
        ComputeResult::Ready(Arc::new(GlobMatch(matched)))
    }
}

/// Register the source node-kinds on an engine over `sys` rooted at `root`. The composition root calls this
/// with its concrete `Engine` (coerced to `&mut dyn DemandEngine`) — `razel-source` never names an impl.
pub fn register_source_kinds(engine: &mut dyn DemandEngine, sys: Arc<dyn System>, root: HostPath) {
    engine.register(FILE_STATE, Box::new(FileStateFn::new(sys.clone(), root.clone())));
    engine.register(FILE, Box::new(FileFn::new(sys.clone(), root.clone())));
    engine.register(DIRECTORY_LISTING, Box::new(DirListingFn::new(sys, root)));
    engine.register(GLOB, Box::new(GlobFn));
}
