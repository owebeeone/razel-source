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

pub const FILE_STATE: KindId = KindId(10);
pub const FILE: KindId = KindId(11);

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
    fn host(&self, rel: &RootRelativePath) -> HostPath { HostPath::new(format!("{}/{}", self.root.as_str(), rel.0)) }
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
            Err(OsError::NotFound { .. }) => ComputeResult::Ready(Arc::new(FileState::Nonexistent)),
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
    fn host(&self, rel: &RootRelativePath) -> HostPath { HostPath::new(format!("{}/{}", self.root.as_str(), rel.0)) }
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
                Err(e) => ComputeResult::Error(map_os(e)),
            },
        }
    }
}

/// Register both source node-kinds on an engine over `sys` rooted at `root`. The composition root calls this
/// with its concrete `Engine` (coerced to `&mut dyn DemandEngine`) — `razel-source` never names an impl.
pub fn register_source_kinds(engine: &mut dyn DemandEngine, sys: Arc<dyn System>, root: HostPath) {
    engine.register(FILE_STATE, Box::new(FileStateFn::new(sys.clone(), root.clone())));
    engine.register(FILE, Box::new(FileFn::new(sys, root)));
}
