//! `razel-source::mock` — the SOURCE rows' reference mocks (ContractManifest: Mock path for
//! `source-leaves` / `source-graph`). The node functions in `lib.rs` are the traits-under-test; these mocks
//! supply the two seams the conformance suites (`tests/leaves_conformance.rs`, `tests/glob_conformance.rs`)
//! need to drive them in isolation: a scripted `DemandContext` and instrumented/broken `System`s. The
//! filesystem side pairs with `razel-os-api::conformance::FakeSystem` (the os-system reference fake).
//!
//! Red-first mutants (Canonical Mutant Registry; NEVER enable in a real build — all live in `lib.rs`):
//!   - `mutant_file_hashes_stat` — FILE folds the stat mtime into its content digest, so
//!     `digest_and_metadata_fingerprints_not_conflated` (and razel-host's touch-cutoff) go RED.
//!   - `mutant_source_absence_as_error` — FILE_STATE turns absence into a loud error, so
//!     `source_absence_is_value_not_restart` goes RED.
//!   - `mutant_read_missing_as_empty` — FILE absorbs a byte-read of an absent path into "exists, empty
//!     content", so `read_missing_file_returns_notfound_not_compute_missing` goes RED.
//!   - `mutant_glob_depends_on_content` — GLOB demands each match's FILE content, so
//!     `glob_value_derives_from_listings_not_content` (and razel-host's glob insulation) go RED.
//!   - `mutant_glob_unsorted_matches` — GLOB skips its output sort, so
//!     `glob_matches_deterministic_order` goes RED.

use razel_core::{NodeKey, NodeValue};
use razel_engine_api::{Demand, DemandContext};
use razel_os_api::{
    EnvName, ExitStatus, HostPath, Metadata, OsError, OsPathFragment, OsPathPolicy, OsValue, ProcessSpec,
    RawSymlinkTarget, System,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

// ──────────────── Scripted DemandContexts ────────────────

/// Answers EVERY request with one preset outcome (`Some(v)` → Ready, `None` → Missing).
pub struct PresetCtx {
    pub ready: Option<NodeValue>,
}
impl DemandContext for PresetCtx {
    fn request(&mut self, _key: &NodeKey) -> Demand {
        match &self.ready {
            Some(v) => Demand::Ready(v.clone()),
            None => Demand::Missing,
        }
    }
    fn request_group(&mut self, keys: &[NodeKey]) -> Vec<Demand> {
        keys.iter()
            .map(|_| match &self.ready {
                Some(v) => Demand::Ready(v.clone()),
                None => Demand::Missing,
            })
            .collect()
    }
    fn register_dep(&mut self, _key: &NodeKey) {}
}

/// Records every requested/registered key (the dependency-edge witness) and answers from a scripted
/// key→value table; unscripted keys answer `Missing`. This is how the suites PROVE which edges a node
/// does — and does not — take (`filestate_node_has_no_self_edge`,
/// `glob_value_derives_from_listings_not_content`).
#[derive(Default)]
pub struct RecordingCtx {
    answers: Vec<(NodeKey, NodeValue)>,
    pub recorded: Vec<NodeKey>,
}
impl RecordingCtx {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_answer(mut self, key: NodeKey, value: NodeValue) -> Self {
        self.answers.push((key, value));
        self
    }
}
impl DemandContext for RecordingCtx {
    fn request(&mut self, key: &NodeKey) -> Demand {
        self.recorded.push(key.clone());
        match self.answers.iter().find(|(k, _)| k == key) {
            Some((_, v)) => Demand::Ready(v.clone()),
            None => Demand::Missing,
        }
    }
    fn request_group(&mut self, keys: &[NodeKey]) -> Vec<Demand> {
        keys.iter().map(|k| self.request(k)).collect()
    }
    fn register_dep(&mut self, key: &NodeKey) {
        self.recorded.push(key.clone());
    }
}

// ──────────────── Instrumented / broken Systems ────────────────

/// Delegates to an inner `System`, counting byte reads — the witness for
/// `filestate_lstat_does_not_read_file_bytes` (stat-level nodes must NEVER read content).
pub struct SpySystem {
    inner: Arc<dyn System>,
    reads: AtomicUsize,
}
impl SpySystem {
    pub fn new(inner: Arc<dyn System>) -> Self {
        Self { inner, reads: AtomicUsize::new(0) }
    }
    pub fn reads(&self) -> usize {
        self.reads.load(Ordering::SeqCst)
    }
}
impl System for SpySystem {
    fn read(&self, p: &HostPath) -> Result<Vec<u8>, OsError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.read(p)
    }
    fn write_atomic(&self, p: &HostPath, bytes: &[u8]) -> Result<(), OsError> {
        self.inner.write_atomic(p, bytes)
    }
    fn exists(&self, p: &HostPath) -> Result<bool, OsError> {
        self.inner.exists(p)
    }
    fn stat(&self, p: &HostPath) -> Result<Metadata, OsError> {
        self.inner.stat(p)
    }
    fn lstat(&self, p: &HostPath) -> Result<Metadata, OsError> {
        self.inner.lstat(p)
    }
    fn list_dir(&self, p: &HostPath) -> Result<Vec<OsPathFragment>, OsError> {
        self.inner.list_dir(p)
    }
    fn read_link(&self, p: &HostPath) -> Result<RawSymlinkTarget, OsError> {
        self.inner.read_link(p)
    }
    fn canonicalize(&self, p: &HostPath) -> Result<HostPath, OsError> {
        self.inner.canonicalize(p)
    }
    fn raw_env(&self, name: &EnvName) -> Option<OsValue> {
        self.inner.raw_env(name)
    }
    fn spawn(&self, spec: &ProcessSpec) -> Result<ExitStatus, OsError> {
        self.inner.spawn(spec)
    }
    fn path_policy(&self) -> &dyn OsPathPolicy {
        self.inner.path_policy()
    }
}

/// Every filesystem observation fails with a NON-NotFound I/O error — the fixture for
/// `io_error_is_typed_not_empty` (an I/O failure must surface as a typed error, never an empty value).
pub struct BrokenSystem {
    policy: BrokenPolicy,
}
struct BrokenPolicy;
impl OsPathPolicy for BrokenPolicy {
    fn canonicalize_alias(&self, p: &HostPath) -> HostPath {
        p.clone()
    }
    fn normalize_fragment(&self, raw: &str) -> Result<OsPathFragment, OsError> {
        Ok(OsPathFragment::new_unchecked(raw))
    }
}
impl BrokenSystem {
    pub fn new() -> Self {
        Self { policy: BrokenPolicy }
    }
    fn io(&self) -> OsError {
        OsError::Io { detail: "BrokenSystem: injected I/O failure".into() }
    }
}
impl Default for BrokenSystem {
    fn default() -> Self {
        Self::new()
    }
}
impl System for BrokenSystem {
    fn read(&self, _p: &HostPath) -> Result<Vec<u8>, OsError> {
        Err(self.io())
    }
    fn write_atomic(&self, _p: &HostPath, _bytes: &[u8]) -> Result<(), OsError> {
        Err(self.io())
    }
    fn exists(&self, _p: &HostPath) -> Result<bool, OsError> {
        Err(self.io())
    }
    fn stat(&self, _p: &HostPath) -> Result<Metadata, OsError> {
        Err(self.io())
    }
    fn lstat(&self, _p: &HostPath) -> Result<Metadata, OsError> {
        Err(self.io())
    }
    fn list_dir(&self, _p: &HostPath) -> Result<Vec<OsPathFragment>, OsError> {
        Err(self.io())
    }
    fn read_link(&self, _p: &HostPath) -> Result<RawSymlinkTarget, OsError> {
        Err(self.io())
    }
    fn canonicalize(&self, _p: &HostPath) -> Result<HostPath, OsError> {
        Err(self.io())
    }
    fn raw_env(&self, _name: &EnvName) -> Option<OsValue> {
        None
    }
    fn spawn(&self, _spec: &ProcessSpec) -> Result<ExitStatus, OsError> {
        Err(self.io())
    }
    fn path_policy(&self) -> &dyn OsPathPolicy {
        &self.policy
    }
}
