//! `source-leaves` conformance suite (ContractManifest row gate:
//! `cargo test -p razel-source --test leaves_conformance`).
//!
//! Drives the shipped raw-leaf node kinds (`FILE_STATE`, `FILE`) in isolation against the reference
//! mocks: `razel-os-api::conformance::FakeSystem` (the os-system fake) + `razel_source::mock`
//! (scripted/recording `DemandContext`s, the read-counting `SpySystem`). Test names are the contract's
//! conformance assertion tokens (`dev-docs/contracts/source-leaves.md`). The over-the-root twin (raw
//! leaves driven by `Diff.changed_leaves` through the real engine: touch-cutoff, add/remove) lives in
//! `razel-host/tests/integration.rs`.
//!
//! Red-first mutants that turn THIS suite red (Canonical Mutant Registry):
//!   - `mutant_file_hashes_stat`        → `digest_and_metadata_fingerprints_not_conflated`
//!   - `mutant_source_absence_as_error` → `source_absence_is_value_not_restart`
//!   - `mutant_read_missing_as_empty`   → `read_missing_file_returns_notfound_not_compute_missing`

use razel_core::{Digest, NodeKey, NodeValue};
use razel_engine_api::{ComputeResult, NodeFunction};
use razel_ids::RootRelativePath;
use razel_os_api::conformance::FakeSystem;
use razel_os_api::HostPath;
use razel_source::mock::{PresetCtx, RecordingCtx, SpySystem};
use razel_source::{
    DirListingFn, DirListingKey, FileFn, FileKey, FileState, FileStateFn, FileStateKey, FileValue,
};
use std::sync::Arc;

fn root() -> HostPath {
    HostPath::new("/root")
}
fn rel(p: &str) -> RootRelativePath {
    RootRelativePath(p.to_string())
}
fn exists_state(len: u64, mtime_nanos: i128) -> NodeValue {
    Arc::new(FileState::Exists { len, mtime_nanos, file_id: 0, is_dir: false })
}

/// REQ-SOURCELEAF-001 (realized half): the raw leaves record NO engine edges — `FILE_STATE` and
/// `DIRECTORY_LISTING` request nothing (they are fed by `Diff.changed_leaves`), and `FILE` requests
/// exactly its own `FILE_STATE`.
#[test]
fn filestate_node_has_no_self_edge() {
    let sys: Arc<FakeSystem> = Arc::new(FakeSystem::new().with_file("/root/a.txt", b"hello"));

    let mut ctx = RecordingCtx::new();
    let fs_key = NodeKey::from_key(&FileStateKey(rel("a.txt")));
    let ComputeResult::Ready(_) = FileStateFn::new(sys.clone(), root()).compute(&fs_key, &mut ctx) else {
        panic!("expected Ready")
    };
    assert!(ctx.recorded.is_empty(), "FILE_STATE is a raw leaf: it must record NO dependency edges");

    let mut ctx = RecordingCtx::new();
    let dl_key = NodeKey::from_key(&DirListingKey(rel("d")));
    let ComputeResult::Ready(_) = DirListingFn::new(sys.clone(), root()).compute(&dl_key, &mut ctx) else {
        panic!("expected Ready")
    };
    assert!(ctx.recorded.is_empty(), "DIRECTORY_LISTING is a raw leaf: it must record NO dependency edges");

    let mut ctx = RecordingCtx::new().with_answer(fs_key.clone(), exists_state(5, 0));
    let f_key = NodeKey::from_key(&FileKey(rel("a.txt")));
    let ComputeResult::Ready(_) = FileFn::new(sys, root()).compute(&f_key, &mut ctx) else {
        panic!("expected Ready")
    };
    assert_eq!(ctx.recorded, vec![fs_key], "FILE requests exactly its own FILE_STATE, nothing else");
}

/// REQ-SOURCELEAF-002: filesystem absence is the VALUE `Nonexistent` — a known source fact, never an
/// error and never evaluator restart-missingness. Killed by `mutant_source_absence_as_error`.
#[test]
fn source_absence_is_value_not_restart() {
    let sys = Arc::new(FakeSystem::new());
    let key = NodeKey::from_key(&FileStateKey(rel("ghost")));
    match FileStateFn::new(sys, root()).compute(&key, &mut PresetCtx { ready: None }) {
        ComputeResult::Ready(v) => {
            assert!(
                matches!(v.as_any().downcast_ref::<FileState>(), Some(FileState::Nonexistent)),
                "absence must be the value Nonexistent"
            );
        }
        ComputeResult::Missing { .. } => panic!("absence must NOT be evaluator restart-missingness"),
        _ => panic!("absence must be a VALUE (Ready), not an error/reset"),
    }
}

/// REQ-SOURCELEAF-002 (byte-read half; the REQ-FILESYSTEM-004 probe fail-closed law realized at the
/// leaf): a byte read of a path whose state said Exists but which is absent at read time MUST surface a
/// typed loud error — never `ComputeResult::Missing`, never a silent empty value. v1 carries it as
/// `razel_core::Error` (the `SourceReadError` vocabulary is deferred with the probe split; see the
/// contract's reconcile note). Killed by `mutant_read_missing_as_empty`.
#[test]
fn read_missing_file_returns_notfound_not_compute_missing() {
    let sys = Arc::new(FakeSystem::new()); // no file at /root/gone.txt
    let key = NodeKey::from_key(&FileKey(rel("gone.txt")));
    let mut ctx = PresetCtx { ready: Some(exists_state(5, 0)) }; // state claims Exists; read will fail
    match FileFn::new(sys, root()).compute(&key, &mut ctx) {
        ComputeResult::Error(_) => {} // typed, loud — correct
        ComputeResult::Missing { .. } => panic!("a failed byte read must NOT be evaluator missingness"),
        ComputeResult::Ready(v) => {
            let fv = v.as_any().downcast_ref::<FileValue>().unwrap();
            panic!("a failed byte read must NOT absorb into a value (got exists={} content={:?})", fv.exists, fv.content)
        }
        _ => panic!("expected a typed Error arm"),
    }
}

/// REQ-SOURCELEAF-006 / REQ-FILESYSTEM-003: stat-level nodes never read file bytes — `FILE_STATE` and
/// `DIRECTORY_LISTING` observe identity via stat/list only. Witnessed by the read-counting `SpySystem`.
#[test]
fn filestate_lstat_does_not_read_file_bytes() {
    let inner: Arc<dyn razel_os_api::System> =
        Arc::new(FakeSystem::new().with_file("/root/a.txt", b"hello").with_file("/root/d/x.txt", b"x"));
    let spy = Arc::new(SpySystem::new(inner));

    let fs_key = NodeKey::from_key(&FileStateKey(rel("a.txt")));
    let ComputeResult::Ready(_) =
        FileStateFn::new(spy.clone(), root()).compute(&fs_key, &mut PresetCtx { ready: None })
    else {
        panic!("expected Ready")
    };
    assert_eq!(spy.reads(), 0, "FILE_STATE must observe stat identity WITHOUT reading bytes");

    let dl_key = NodeKey::from_key(&DirListingKey(rel("d")));
    let ComputeResult::Ready(_) =
        DirListingFn::new(spy.clone(), root()).compute(&dl_key, &mut PresetCtx { ready: None })
    else {
        panic!("expected Ready")
    };
    assert_eq!(spy.reads(), 0, "DIRECTORY_LISTING must list + stat WITHOUT reading bytes");
}

/// REQ-SOURCELEAF-006: FILE's digest is over CONTENT only — stat identity (mtime) must not leak into
/// it, so a touch (same bytes, new mtime) yields the SAME FileValue and the engine's value-equality
/// cutoff holds. Killed by `mutant_file_hashes_stat` (the digest/metadata conflation).
#[test]
fn digest_and_metadata_fingerprints_not_conflated() {
    let sys = Arc::new(FakeSystem::new().with_file("/root/a.txt", b"hello"));
    let key = NodeKey::from_key(&FileKey(rel("a.txt")));
    let f = FileFn::new(sys, root());

    let digest_at = |mtime: i128| -> Digest {
        let mut ctx = PresetCtx { ready: Some(exists_state(5, mtime)) };
        let ComputeResult::Ready(v) = f.compute(&key, &mut ctx) else { panic!("expected Ready") };
        v.as_any().downcast_ref::<FileValue>().unwrap().content
    };

    let d1 = digest_at(100);
    let d2 = digest_at(999_999); // a "touch": same bytes, different stat identity
    assert_eq!(d1, Digest::of(b"hello"), "FILE digest is Digest::of(content bytes), nothing else");
    assert_eq!(d1, d2, "stat identity (mtime) must NOT be folded into the content digest");
}
