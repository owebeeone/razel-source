//! Unit gate for the source node-kinds — tests each `NodeFunction::compute` in ISOLATION (a mock
//! `DemandContext` + the read-only `FakeSystem` from `os-api`). The end-to-end incremental story (touch →
//! cutoff over the real `Engine`) lives in `razel-host`'s integration test — `razel-source` may not depend
//! on an engine impl, so it cannot drive restart here. This proves the node LOGIC; the engine proves the
//! incrementality (G1a).

use razel_core::{Digest, NodeKey, NodeValue};
use razel_engine_api::{ComputeResult, Demand, DemandContext, NodeFunction};
use razel_ids::RootRelativePath;
use razel_os_api::conformance::FakeSystem;
use razel_os_api::HostPath;
use razel_source::{FileFn, FileKey, FileState, FileStateFn, FileStateKey, FileValue};
use std::sync::Arc;

fn root() -> HostPath { HostPath::new("/root") }
fn rel(p: &str) -> RootRelativePath { RootRelativePath(p.to_string()) }

/// A `DemandContext` that answers every request with a preset outcome (`Some(v)` → Ready, `None` → Missing).
struct PresetCtx {
    ready: Option<NodeValue>,
}
impl DemandContext for PresetCtx {
    fn request(&mut self, _key: &NodeKey) -> Demand {
        match &self.ready {
            Some(v) => Demand::Ready(v.clone()),
            None => Demand::Missing,
        }
    }
    fn request_group(&mut self, keys: &[NodeKey]) -> Vec<Demand> {
        keys.iter().map(|_| match &self.ready {
            Some(v) => Demand::Ready(v.clone()),
            None => Demand::Missing,
        }).collect()
    }
}

#[test]
fn file_state_reflects_present_file() {
    let sys = Arc::new(FakeSystem::new().with_file("/root/a.txt", b"hello"));
    let f = FileStateFn::new(sys, root());
    let key = NodeKey::from_key(&FileStateKey(rel("a.txt")));
    let ComputeResult::Ready(v) = f.compute(&key, &mut PresetCtx { ready: None }) else { panic!("expected Ready") };
    assert!(matches!(v.as_any().downcast_ref::<FileState>(), Some(FileState::Exists { len: 5, is_dir: false, .. })));
}

#[test]
fn file_state_missing_is_nonexistent_not_error() {
    let sys = Arc::new(FakeSystem::new());
    let f = FileStateFn::new(sys, root());
    let key = NodeKey::from_key(&FileStateKey(rel("ghost")));
    let ComputeResult::Ready(v) = f.compute(&key, &mut PresetCtx { ready: None }) else { panic!("a missing file must be a VALUE, not an error/Missing") };
    assert!(matches!(v.as_any().downcast_ref::<FileState>(), Some(FileState::Nonexistent)));
}

#[test]
fn file_value_digests_content_when_present() {
    let sys = Arc::new(FakeSystem::new().with_file("/root/a.txt", b"hello"));
    let f = FileFn::new(sys, root());
    let key = NodeKey::from_key(&FileKey(rel("a.txt")));
    let state: NodeValue = Arc::new(FileState::Exists { len: 5, mtime_nanos: 0, file_id: 0, is_dir: false });
    let ComputeResult::Ready(v) = f.compute(&key, &mut PresetCtx { ready: Some(state) }) else { panic!("expected Ready") };
    let fv = v.as_any().downcast_ref::<FileValue>().unwrap();
    assert!(fv.exists);
    assert_eq!(fv.content, Digest::of(b"hello"), "FILE digest is over CONTENT, not stat");
}

#[test]
fn file_value_propagates_missing_dep() {
    let sys = Arc::new(FakeSystem::new().with_file("/root/a.txt", b"hello"));
    let f = FileFn::new(sys, root());
    let key = NodeKey::from_key(&FileKey(rel("a.txt")));
    assert!(
        matches!(f.compute(&key, &mut PresetCtx { ready: None }), ComputeResult::Missing { .. }),
        "FILE must propagate Missing when FILE_STATE is not ready"
    );
}

#[test]
fn file_value_nonexistent_when_state_absent() {
    let sys = Arc::new(FakeSystem::new());
    let f = FileFn::new(sys, root());
    let key = NodeKey::from_key(&FileKey(rel("ghost")));
    let state: NodeValue = Arc::new(FileState::Nonexistent);
    let ComputeResult::Ready(v) = f.compute(&key, &mut PresetCtx { ready: Some(state) }) else { panic!("expected Ready") };
    assert!(!v.as_any().downcast_ref::<FileValue>().unwrap().exists);
}
