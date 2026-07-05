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
use razel_source::{
    glob_match, DirListing, DirListingFn, DirListingKey, FileFn, FileKey, FileState, FileStateFn,
    FileStateKey, FileValue, GlobFn, GlobKey, GlobMatch,
};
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
    fn register_dep(&mut self, _key: &NodeKey) {}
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

#[test]
fn dir_listing_reflects_entries() {
    let sys = Arc::new(FakeSystem::new().with_file("/root/d/a.txt", b"x").with_file("/root/d/b.rs", b"y"));
    let f = DirListingFn::new(sys, root());
    let key = NodeKey::from_key(&DirListingKey(rel("d")));
    let ComputeResult::Ready(v) = f.compute(&key, &mut PresetCtx { ready: None }) else { panic!("expected Ready") };
    let dl = v.as_any().downcast_ref::<DirListing>().unwrap();
    assert_eq!(dl.0, vec![("a.txt".to_string(), false), ("b.rs".to_string(), false)], "sorted (name, is_dir) entries");
}

#[test]
fn glob_filters_by_pattern_and_excludes_dirs() {
    let key = NodeKey::from_key(&GlobKey { dir: rel("d"), pattern: "*.txt".into() });
    // listing has a matching file (a.txt), a wrong-ext file (b.rs), a non-matching dir (sub),
    // and a DIRECTORY named like a match (c.txt) — which must be excluded (files only).
    let listing: NodeValue = Arc::new(DirListing(vec![
        ("a.txt".into(), false),
        ("b.rs".into(), false),
        ("sub".into(), true),
        ("c.txt".into(), true),
    ]));
    let ComputeResult::Ready(v) = GlobFn.compute(&key, &mut PresetCtx { ready: Some(listing) }) else { panic!("expected Ready") };
    let gm = v.as_any().downcast_ref::<GlobMatch>().unwrap();
    assert_eq!(gm.0, vec!["d/a.txt".to_string()], "matches *.txt files only; the c.txt DIR is excluded");
}

#[test]
fn glob_propagates_missing_listing() {
    let key = NodeKey::from_key(&GlobKey { dir: rel("d"), pattern: "*".into() });
    assert!(
        matches!(GlobFn.compute(&key, &mut PresetCtx { ready: None }), ComputeResult::Missing { .. }),
        "GLOB must propagate Missing when its DIRECTORY_LISTING is not ready"
    );
}

#[test]
fn glob_pattern_star_is_wildcard_even_against_a_literal_star_name() {
    // A pattern '*' must stay a wildcard even when the NAME byte is itself '*' (0x2a, a legal filename byte).
    assert!(glob_match(b"*", b"*scratch"));
    assert!(glob_match(b"a*", b"a*b"));
    assert!(glob_match(b"*.txt", b"*weird.txt"));
    assert!(!glob_match(b"a*", b"b")); // control: still rejects a real non-match
    // …and a file literally named "*scratch" is included by glob(["*"]):
    let key = NodeKey::from_key(&GlobKey { dir: rel("d"), pattern: "*".into() });
    let listing: NodeValue = Arc::new(DirListing(vec![("*scratch".into(), false), ("ok.txt".into(), false)]));
    let ComputeResult::Ready(v) = GlobFn.compute(&key, &mut PresetCtx { ready: Some(listing) }) else { panic!("expected Ready") };
    assert_eq!(v.as_any().downcast_ref::<GlobMatch>().unwrap().0, vec!["d/*scratch".to_string(), "d/ok.txt".to_string()]);
}

#[test]
fn glob_output_is_sorted_regardless_of_input_order() {
    let key = NodeKey::from_key(&GlobKey { dir: rel("d"), pattern: "*.txt".into() });
    let listing: NodeValue = Arc::new(DirListing(vec![
        ("c.txt".into(), false),
        ("a.txt".into(), false),
        ("b.txt".into(), false),
    ]));
    let ComputeResult::Ready(v) = GlobFn.compute(&key, &mut PresetCtx { ready: Some(listing) }) else { panic!("expected Ready") };
    assert_eq!(
        v.as_any().downcast_ref::<GlobMatch>().unwrap().0,
        vec!["d/a.txt".to_string(), "d/b.txt".to_string(), "d/c.txt".to_string()],
        "GLOB output is byte-sorted even from an unsorted listing"
    );
}

