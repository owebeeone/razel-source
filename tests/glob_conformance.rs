//! `source-graph` conformance suite (ContractManifest row gate:
//! `cargo test -p razel-source --test glob_conformance`).
//!
//! Drives the shipped single-directory `GLOB` node (and its `DIRECTORY_LISTING` input) in isolation
//! against the reference mocks. Test names are the contract's conformance assertion tokens
//! (`dev-docs/contracts/source-graph.md`) for the REALIZED core: G1b input completeness — a glob's value
//! derives from the directory listings it scanned, never from file content. The over-the-root twin
//! (add/remove matching file re-globs, content-change insulation, over-broad-diff cutoff) lives in
//! `razel-host/tests/integration.rs`.
//!
//! Red-first mutants that turn THIS suite red (Canonical Mutant Registry):
//!   - `mutant_glob_depends_on_content` → `glob_value_derives_from_listings_not_content`
//!   - `mutant_glob_unsorted_matches`   → `glob_matches_deterministic_order`

use razel_core::{NodeKey, NodeValue};
use razel_engine_api::{ComputeResult, NodeFunction};
use razel_ids::RootRelativePath;
use razel_os_api::conformance::FakeSystem;
use razel_os_api::HostPath;
use razel_source::mock::{BrokenSystem, PresetCtx, RecordingCtx};
use razel_source::{DirListing, DirListingFn, DirListingKey, GlobFn, GlobKey, GlobMatch, DIRECTORY_LISTING};
use std::sync::Arc;

fn rel(p: &str) -> RootRelativePath {
    RootRelativePath(p.to_string())
}
fn gkey(dir: &str, pat: &str) -> NodeKey {
    NodeKey::from_key(&GlobKey { dir: rel(dir), pattern: pat.into() })
}
fn listing(entries: &[(&str, bool)]) -> NodeValue {
    Arc::new(DirListing(entries.iter().map(|(n, d)| (n.to_string(), *d)).collect()))
}
fn matches_of(r: ComputeResult) -> Vec<String> {
    let ComputeResult::Ready(v) = r else { panic!("expected Ready, got a non-Ready arm") };
    v.as_any().downcast_ref::<GlobMatch>().unwrap().0.clone()
}

/// REQ-SOURCE-001/002 (the realized insulation core): the glob's ONLY dependency edges are the
/// directory listings it scanned — it must never demand file content, so a content-only edit cannot
/// re-run it (the engine-level proof is razel-host's `content_change_does_not_disturb_glob`). Killed by
/// `mutant_glob_depends_on_content`.
#[test]
fn glob_value_derives_from_listings_not_content() {
    let dl_key = NodeKey::from_key(&DirListingKey(rel("src")));
    let mut ctx = RecordingCtx::new()
        .with_answer(dl_key.clone(), listing(&[("a.txt", false), ("b.rs", false), ("sub", true)]));
    let got = matches_of(GlobFn.compute(&gkey("src", "*.txt"), &mut ctx));
    assert_eq!(got, vec!["src/a.txt".to_string()]);
    assert_eq!(
        ctx.recorded,
        vec![dl_key],
        "GLOB must record exactly its DIRECTORY_LISTING edge — no FILE/content demands"
    );
    assert!(
        ctx.recorded.iter().all(|k| k.kind() == DIRECTORY_LISTING),
        "every recorded glob dependency must be a DIRECTORY_LISTING"
    );
}

/// REQ-SOURCE-005: `GlobMatch` is deterministically byte-sorted regardless of listing order. Killed by
/// `mutant_glob_unsorted_matches`.
#[test]
fn glob_matches_deterministic_order() {
    let dl_key = NodeKey::from_key(&DirListingKey(rel("d")));
    // Deliberately unsorted listing: the glob owns its output determinism.
    let mut ctx = RecordingCtx::new()
        .with_answer(dl_key, listing(&[("c.txt", false), ("a.txt", false), ("b.txt", false)]));
    assert_eq!(
        matches_of(GlobFn.compute(&gkey("d", "*.txt"), &mut ctx)),
        vec!["d/a.txt".to_string(), "d/b.txt".to_string(), "d/c.txt".to_string()],
        "glob output must be byte-sorted even from an unsorted listing"
    );
}

/// REQ-SOURCE-020: restart-style evaluation — a missing dependency yields
/// `ComputeResult::Missing { recorded_dep_keys }`, never a published `GlobValue`.
#[test]
fn missing_dep_returns_restart_not_value() {
    let dl_key = NodeKey::from_key(&DirListingKey(rel("d")));
    match GlobFn.compute(&gkey("d", "*"), &mut PresetCtx { ready: None }) {
        ComputeResult::Missing { recorded_dep_keys } => {
            assert_eq!(recorded_dep_keys, vec![dl_key], "the restart must record the missing listing dep");
        }
        _ => panic!("a missing listing dep must restart (Missing), not publish/err"),
    }
}

/// REQ-SOURCE-021: filesystem absence observed through the source leaves is a VALUE — an absent
/// directory lists to the empty listing and globs to the empty match set, never `Missing`/error.
#[test]
fn source_absence_is_value_not_restart() {
    let sys = Arc::new(FakeSystem::new()); // no directory "d" exists
    let dl_key = NodeKey::from_key(&DirListingKey(rel("d")));
    let ComputeResult::Ready(dl) =
        DirListingFn::new(sys, HostPath::new("/root")).compute(&dl_key, &mut PresetCtx { ready: None })
    else {
        panic!("an absent directory must be a VALUE (empty listing)")
    };
    assert!(dl.as_any().downcast_ref::<DirListing>().unwrap().0.is_empty());

    let mut ctx = RecordingCtx::new().with_answer(dl_key, dl);
    assert!(
        matches_of(GlobFn.compute(&gkey("d", "*"), &mut ctx)).is_empty(),
        "a glob over an absent directory is the empty value, not an error/restart"
    );
}

/// REQ-SOURCE-022: an I/O failure (non-NotFound) surfaces as a typed `Error` — never an
/// absorbing/empty listing value.
#[test]
fn io_error_is_typed_not_empty() {
    let sys = Arc::new(BrokenSystem::new());
    let dl_key = NodeKey::from_key(&DirListingKey(rel("d")));
    match DirListingFn::new(sys, HostPath::new("/root")).compute(&dl_key, &mut PresetCtx { ready: None }) {
        ComputeResult::Error(_) => {} // typed, loud — correct
        ComputeResult::Ready(v) => {
            let dl = v.as_any().downcast_ref::<DirListing>().unwrap();
            panic!("an I/O failure must NOT absorb into a listing value (got {} entries)", dl.0.len())
        }
        _ => panic!("expected a typed Error arm"),
    }
}
