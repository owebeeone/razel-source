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

use razel_core::{Digest, Error, Key, KindId, NodeKey, Value, ValuePolicy};
use razel_engine_api::{ComputeResult, Demand, DemandContext, DemandEngine, NodeFunction};
use razel_ids::RootRelativePath;
use razel_os_api::{FileKind, HostPath, OsError, System};
use std::any::Any;
use std::collections::BTreeMap;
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

// ──────────────── external source roots (the minimal `new_local_repository` slice, ADR-0011) ────────────────
/// One external source root. `root` is where the repo's sources live on the HOST (the external root holds
/// the sources directly — the `external/<repo>/` exec prefix is stripped when reading).
///
/// `build_file` is OPTIONAL (T20 R1) — the two honest Bazel mount modes:
///   * `Some(overlay)` — a BUILD-LESS repo (`new_local_repository(build_file=…)`): the MAIN-root-relative
///     overlay BUILD declares the repo's targets and wins unconditionally (the external dir is NEVER scanned
///     for a BUILD, so editing the overlay invalidates the package through the normal main-root FileState).
///     This is the taut-shape shape (T17).
///   * `None` — a repo that ships its OWN `BUILD`/`.bzl` files (a real Bazel module, e.g. rules_rust):
///     razel reads them AS-IS from the repo root through the exec-space path (`external/<repo>/<pkg>/
///     BUILD.bazel`, resolved by [`resolve_source_path`]). No overlay is synthesized — the honest semantic
///     `new_local_repository` gives a repo with its own build files.
#[derive(Clone, Debug)]
pub struct ExternalRepo {
    pub root: HostPath,
    pub build_file: Option<RootRelativePath>,
}

/// The external-repository registry: apparent-repo-name → its root + overlay BUILD. Injected at the
/// composition roots (`razel-host` / `razel-daemon`); cheap to clone (Arc-shared) so every reader node-fn
/// holds its own handle. EMPTY by default — with no external repo declared, every path resolves against the
/// workspace root and behaviour is byte-identical to the pre-external-roots world (the frozen-surface
/// guarantee: internal targets' `package` strings, CT/ACTION/ARTIFACT encodings, and disk reads are all
/// untouched). The reserved `repo_mapping_ctx` BzlLoadKey dim stays sentinel — this is a single flat mapping.
#[derive(Clone, Debug, Default)]
pub struct ExternalRepos {
    inner: Arc<BTreeMap<String, ExternalRepo>>,
}
impl ExternalRepos {
    /// No external repos — every path resolves against the workspace root (the frozen default).
    pub fn empty() -> Self {
        Self { inner: Arc::new(BTreeMap::new()) }
    }
    /// Build a registry from `(apparent-repo-name, ExternalRepo)` pairs.
    pub fn from_pairs(pairs: impl IntoIterator<Item = (String, ExternalRepo)>) -> Self {
        Self { inner: Arc::new(pairs.into_iter().collect()) }
    }
    pub fn get(&self, repo: &str) -> Option<&ExternalRepo> {
        self.inner.get(repo)
    }
    pub fn contains(&self, repo: &str) -> bool {
        self.inner.contains_key(repo)
    }
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

/// The D1 two-space rule, FILE-PATH (exec) side — split an `external/<repo>/<rest>` exec-form path into its
/// apparent repo name and the repo-relative remainder; `None` for a workspace-internal path. Pure syntax and
/// the ONE place the `external/<repo>/` marker is recognized (Bazel reserves `external/` for exactly this).
pub fn external_exec_split(rel: &str) -> Option<(&str, &str)> {
    let after = rel.strip_prefix("external/")?;
    Some(match after.split_once('/') {
        Some((repo, rest)) => (repo, rest),
        None => (after, ""), // `external/<repo>` names the repo root dir itself
    })
}

/// FILE-PATH space resolution — the single root-aware read choke point (grown from [`join_root`], the D1
/// two-space rule's exec side). An `external/<repo>/…` exec path resolves against `<repo>`'s registry root
/// with the `external/<repo>/` prefix STRIPPED (the external root holds the sources directly); an UNDECLARED
/// repo is a typed error, NEVER a workspace fallback (fail-closed — the decoy mutant guards exactly this).
/// Every other path joins the workspace root, byte-identically to [`join_root`] (so internal reads are
/// unchanged). Paired with [`overlay_build_file`] (the LABEL side) — the two-space mapping lives in one place.
pub fn resolve_source_path(
    workspace: &HostPath,
    repos: &ExternalRepos,
    rel: &RootRelativePath,
) -> Result<HostPath, Error> {
    if cfg!(feature = "mutant_external_repo_falls_back_to_workspace_root") {
        // MUTANT: ignore the registry — EVERY path (incl. `external/<repo>/…`) joins the WORKSPACE root, so
        // an external source silently reads the wrong-but-plausible workspace path (a planted decoy), and an
        // undeclared repo is ABSORBED instead of failing closed. Turns
        // `external_source_reads_registry_root_not_workspace_decoy` RED (the two-space read law, decoy-proven).
        return Ok(join_root(workspace, rel));
    }
    match external_exec_split(&rel.0) {
        None => Ok(join_root(workspace, rel)),
        Some((repo, rest)) => match repos.get(repo) {
            Some(er) if rest.is_empty() => Ok(er.root.clone()),
            Some(er) => Ok(HostPath::new(format!("{}/{}", er.root.as_str(), rest))),
            None => Err(Error::NotFound {
                what: "external repository".into(),
                detail: format!(
                    "undeclared repository '@{repo}' referenced by exec path '{}' (fail-closed — no workspace fallback)",
                    rel.0
                ),
            }),
        },
    }
}

/// The D1 two-space rule, LABEL side — for an external package string `@<repo>//<pkg>` return the BUILD path
/// the PACKAGE node must read; `None` for a workspace-internal package (the caller uses its usual
/// `<pkg>/BUILD.bazel`). An UNDECLARED repo is a typed error, never a guess. Paired with
/// [`resolve_source_path`] — the ONE stated label↔exec mapping. The two mount modes (T20 R1):
///   * overlay repo (`build_file = Some(overlay)`) → the MAIN-root-relative overlay path (overlay wins).
///   * own-BUILD repo (`build_file = None`) → the repo's OWN BUILD at the EXEC-space path
///     `external/<repo>/<subpkg>/BUILD.bazel` (resolved back to the repo root by [`resolve_source_path`]),
///     read AS-IS — the honest semantic for a real Bazel module (rules_rust).
pub fn overlay_build_file(repos: &ExternalRepos, package: &str) -> Result<Option<RootRelativePath>, Error> {
    match package.strip_prefix('@') {
        None => Ok(None),
        Some(rest) => {
            let (repo, subpkg) = match rest.split_once("//") {
                Some((repo, subpkg)) => (repo, subpkg),
                None => {
                    return Err(Error::Invalid {
                        what: "external package label".into(),
                        detail: format!("expected '@<repo>//<pkg>', got '{package}'"),
                    })
                }
            };
            match repos.get(repo) {
                // Overlay mode: the caller-declared main-root overlay wins.
                Some(er) if er.build_file.is_some() => Ok(er.build_file.clone()),
                // Own-BUILD mode: read the repo's own BUILD at its exec-space path (fail-closed on `..`).
                Some(_) => {
                    if subpkg.split('/').any(|seg| seg == "..") {
                        return Err(Error::Invalid {
                            what: "external package label".into(),
                            detail: format!("'{package}' escapes the repo root ('..' segment)"),
                        });
                    }
                    let build = if subpkg.is_empty() {
                        format!("external/{repo}/BUILD.bazel")
                    } else {
                        format!("external/{repo}/{subpkg}/BUILD.bazel")
                    };
                    Ok(Some(RootRelativePath(build)))
                }
                None => Err(Error::NotFound {
                    what: "external repository".into(),
                    detail: format!("undeclared repository '@{repo}' in package '{package}' (fail-closed)"),
                }),
            }
        }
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
    repos: ExternalRepos,
}
impl FileStateFn {
    /// The frozen (workspace-only) constructor — no external repos. Kept so existing callers/tests are
    /// byte-identical; delegates to [`FileStateFn::new_with_repos`] with an empty registry.
    pub fn new(sys: Arc<dyn System>, root: HostPath) -> Self { Self::new_with_repos(sys, root, ExternalRepos::empty()) }
    pub fn new_with_repos(sys: Arc<dyn System>, root: HostPath, repos: ExternalRepos) -> Self { Self { sys, root, repos } }
}
impl NodeFunction for FileStateFn {
    fn compute(&self, key: &NodeKey, _ctx: &mut dyn DemandContext) -> ComputeResult {
        let rel = rel_of(key);
        let host = match resolve_source_path(&self.root, &self.repos, &rel) {
            Ok(h) => h,
            Err(e) => return ComputeResult::Error(e),
        };
        match self.sys.stat(&host) {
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
    repos: ExternalRepos,
}
impl FileFn {
    pub fn new(sys: Arc<dyn System>, root: HostPath) -> Self { Self::new_with_repos(sys, root, ExternalRepos::empty()) }
    pub fn new_with_repos(sys: Arc<dyn System>, root: HostPath, repos: ExternalRepos) -> Self { Self { sys, root, repos } }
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
            FileState::Exists { mtime_nanos, .. } => {
              let host = match resolve_source_path(&self.root, &self.repos, &rel) {
                Ok(h) => h,
                Err(e) => return ComputeResult::Error(e),
              };
              match self.sys.read(&host) {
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
              }
            }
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
/// Segment-level (a single path component; the name never contains `/`). The path-level `**` matcher below
/// composes this per segment.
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

/// Bazel-semantics PATH glob (the `glob()` builtin matcher): `*` matches any run WITHIN a path segment (never
/// crosses `/`); `**` as a WHOLE segment matches zero or more segments. `pattern` and `path` are both
/// `/`-split and matched segment-by-segment (single-segment matching reuses [`glob_match`]). Package-relative
/// on both sides. `**` at a segment position tries matching zero segments (skip it) then one-or-more (absorb a
/// segment, keep `**`) — the standard doublestar recursion. Deterministic + pure (no I/O).
pub fn path_glob_match(pattern: &str, path: &str) -> bool {
    let pat: Vec<&str> = pattern.split('/').collect();
    let seg: Vec<&str> = path.split('/').collect();
    seg_match(&pat, &seg)
}

fn seg_match(pat: &[&str], path: &[&str]) -> bool {
    match pat.first() {
        None => path.is_empty(), // pattern exhausted: matches iff the path is too
        Some(&"**") => {
            // `**` matches zero segments (advance past it) OR one-or-more (consume a segment, keep `**`).
            seg_match(&pat[1..], path) || (!path.is_empty() && seg_match(pat, &path[1..]))
        }
        Some(p) => {
            !path.is_empty() && glob_match(p.as_bytes(), path[0].as_bytes()) && seg_match(&pat[1..], &path[1..])
        }
    }
}

/// Pruning oracle for the recursive glob directory walk: could a file EXIST under directory `dir_path`
/// (package-relative, `/`-split) that matches `pattern`? True iff, after consuming all of `dir`'s segments
/// against `pattern`, at least one pattern segment remains to match a deeper file name (a `**` can also
/// absorb the descent). Lets the PACKAGE resolver descend ONLY into directories a pattern can still reach
/// (so `src/**/*.rs` never lists sibling trees). Pure — the walk requests the directory listings.
pub fn dir_prefix_viable(pattern: &str, dir_path: &str) -> bool {
    let pat: Vec<&str> = pattern.split('/').collect();
    let dir: Vec<&str> = if dir_path.is_empty() { Vec::new() } else { dir_path.split('/').collect() };
    prefix_viable(&pat, &dir)
}

fn prefix_viable(pat: &[&str], dir: &[&str]) -> bool {
    match dir.first() {
        // Dir fully consumed: a file directly here matches iff ≥1 pattern segment remains for the file name.
        None => !pat.is_empty(),
        Some(d) => match pat.first() {
            None => false, // pattern exhausted but the directory goes deeper — nothing under here can match
            Some(&"**") => {
                // `**` may match zero segments (try next pattern seg vs this dir seg) or absorb this dir seg.
                prefix_viable(&pat[1..], dir) || prefix_viable(pat, &dir[1..])
            }
            Some(p) => glob_match(p.as_bytes(), d.as_bytes()) && prefix_viable(&pat[1..], &dir[1..]),
        },
    }
}

/// `DIRECTORY_LISTING`: a leaf that lists a directory (`list_dir` + stat each entry for its kind). A missing
/// directory is the empty listing (not an error). Invalidated by `Diff` when the dir's entry set changes.
pub struct DirListingFn {
    sys: Arc<dyn System>,
    root: HostPath,
    repos: ExternalRepos,
}
impl DirListingFn {
    pub fn new(sys: Arc<dyn System>, root: HostPath) -> Self { Self::new_with_repos(sys, root, ExternalRepos::empty()) }
    pub fn new_with_repos(sys: Arc<dyn System>, root: HostPath, repos: ExternalRepos) -> Self { Self { sys, root, repos } }
}
impl NodeFunction for DirListingFn {
    fn compute(&self, key: &NodeKey, _ctx: &mut dyn DemandContext) -> ComputeResult {
        let rel = rel_of(key);
        let dir_host = match resolve_source_path(&self.root, &self.repos, &rel) {
            Ok(h) => h,
            Err(e) => return ComputeResult::Error(e),
        };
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
pub fn register_source_kinds(engine: &mut dyn DemandEngine, sys: Arc<dyn System>, root: HostPath, repos: ExternalRepos) {
    engine.register(FILE_STATE, Box::new(FileStateFn::new_with_repos(sys.clone(), root.clone(), repos.clone())));
    engine.register(FILE, Box::new(FileFn::new_with_repos(sys.clone(), root.clone(), repos.clone())));
    engine.register(DIRECTORY_LISTING, Box::new(DirListingFn::new_with_repos(sys, root, repos)));
    engine.register(GLOB, Box::new(GlobFn));
}

#[cfg(test)]
mod glob_matcher_tests {
    //! The pure Bazel-semantics path-glob matcher (`path_glob_match`) + the recursion-pruning oracle
    //! (`dir_prefix_viable`) that the PACKAGE-node `glob()` resolver composes. No I/O — string logic only.
    use super::{dir_prefix_viable, path_glob_match};

    #[test]
    fn single_star_stays_within_a_segment() {
        assert!(path_glob_match("*.rs", "lib.rs"));
        assert!(path_glob_match("src/*.rs", "src/lib.rs"));
        // `*` must NOT cross a `/` — `src/*.rs` does not match a nested file.
        assert!(!path_glob_match("src/*.rs", "src/sub/lib.rs"));
        assert!(!path_glob_match("*.rs", "src/lib.rs"));
    }

    #[test]
    fn doublestar_matches_zero_or_more_segments() {
        // `**` matches zero segments: `src/**/*.rs` matches a file directly in src.
        assert!(path_glob_match("src/**/*.rs", "src/lib.rs"));
        // …and one or more: nested arbitrarily deep.
        assert!(path_glob_match("src/**/*.rs", "src/a/b/c/deep.rs"));
        // leading `**` from the package root.
        assert!(path_glob_match("**/*.rs", "a.rs"));
        assert!(path_glob_match("**/*.rs", "x/y/z.rs"));
        // extension gate still applies through `**`.
        assert!(!path_glob_match("src/**/*.rs", "src/a/b/readme.md"));
        // a non-src tree is not matched by an src-anchored pattern.
        assert!(!path_glob_match("src/**/*.rs", "tests/a.rs"));
    }

    #[test]
    fn dir_prefix_viable_prunes_the_walk() {
        // `src/**/*.rs` — descend into src and its subtree, never into a sibling tree.
        assert!(dir_prefix_viable("src/**/*.rs", "")); // the package root is always viable (holds src/)
        assert!(dir_prefix_viable("src/**/*.rs", "src"));
        assert!(dir_prefix_viable("src/**/*.rs", "src/sub"));
        assert!(!dir_prefix_viable("src/**/*.rs", "tests"));
        // a `**`-anchored pattern descends anywhere.
        assert!(dir_prefix_viable("**/*.rs", "anything/deep"));
        // a fixed single-level pattern does NOT descend past its one directory.
        assert!(dir_prefix_viable("src/*.rs", "src"));
        assert!(!dir_prefix_viable("src/*.rs", "src/sub"));
    }
}

#[cfg(test)]
mod external_roots_tests {
    //! The D1 two-space rule (external source roots, T17). Hosts the DECOY proof for
    //! `mutant_external_repo_falls_back_to_workspace_root`: an external-prefixed exec path must read the
    //! REGISTRY root's true bytes, never a same-relative-path decoy planted under the workspace root, and an
    //! undeclared repo must be a typed error (never a workspace fallback). Pure + `FakeSystem` — terminating.
    use super::*;
    use razel_os_api::conformance::FakeSystem;

    fn repos() -> ExternalRepos {
        ExternalRepos::from_pairs([
            (
                "taut-shape".to_string(),
                ExternalRepo {
                    root: HostPath::new("/ext/taut-shape"),
                    build_file: Some(RootRelativePath("overlays/taut-shape/BUILD.bazel".to_string())),
                },
            ),
            // Own-BUILD repo (T20 R1): a real Bazel module with no overlay — reads its own BUILDs AS-IS.
            (
                "rules_rust".to_string(),
                ExternalRepo { root: HostPath::new("/ext/rules_rust"), build_file: None },
            ),
        ])
    }

    #[test]
    fn external_source_reads_registry_root_not_workspace_decoy() {
        let ws = HostPath::new("/workspace");
        let repos = repos();
        let rel = RootRelativePath("external/taut-shape/src/lib.rs".to_string());

        // FILE-PATH resolution: a declared external source resolves under the REGISTRY root (prefix
        // stripped), NOT the workspace decoy location.
        let host = resolve_source_path(&ws, &repos, &rel).expect("declared external repo resolves");
        assert_eq!(host.as_str(), "/ext/taut-shape/src/lib.rs", "external src resolves against the registry root");
        assert_ne!(
            host.as_str(),
            "/workspace/external/taut-shape/src/lib.rs",
            "must NOT resolve to the workspace decoy path (the mutant does exactly this)"
        );

        // CONTENT decoy: plant a WRONG-content file at the workspace decoy path and the TRUE file at the
        // registry root — reading the resolved host must yield the true external bytes.
        let sys = FakeSystem::new()
            .with_file("/ext/taut-shape/src/lib.rs", b"REAL-EXTERNAL")
            .with_file("/workspace/external/taut-shape/src/lib.rs", b"DECOY-WORKSPACE");
        let bytes = sys.read(&host).expect("read resolved host");
        assert_eq!(bytes, b"REAL-EXTERNAL", "reads the TRUE external file, never the planted workspace decoy");
    }

    #[test]
    fn undeclared_external_repo_is_typed_error_not_workspace_fallback() {
        let ws = HostPath::new("/workspace");
        let repos = repos();
        let err = resolve_source_path(&ws, &repos, &RootRelativePath("external/unknown/x.rs".to_string()));
        assert!(err.is_err(), "an UNDECLARED repo is a typed error, never a workspace read (fail-closed)");
    }

    #[test]
    fn internal_paths_are_unchanged_workspace_joins() {
        let ws = HostPath::new("/workspace");
        let repos = repos();
        // A workspace-internal path is byte-identical to join_root (the frozen-surface guarantee).
        let host = resolve_source_path(&ws, &repos, &RootRelativePath("razel-core/src/lib.rs".to_string())).unwrap();
        assert_eq!(host.as_str(), "/workspace/razel-core/src/lib.rs");
        assert_eq!(host.as_str(), join_root(&ws, &RootRelativePath("razel-core/src/lib.rs".to_string())).as_str());
        // And the empty root path is the workspace root itself (root-package glob invariant preserved).
        assert_eq!(resolve_source_path(&ws, &repos, &RootRelativePath(String::new())).unwrap().as_str(), "/workspace");
    }

    #[test]
    fn overlay_build_file_maps_label_space() {
        let repos = repos();
        // Overlay repo, root package → the registry's MAIN-root-relative overlay BUILD (overlay wins).
        assert_eq!(
            overlay_build_file(&repos, "@taut-shape//").unwrap(),
            Some(RootRelativePath("overlays/taut-shape/BUILD.bazel".to_string()))
        );
        // Internal package → None (caller uses <pkg>/BUILD.bazel).
        assert_eq!(overlay_build_file(&repos, "razel-core").unwrap(), None);
        // Undeclared repo → typed error.
        assert!(overlay_build_file(&repos, "@nope//pkg").is_err());
    }

    /// T20 R1 own-BUILD mode: an external repo declared with NO overlay (`build_file = None`, a real Bazel
    /// module) reads its OWN BUILD AS-IS at the exec-space path — NOT a synthesized main-root overlay. This
    /// is the honest `new_local_repository` semantic rules_rust demands.
    #[test]
    fn own_build_repo_reads_its_own_build_as_is() {
        let repos = repos();
        // Root package `@rules_rust//` → the repo's own BUILD at its exec root.
        assert_eq!(
            overlay_build_file(&repos, "@rules_rust//").unwrap(),
            Some(RootRelativePath("external/rules_rust/BUILD.bazel".to_string())),
            "own-BUILD root package reads external/<repo>/BUILD.bazel (resolve_source_path maps it to the repo root)"
        );
        // Sub-package `@rules_rust//rust` → its own BUILD, deeper in the repo (never a main-root overlay).
        assert_eq!(
            overlay_build_file(&repos, "@rules_rust//rust").unwrap(),
            Some(RootRelativePath("external/rules_rust/rust/BUILD.bazel".to_string()))
        );
        // The exec-space own-BUILD path resolves BACK to the repo's registry root (the two-space round trip).
        let ws = HostPath::new("/workspace");
        let build_rel = overlay_build_file(&repos, "@rules_rust//rust").unwrap().unwrap();
        assert_eq!(
            resolve_source_path(&ws, &repos, &build_rel).unwrap().as_str(),
            "/ext/rules_rust/rust/BUILD.bazel",
            "an own-BUILD repo's BUILD reads from the repo root, never the workspace"
        );
        // Fail-closed: a `..` escape in the subpackage is a typed error, never a guess.
        assert!(overlay_build_file(&repos, "@rules_rust//../evil").is_err());
    }
}
