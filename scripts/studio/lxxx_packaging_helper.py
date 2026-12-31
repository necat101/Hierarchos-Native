"""Bounded shared packaging helper for LXXXIII successors (studio-lxxxiii5+).

Candidate-specific metadata lives in one JSON config. Every check fails closed:
a missing required receipt, stale artifact/review binding, wrong commit/tree,
dirty protected source, conflicting predicate evidence or a manifest mismatch
raises PackagingError instead of producing a package.
"""
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

VERSION = 1


class PackagingError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise PackagingError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise PackagingError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def validate_binding(impl_commit, impl_tree, expected_impl_commit, expected_impl_tree,
                     parent, expected_parent, docs_commit, docs_tree, expected_docs_tree,
                     docs_changed, allowed_docs, dirty_source, dirty_docs):
    """Pure commit/tree/source binding validation (used by git walker and tests)."""
    require(impl_commit == expected_impl_commit, "implementation commit mismatch")
    require(impl_tree == expected_impl_tree, "implementation tree mismatch")
    if expected_parent is not None:
        require(parent == expected_parent, "implementation parent mismatch")
    require(docs_commit and docs_commit != impl_commit, "distinct documentation commit required")
    require(docs_tree == expected_docs_tree, "documentation tree mismatch")
    changed = [x for x in docs_changed if x]
    require(allowed_docs and set(changed) <= set(allowed_docs),
            f"documentation commit changed non-documentation files: {changed}")
    require(not dirty_source, f"protected source has uncommitted changes: {dirty_source}")
    require(not dirty_docs, f"documentation files have uncommitted changes: {dirty_docs}")


def verify_git_binding(repo, cfg, head_override=None):
    source = cfg["source"]
    impl = source["commit"]
    head = head_override or git(repo, "rev-parse", "HEAD")
    require(git(repo, "rev-parse", impl + "^{tree}") == source["tree"],
            "implementation commit tree mismatch")
    if source.get("parent"):
        require(git(repo, "rev-parse", impl + "^") == source["parent"],
                "implementation parent mismatch")
    docs = git(repo, "rev-parse", head)
    docs_tree = git(repo, "rev-parse", head + "^{tree}")
    changed = git(repo, "diff", "--name-only", impl, docs).splitlines()
    dirty_source = git(repo, "status", "--porcelain", "--", *source.get("protected_paths", [])).splitlines()
    dirty_docs = git(repo, "status", "--porcelain", "--", *source.get("doc_paths", [])).splitlines()
    require(not dirty_docs, f"documentation files have uncommitted changes: {dirty_docs}")
    expected_docs = source.get("docs_commit")
    expected_docs_tree = source.get("docs_tree")
    if expected_docs:
        require(docs == expected_docs, "documentation commit does not match candidate config")
    if expected_docs_tree:
        require(docs_tree == expected_docs_tree, "documentation tree does not match candidate config")
    allowed = source.get("allowed_docs_changes", source.get("doc_paths", []))
    validate_binding(impl, git(repo, "rev-parse", impl + "^{tree}"), impl, source["tree"],
                     git(repo, "rev-parse", impl + "^") if source.get("parent") else None,
                     source.get("parent"), docs, docs_tree, expected_docs_tree,
                     changed, allowed, dirty_source, dirty_docs)
    return {"impl_commit": impl, "impl_tree": source["tree"], "docs_commit": docs,
            "docs_tree": docs_tree, "docs_changed": changed}


def verify_artifact(path, expected_sha, expected_bytes=None, role="artifact"):
    path = Path(path)
    require(path.is_file(), f"missing {role}: {path}")
    if expected_bytes is not None:
        require(path.stat().st_size == expected_bytes,
                f"{role} size mismatch: {path.stat().st_size} != {expected_bytes}")
    actual = sha(path)
    require(actual == expected_sha, f"{role} sha256 mismatch: {actual} != {expected_sha}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": actual}


def verify_apk_embeds_native(apk_path, native_path):
    with zipfile.ZipFile(apk_path) as z:
        try:
            embedded = z.read("lib/arm64-v8a/libhierarchos_android.so")
        except KeyError as e:
            raise PackagingError(f"APK has no embedded native: {e}")
    require(embedded == Path(native_path).read_bytes(), "APK embedded native differs from candidate native")
    return True


def verify_evidence(entries, base_dir):
    """entries: list of {role, path (relative to base_dir), required (bool), sha256?}."""
    records, missing_optional, seen = [], [], set()
    for entry in entries:
        role = entry["role"]
        require(role not in seen, f"duplicate evidence role: {role}")
        seen.add(role)
        path = Path(base_dir) / entry["path"]
        required = bool(entry.get("required", True))
        if not path.is_file():
            if required:
                raise PackagingError(f"missing required evidence for {role}: {entry['path']}")
            missing_optional.append(role)
            records.append({"role": role, "path": entry["path"], "required": False, "present": False})
            continue
        digest = sha(path)
        if entry.get("sha256"):
            require(digest == entry["sha256"], f"evidence hash mismatch for {role}: {digest}")
        records.append({"role": role, "path": entry["path"], "required": required,
                        "present": True, "sha256": digest})
    return {"records": records, "missing_optional": missing_optional}


def verify_review(review_path, candidate_native, impl_commit):
    review = load_json(review_path)
    require(review.get("candidate_native_sha256") == candidate_native,
            "review candidate identity is stale")
    require(review.get("implementation_commit") == impl_commit,
            "review implementation commit is stale")
    require(review.get("tag"), "review tag missing")
    return review


def build_ledger(base_predicates, overrides, evidence_dir, candidate_tag, native_sha):
    """Preserve every inherited key; updated predicates carry identity and receipt.

    overrides is a list of {key, value, reason, receipt, scope?, limitation?}.
    A duplicate key (even with equal values) or a missing receipt fails closed.
    """
    ledger = {k: list(v) for k, v in base_predicates.items()}
    seen = set()
    for item in overrides:
        key = item["key"]
        require(key not in seen, f"duplicate predicate override: {key}")
        seen.add(key)
        require(key in ledger, f"override for unknown predicate key: {key}")
        receipt = item.get("receipt")
        require(bool(receipt), f"predicate {key} has no receipt")
        receipt_path = Path(evidence_dir).parent / receipt if not Path(receipt).is_absolute() else Path(receipt)
        if not receipt_path.is_file():
            receipt_path = Path(evidence_dir) / Path(receipt).name
        require(receipt_path.is_file(), f"predicate {key} receipt missing: {receipt}")
        reason = (f"{item['reason']}; candidate {candidate_tag}; native {native_sha[:12]}; "
                  f"receipt {receipt}; scope {item.get('scope', 'candidate')}; "
                  f"limitation {item.get('limitation', 'see receipt')}")
        ledger[key] = [bool(item["value"]), reason]
    return ledger


def write_manifest(pkg, exclude=("SHA256SUMS",)):
    pkg = Path(pkg)
    lines = []
    for path in sorted(p for p in pkg.rglob("*") if p.is_file()):
        rel = path.relative_to(pkg).as_posix()
        if rel in exclude:
            continue
        lines.append(f"{sha(path)}  {rel}")
    manifest = pkg / "SHA256SUMS"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"entries": len(lines), "sha256": sha(manifest)}


def verify_manifest(pkg, expected_entries=None, expected_sha=None):
    pkg = Path(pkg)
    manifest = pkg / "SHA256SUMS"
    require(manifest.is_file(), "SHA256SUMS missing")
    count = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        target = pkg / rel
        require(target.is_file(), f"manifest member missing: {rel}")
        require(sha(target) == digest, f"manifest member hash mismatch: {rel}")
        count += 1
    if expected_entries is not None:
        require(count == expected_entries, f"manifest entry count mismatch: {count} != {expected_entries}")
    if expected_sha is not None:
        require(sha(manifest) == expected_sha, "manifest digest mismatch")
    return {"entries": count, "ok": True, "sha256": sha(manifest)}


def deterministic_zip(src_dir, zip_path, top_name):
    src_dir = Path(src_dir)
    zip_path = Path(zip_path)
    files = sorted(p for p in src_dir.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            rel = f"{top_name}/{p.relative_to(src_dir).as_posix()}"
            info = zipfile.ZipInfo(rel, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, p.read_bytes())
    return sha(zip_path)


def verify_zip_members(zip_path, expected=None):
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        if expected:
            for name, digest in expected.items():
                require(name in names, f"archive member missing: {name}")
                require(hashlib.sha256(z.read(name)).hexdigest() == digest,
                        f"archive member hash mismatch: {name}")
    return len(names)
