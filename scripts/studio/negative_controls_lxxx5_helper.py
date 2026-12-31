"""Fail-closed negative controls for the shared LXXX packaging helper."""
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lxxx_packaging_helper as h

OUT = Path(os.environ.get("HIERARCHOS_NEGATIVE_CONTROLS_OUT", str(Path(__file__).resolve().parents[2] / "evidence" / "packaging_helper_negative_controls.json")))


def rejects(name, fn):
    try:
        fn()
    except h.PackagingError as e:
        return {"control": name, "rejected": True, "error": str(e)}
    raise AssertionError(f"helper accepted invalid case: {name}")


def main():
    results = []
    good = dict(impl_commit="a" * 40, impl_tree="b" * 40,
                expected_impl_commit="a" * 40, expected_impl_tree="b" * 40,
                parent="c" * 40, expected_parent="c" * 40,
                docs_commit="d" * 40, docs_tree="e" * 40, expected_docs_tree="e" * 40,
                docs_changed=["LXXXIII_RECOVERY.md"], allowed_docs=["LXXXIII_RECOVERY.md"],
                dirty_source=[], dirty_docs=[])
    results.append(rejects("incorrect_implementation_commit",
                           lambda: h.validate_binding(**{**good, "impl_commit": "f" * 40})))
    results.append(rejects("incorrect_implementation_tree",
                           lambda: h.validate_binding(**{**good, "impl_tree": "f" * 40})))
    results.append(rejects("uncommitted_documentation",
                           lambda: h.validate_binding(**{**good, "dirty_docs": [" M LXXXIII_RECOVERY.md"]})))
    results.append(rejects("changed_source_between_implementation_and_docs",
                           lambda: h.validate_binding(**{**good, "docs_changed": ["hierarchos-gui/src/studio/data.rs"]})))
    results.append(rejects("uncommitted_protected_source",
                           lambda: h.validate_binding(**{**good, "dirty_source": [" M hierarchos-android/native/src/lib.rs"]})))

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        (base / "required.txt").write_text("r", encoding="utf-8")
        (base / "optional.txt").write_text("o", encoding="utf-8")
        results.append(rejects("missing_required_receipt",
                               lambda: h.verify_evidence([{"role": "required_missing", "path": "absent.json", "required": True}], base)))
        optional = h.verify_evidence([{"role": "optional_missing", "path": "absent.json", "required": False}], base)
        assert optional["missing_optional"] == ["optional_missing"]

        native = base / "lib.so"
        native.write_bytes(b"native-A")
        other = base / "other.so"
        other.write_bytes(b"native-B")
        apk = base / "app.apk"
        with zipfile.ZipFile(apk, "w") as z:
            z.writestr("lib/arm64-v8a/libhierarchos_android.so", b"native-A")
        assert h.verify_apk_embeds_native(apk, native) is True
        results.append(rejects("stale_apk_native_binding",
                               lambda: h.verify_apk_embeds_native(apk, other)))
        results.append(rejects("stale_artifact_hash",
                               lambda: h.verify_artifact(native, "0" * 64)))
        good_review = base / "review.json"
        good_review.write_text(json.dumps({"tag": "c65-lxxxiii5",
                                           "candidate_native_sha256": "1" * 64,
                                           "implementation_commit": "a" * 40}), encoding="utf-8")
        assert h.verify_review(good_review, "1" * 64, "a" * 40)["tag"] == "c65-lxxxiii5"
        results.append(rejects("stale_review_candidate_identity",
                               lambda: h.verify_review(good_review, "2" * 64, "a" * 40)))
        results.append(rejects("stale_review_implementation_commit",
                               lambda: h.verify_review(good_review, "1" * 64, "b" * 40)))

        base_ledger = {"existing_key": [False, "inherited"], "other_key": [True, "inherited"]}
        overrides = [{"key": "existing_key", "value": True, "reason": "ok",
                      "receipt": "required.txt"}]
        ledger = h.build_ledger(base_ledger, overrides, base, "c65-lxxxiii5", "1" * 64)
        assert set(ledger) == {"existing_key", "other_key"}
        assert ledger["existing_key"][0] is True and "c65-lxxxiii5" in ledger["existing_key"][1]
        results.append(rejects("duplicate_predicate_evidence",
                               lambda: h.build_ledger(base_ledger, overrides + overrides, base, "c65-lxxxiii5", "1" * 64)))
        conflicting = [overrides[0], {**overrides[0], "value": False}]
        results.append(rejects("conflicting_predicate_evidence",
                               lambda: h.build_ledger(base_ledger, conflicting, base, "c65-lxxxiii5", "1" * 64)))
        results.append(rejects("predicate_receipt_missing",
                               lambda: h.build_ledger(base_ledger, [{"key": "existing_key", "value": True,
                                                                     "reason": "x", "receipt": "absent.json"}],
                                                      base, "c65-lxxxiii5", "1" * 64)))

        pkg = base / "pkg"
        pkg.mkdir()
        (pkg / "a.txt").write_text("alpha", encoding="utf-8")
        summary = h.write_manifest(pkg)
        assert summary["entries"] == 1
        h.verify_manifest(pkg, expected_entries=1)
        (pkg / "a.txt").write_text("tampered", encoding="utf-8")
        results.append(rejects("incorrect_archive_member_hash", lambda: h.verify_manifest(pkg)))
        zp = base / "out.zip"
        digest = h.deterministic_zip(base / "pkg", zp, "pkg")
        assert h.verify_zip_members(zp, {"pkg/a.txt": h.sha(pkg / "a.txt")}) == 2
        results.append(rejects("incorrect_zip_member_hash",
                               lambda: h.verify_zip_members(zp, {"pkg/a.txt": "0" * 64})))

    receipt = {"schema": 1, "helper_version": h.VERSION, "all_rejected": True,
               "count": len(results), "controls": results}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("NEGATIVE_CONTROLS_OK", len(results), OUT)


if __name__ == "__main__":
    main()
