"""Create paired goal-revision records from an already qualified dataset pair.

This is a text-only relabeling operation. It does not create physical recovery
demonstrations or add new evidence about successful grasp recovery.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any


def _jsonl(path: Path) -> tuple[bytes, list[dict[str, Any]]]:
    raw = path.read_bytes()
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"record at {path}:{number} must be an object")
        rows.append(item)
    return raw, rows


def _identity(row: dict[str, Any]) -> tuple[Any, Any, Any]:
    return row.get("episode_id"), row.get("timestep"), row.get("role")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _manifest(records_path: Path) -> tuple[bytes, dict[str, Any]]:
    raw = (records_path.parent / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if not isinstance(manifest, dict):
        raise ValueError(f"manifest beside {records_path} must be an object")
    if manifest.get("train_eligible") is not True:
        raise ValueError(f"parent collection {records_path.parent} is not train eligible")
    if manifest.get("history_steps") != 8 or manifest.get("num_images") != 4:
        raise ValueError("parent collections must declare history_steps=8 and num_images=4")
    return raw, manifest


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def build_revision_goal_records(
    correction_records_path: str,
    demonstration_records_path: str,
    output_dir: str,
    mode: str = "regrasp_then_finish_v1",
) -> dict[str, Any]:
    """Rewrite only arm-specific training-worker instruction text in a pair."""
    # Keep this local import: callers can use inspection utilities before the
    # separately maintained pure goal wording module is available.
    from sep.cup_goals import revised_worker_instruction

    correction_path = Path(correction_records_path)
    demonstration_path = Path(demonstration_records_path)
    correction_manifest_raw, correction_manifest = _manifest(correction_path)
    demonstration_manifest_raw, demonstration_manifest = _manifest(demonstration_path)
    correction_raw, correction_rows = _jsonl(correction_path)
    demonstration_raw, demonstration_rows = _jsonl(demonstration_path)
    normalization_bytes: dict[str, bytes] = {}
    for filename in ("normalization.json", "base-normalization.json"):
        corr_norm = correction_path.parent / filename
        demo_norm = demonstration_path.parent / filename
        if not corr_norm.is_file() or not demo_norm.is_file():
            raise ValueError(f"both parent collections must contain {filename}")
        corr_bytes, demo_bytes = corr_norm.read_bytes(), demo_norm.read_bytes()
        if corr_bytes != demo_bytes:
            raise ValueError(f"parent collections have different {filename} artifacts")
        normalization_bytes[filename] = corr_bytes

    def index(rows: list[dict[str, Any]], label: str) -> dict[tuple[Any, Any, Any], dict[str, Any]]:
        result = {}
        for row in rows:
            key = _identity(row)
            if key in result:
                raise ValueError(f"{label} contains duplicate episode/timestep/role identity {key!r}")
            result[key] = row
        return result

    corr_by_id = index(correction_rows, "correction dataset")
    demo_by_id = index(demonstration_rows, "demonstration dataset")
    corr_train_workers = {key: row for key, row in corr_by_id.items()
                          if row.get("split") == "train" and row.get("role") == "worker"}
    demo_train_workers = {key: row for key, row in demo_by_id.items()
                          if row.get("split") == "train" and row.get("role") == "worker"}
    shared = set(corr_train_workers) & set(demo_train_workers)
    corr_only = set(corr_train_workers) - shared
    demo_only = set(demo_train_workers) - shared
    if not shared:
        raise ValueError("paired datasets must have at least one shared train-worker anchor")
    if len(corr_only) != len(shared) or len(demo_only) != len(shared):
        raise ValueError("each arm must have exactly as many nonshared train workers as shared anchors")
    for key in shared:
        if corr_train_workers[key] != demo_train_workers[key]:
            raise ValueError(f"shared train-worker anchor differs between arms: {key!r}")
    # Every row outside train workers is shared and identical, including order.
    corr_nonworker = [r for r in correction_rows if not (r.get("split") == "train" and r.get("role") == "worker")]
    demo_nonworker = [r for r in demonstration_rows if not (r.get("split") == "train" and r.get("role") == "worker")]
    if corr_nonworker != demo_nonworker:
        raise ValueError("non-train-worker rows must be identical across parent arms")
    if set(corr_by_id) - set(corr_train_workers) != set(demo_by_id) - set(demo_train_workers):
        raise ValueError("parent arms have mismatched non-train-worker identities")

    # The revision function defines allowed modes and exact phrasing.
    revised: dict[tuple[Any, Any, Any], str] = {}
    for key in sorted(corr_only | demo_only, key=lambda item: tuple(str(x) for x in item)):
        row = corr_by_id.get(key) if key in corr_only else demo_by_id[key]
        instruction = row.get("instruction")
        if not isinstance(instruction, str):
            raise ValueError(f"train worker {key!r} has no string instruction")
        revised[key] = revised_worker_instruction(instruction, mode)
    actual_changed_count = sum(
        revised[key] != (corr_by_id[key] if key in corr_only else demo_by_id[key])["instruction"]
        for key in revised
    )

    correction_out = copy.deepcopy(correction_rows)
    demonstration_out = copy.deepcopy(demonstration_rows)
    for rows in (correction_out, demonstration_out):
        for row in rows:
            key = _identity(row)
            if key in revised and row.get("split") == "train" and row.get("role") == "worker":
                row["instruction"] = revised[key]

    # Preserve lexical absolute volume paths (Path.resolve may rewrite /data mounts).
    output_root = Path(os.path.abspath(os.fspath(output_dir)))
    child_names = ("correction", "demonstration")
    if any((output_root / name).exists() for name in child_names):
        raise FileExistsError("correction or demonstration output already exists")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.revision-", dir=output_root.parent))
    try:
        changed = [{"episode_id": key[0], "timestep": key[1], "role": key[2]}
                   for key in sorted(revised, key=lambda item: tuple(str(x) for x in item))]
        source_specs = (("correction", correction_rows, correction_out, correction_path,
                         correction_raw, correction_manifest, correction_manifest_raw),
                        ("demonstration", demonstration_rows, demonstration_out, demonstration_path,
                         demonstration_raw, demonstration_manifest, demonstration_manifest_raw))
        for name, _original, rows_out, source_path, source_raw, manifest, manifest_raw in source_specs:
            arm_keys = corr_only if name == "correction" else demo_only
            arm_changed = [{"episode_id": key[0], "timestep": key[1], "role": key[2]}
                           for key in sorted(arm_keys, key=lambda item: tuple(str(x) for x in item))]
            child = stage / name
            child.mkdir()
            _write_jsonl(child / "records.jsonl", rows_out)
            updated = copy.deepcopy(manifest)
            updated["records_path"] = str(output_root / name / "records.jsonl")
            updated["goal_revision_training"] = {
                "mode": mode,
                "targeted_train_worker_count": len(arm_keys),
                "changed_train_worker_count": sum(
                    revised[key] != (corr_by_id[key] if key in corr_only else demo_by_id[key])["instruction"]
                    for key in arm_keys
                ),
                "shared_anchor_count": len(shared),
                "parent_records_path": os.path.abspath(os.fspath(source_path)),
                "parent_records_sha256": _sha(source_raw),
                "parent_manifest_sha256": _sha(manifest_raw),
                "changed_train_worker_identities": arm_changed,
                "evidence_limit": "relabels goal intent only; does not add physical teacher or recovery evidence",
            }
            (child / "manifest.json").write_text(json.dumps(updated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            # Both arms use the identical parent normalization artifacts.
            for filename, contents in normalization_bytes.items():
                (child / filename).write_bytes(contents)
        # Publish both complete children, cleaning up a partial publish on failure.
        published = []
        try:
            for name in child_names:
                destination = output_root / name
                os.replace(stage / name, destination)
                published.append(destination)
        except BaseException:
            for destination in published:
                shutil.rmtree(destination, ignore_errors=True)
            raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return {
        "output_dir": str(output_root),
        "correction_records_path": str(output_root / "correction" / "records.jsonl"),
        "demonstration_records_path": str(output_root / "demonstration" / "records.jsonl"),
        "mode": mode,
        "shared_anchor_count": len(shared),
        "correction_changed_count": len(corr_only),
        "demonstration_changed_count": len(demo_only),
        "targeted_train_worker_count": len(revised),
        "changed_train_worker_count": actual_changed_count,
        "parent_records": {
            "correction": {"path": os.path.abspath(os.fspath(correction_path)), "sha256": _sha(correction_raw)},
            "demonstration": {"path": os.path.abspath(os.fspath(demonstration_path)), "sha256": _sha(demonstration_raw)},
        },
        "limits": ["goal intent relabeling only", "no new physical teacher evidence", "no new recovery evidence"],
    }
