"""Contract conformance tests for Splats Compute HTTP v1 JSON Schema and golden fixtures."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from splat_compute_worker.colab_bridge import ColabBridgeConfig, ColabBridgeRunner
from splat_compute_worker.protocol import sha256_bytes, validate_job_submission
from splat_compute_worker.runners import MockRunner
from splat_compute_worker.store import JobStore

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_DIR = REPO_ROOT / "contract"
SCHEMA_PATH = CONTRACT_DIR / "protocol.schema.json"
FIXTURES_DIR = CONTRACT_DIR / "golden_fixtures"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Pure-Python JSON Schema Draft 2020-12 Validator (zero extra dependencies)
# ---------------------------------------------------------------------------


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return a == b


def _matches_json_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    raise AssertionError(f"Unsupported JSON Schema type: {expected!r}")


def _resolve_ref(root_schema: dict[str, Any], ref: str) -> dict[str, Any]:
    if not ref.startswith("#/"):
        raise AssertionError(f"Only internal JSON Pointer $ref supported, got {ref!r}")
    node: Any = root_schema
    for raw_part in ref[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or part not in node:
            raise AssertionError(f"Unresolvable $ref: {ref!r}")
        node = node[part]
    if not isinstance(node, dict):
        raise AssertionError(f"$ref {ref!r} did not resolve to an object schema")
    return node


def validate_against_schema(
    instance: Any,
    schema: dict[str, Any],
    *,
    root_schema: dict[str, Any] | None = None,
    path: str = "$",
) -> list[str]:
    """Validate `instance` against a JSON Schema Draft 2020-12 schema and return error messages."""
    root = root_schema if root_schema is not None else schema
    errors: list[str] = []

    if "$ref" in schema:
        target = _resolve_ref(root, schema["$ref"])
        errors.extend(validate_against_schema(instance, target, root_schema=root, path=path))

    if "const" in schema:
        if not _json_equal(instance, schema["const"]):
            errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")

    if "enum" in schema:
        if not any(_json_equal(instance, option) for option in schema["enum"]):
            errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    if "type" in schema:
        expected_types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_matches_json_type(instance, t) for t in expected_types):
            errors.append(f"{path}: expected type {expected_types!r}, got {type(instance).__name__} ({instance!r})")
            return errors

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if not math.isfinite(instance):
            errors.append(f"{path}: number must be finite")
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: {instance} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: {instance} >= exclusiveMaximum {schema['exclusiveMaximum']}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: string length {len(instance)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: string length {len(instance)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            errors.append(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: array length {len(instance)} > maxItems {schema['maxItems']}")
        if schema.get("uniqueItems"):
            for i in range(len(instance)):
                for j in range(i + 1, len(instance)):
                    if _json_equal(instance[i], instance[j]):
                        errors.append(f"{path}: duplicate array items at indices {i} and {j}")
                        break
        if "items" in schema and isinstance(schema["items"], dict):
            item_schema = schema["items"]
            for idx, item in enumerate(instance):
                errors.extend(
                    validate_against_schema(item, item_schema, root_schema=root, path=f"{path}[{idx}]")
                )
        if "contains" in schema:
            contains_schema = schema["contains"]
            match_count = sum(
                1
                for item in instance
                if not validate_against_schema(item, contains_schema, root_schema=root, path=path)
            )
            min_contains = schema.get("minContains", 1)
            max_contains = schema.get("maxContains")
            if match_count < min_contains:
                errors.append(f"{path}: contains matched {match_count} items, expected >= {min_contains}")
            if max_contains is not None and match_count > max_contains:
                errors.append(f"{path}: contains matched {match_count} items, expected <= {max_contains}")

    if isinstance(instance, dict):
        for req_key in schema.get("required", []):
            if req_key not in instance:
                errors.append(f"{path}: missing required property {req_key!r}")

        props = schema.get("properties", {})
        prop_names_schema = schema.get("propertyNames")
        additional = schema.get("additionalProperties", True)

        for key, val in instance.items():
            if prop_names_schema is not None:
                errors.extend(
                    validate_against_schema(key, prop_names_schema, root_schema=root, path=f"{path}.<key:{key}>")
                )
            if key in props:
                errors.extend(
                    validate_against_schema(val, props[key], root_schema=root, path=f"{path}.{key}")
                )
            elif additional is False:
                errors.append(f"{path}: unexpected additional property {key!r}")
            elif isinstance(additional, dict):
                errors.extend(
                    validate_against_schema(val, additional, root_schema=root, path=f"{path}.{key}")
                )

    if "allOf" in schema:
        for idx, sub in enumerate(schema["allOf"]):
            errors.extend(validate_against_schema(instance, sub, root_schema=root, path=f"{path}<allOf:{idx}>"))

    if "anyOf" in schema:
        if not any(
            not validate_against_schema(instance, sub, root_schema=root, path=path)
            for sub in schema["anyOf"]
        ):
            errors.append(f"{path}: value did not match anyOf branches")

    if "oneOf" in schema:
        matches = sum(
            1
            for sub in schema["oneOf"]
            if not validate_against_schema(instance, sub, root_schema=root, path=path)
        )
        if matches != 1:
            errors.append(f"{path}: expected exactly 1 oneOf match, got {matches}")

    if "not" in schema:
        if not validate_against_schema(instance, schema["not"], root_schema=root, path=path):
            errors.append(f"{path}: value matched forbidden 'not' schema")

    if "if" in schema:
        if not validate_against_schema(instance, schema["if"], root_schema=root, path=path):
            if "then" in schema:
                errors.extend(validate_against_schema(instance, schema["then"], root_schema=root, path=path))
        elif "else" in schema:
            errors.extend(validate_against_schema(instance, schema["else"], root_schema=root, path=path))

    return errors


def _validate_def(schema: dict[str, Any], def_name: str, instance: Any) -> list[str]:
    """Validate `instance` against `#/$defs/<def_name>` (plus optional jsonschema cross-check)."""
    ref_schema = {"$ref": f"#/$defs/{def_name}"}
    errors = validate_against_schema(instance, ref_schema, root_schema=schema, path=def_name)

    try:
        import jsonschema  # type: ignore[import-not-found]
    except ImportError:
        return errors

    wrapped = {
        "$schema": schema["$schema"],
        "$defs": schema["$defs"],
        "$ref": f"#/$defs/{def_name}",
    }
    validator = jsonschema.Draft202012Validator(wrapped)
    lib_errors = [e.message for e in validator.iter_errors(instance)]
    assert bool(errors) == bool(lib_errors), (
        f"Stdlib validator ({errors}) and jsonschema ({lib_errors}) disagreed on {def_name}"
    )
    return errors


# ---------------------------------------------------------------------------
# 1. Schema Structural Integrity
# ---------------------------------------------------------------------------


def test_protocol_schema_integrity_and_required_defs():
    schema = _load_json(SCHEMA_PATH)
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    defs = schema["$defs"]

    required_defs = {
        "HealthResponse",
        "StatusResponse",
        "ColabStatus",
        "RefineModelDescriptor",
        "JobSubmission",
        "ReconstructionConfig",
        "TrainingConfig",
        "RefineConfig",
        "FileManifestEntry",
        "FileUploadResponse",
        "JobCreatedResponse",
        "JobStatusResponse",
        "JobEvent",
        "ArtifactMetadata",
        "ErrorResponse",
        "KernelJobInput",
        "KernelNDJSONEvent",
    }
    missing = required_defs - set(defs.keys())
    assert not missing, f"Missing required $defs in protocol.schema.json: {sorted(missing)}"

    # Walk the entire schema to ensure every $ref resolves and every regex compiles.
    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if "$ref" in node:
                _resolve_ref(schema, node["$ref"])
            if "pattern" in node:
                re.compile(node["pattern"])
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(schema)


# ---------------------------------------------------------------------------
# 2. Valid Golden Fixtures Conform to Schema + Protocol Validators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fixture_name", "def_name"),
    [
        ("valid_health.json", "HealthResponse"),
        ("valid_status_colab.json", "StatusResponse"),
        ("valid_reconstruct_single_camera.json", "JobSubmission"),
        ("valid_reconstruct_multicam_pairs.json", "JobSubmission"),
        ("valid_train_gsplat.json", "JobSubmission"),
        ("valid_refine_water_reflective.json", "JobSubmission"),
        ("valid_refine_fill_angles.json", "JobSubmission"),
        ("valid_job_created.json", "JobCreatedResponse"),
        ("valid_job_status.json", "JobStatusResponse"),
        ("valid_kernel_job_input.json", "KernelJobInput"),
    ],
)
def test_valid_single_object_golden_fixtures(fixture_name: str, def_name: str):
    schema = _load_json(SCHEMA_PATH)
    payload = _load_json(FIXTURES_DIR / fixture_name)
    errors = _validate_def(schema, def_name, payload)
    assert not errors, f"{fixture_name} failed {def_name} schema validation: {errors}"
    root_errors = validate_against_schema(payload, schema, root_schema=schema, path="$")
    assert not root_errors, f"{fixture_name} failed root schema validation: {root_errors}"


@pytest.mark.parametrize(
    ("fixture_name", "def_name"),
    [
        ("valid_events_stream.json", "JobEvent"),
        ("valid_error_responses.json", "ErrorResponse"),
        ("valid_kernel_ndjson_events.json", "KernelNDJSONEvent"),
    ],
)
def test_valid_array_golden_fixtures(fixture_name: str, def_name: str):
    schema = _load_json(SCHEMA_PATH)
    items = _load_json(FIXTURES_DIR / fixture_name)
    assert isinstance(items, list) and len(items) > 0
    for idx, item in enumerate(items):
        errors = _validate_def(schema, def_name, item)
        assert not errors, f"{fixture_name}[{idx}] failed {def_name} schema validation: {errors}"
        root_errors = validate_against_schema(item, schema, root_schema=schema, path="$")
        assert not root_errors, f"{fixture_name}[{idx}] failed root schema validation: {root_errors}"


def test_valid_events_stream_covers_required_kinds_and_monotonic_sequence():
    events = _load_json(FIXTURES_DIR / "valid_events_stream.json")
    sequences = [ev["sequence"] for ev in events]
    assert sequences == list(range(1, len(events) + 1))

    kinds = {ev["kind"] for ev in events}
    expected_kinds = {"started", "loading", "progress", "artifact", "eval", "warning", "finished"}
    assert expected_kinds <= kinds, f"Missing event kinds: {sorted(expected_kinds - kinds)}"

    assert any(ev.get("reconstruction", {}).get("cameraGroups") for ev in events)
    assert any(ev.get("training") for ev in events)
    assert any(ev.get("gpu") for ev in events)
    assert any(ev.get("eval") for ev in events)
    assert any(ev.get("artifact") for ev in events)
    assert any(ev.get("result") for ev in events)


@pytest.mark.parametrize(
    "fixture_name",
    [
        "valid_reconstruct_single_camera.json",
        "valid_reconstruct_multicam_pairs.json",
        "valid_train_gsplat.json",
        "valid_refine_water_reflective.json",
        "valid_refine_fill_angles.json",
    ],
)
def test_valid_submission_fixtures_pass_protocol_validator(fixture_name: str):
    schema = _load_json(SCHEMA_PATH)
    payload = _load_json(FIXTURES_DIR / fixture_name)
    normalized = validate_job_submission(
        payload,
        allowed_refine_models=("difix_ref", "genfusion", "mock"),
    )
    assert normalized["stage"] == payload["stage"]
    if payload["stage"] in ("reconstruct", "train"):
        assert "refineConfig" not in normalized
    else:
        assert "refineConfig" in normalized

    # Normalized payload must also conform cleanly to the wire schema.
    errors = _validate_def(schema, "JobSubmission", normalized)
    assert not errors, f"Normalized {fixture_name} failed JobSubmission schema: {errors}"


# ---------------------------------------------------------------------------
# 3. Invalid Submission Vectors Rejected by Protocol Validator (and Schema where Structural)
# ---------------------------------------------------------------------------


_STRUCTURAL_SCHEMA_INVALID_CASES = frozenset(
    {
        "path_traversal_in_files",
        "absolute_path_in_files",
        "invalid_sha256_digest",
        "contradictory_matcher_and_match_pairs_path",
        "pairs_matcher_missing_match_pairs_path",
        "invalid_camera_group_name_traversal",
        "splat_role_in_non_refine_stage",
        "refine_missing_splat_file",
        "refine_non_ply_splat_file",
        "missing_meters_per_source_unit_with_surface_constraints",
        "out_of_range_distill_steps_high",
        "out_of_range_distill_steps_zero",
        "out_of_range_anchor_real_view_weight",
        "fill_angles_too_few_target_cameras",
        "unsupported_mode_for_refine_model",
        "missing_required_capture_frames_for_difix_ref",
        "missing_required_reconstruction_for_difix_ref",
    }
)


def test_invalid_submissions_rejected_by_protocol_and_schema():
    schema = _load_json(SCHEMA_PATH)
    cases = _load_json(FIXTURES_DIR / "invalid_submissions.json")
    assert isinstance(cases, list) and len(cases) >= 20

    valid_error_codes = set(schema["$defs"]["ErrorCode"]["enum"])
    seen_names: set[str] = set()

    for case in cases:
        name = case["name"]
        assert name not in seen_names, f"Duplicate invalid fixture case name: {name!r}"
        seen_names.add(name)
        assert case["expectedErrorCode"] in valid_error_codes

        allowed_models = case.get("allowedRefineModels", ["difix_ref", "genfusion", "mock"])
        with pytest.raises(ValueError):
            validate_job_submission(
                case["payload"],
                allowed_refine_models=allowed_models,
            )

        if name in _STRUCTURAL_SCHEMA_INVALID_CASES:
            schema_errors = _validate_def(schema, "JobSubmission", case["payload"])
            assert schema_errors, f"Expected structural schema rejection for {name!r}, but schema accepted it"


# ---------------------------------------------------------------------------
# 4. Live Worker Runtime Payloads Conform to Schema (Zero Drift Proof)
# ---------------------------------------------------------------------------


def test_runtime_worker_responses_and_events_conform_to_schema(tmp_path: Path, monkeypatch):
    schema = _load_json(SCHEMA_PATH)
    store = JobStore(tmp_path / "conformance-data")
    runner = MockRunner(store, step_delay_seconds=0.0, enabled_refine_models=("mock", "difix_ref"))

    # 1. HealthResponse from MockRunner
    health = {
        "ok": True,
        "protocolVersion": 1,
        "workerId": "worker-conformance",
        **runner.health_metadata(),
    }
    assert not _validate_def(schema, "HealthResponse", health)

    # 2. StatusResponse from ColabBridgeRunner (mocked colab binary)
    from splat_compute_worker import colab_bridge

    monkeypatch.setattr(colab_bridge, "resolve_colab_binary", lambda _b="colab": "/usr/local/bin/colab")
    colab_runner = ColabBridgeRunner(
        store,
        config=ColabBridgeConfig(gpu="L4"),
        command_runner=lambda args, timeout: subprocess.CompletedProcess(
            args, 0, "Current balance: 123.45\nUsage rate: 2.73/hr\nActive sessions: 1\n", ""
        ),
    )
    colab_health = {
        "ok": True,
        "protocolVersion": 1,
        "workerId": "worker-colab",
        **colab_runner.health_metadata(),
    }
    assert not _validate_def(schema, "HealthResponse", colab_health)
    assert not _validate_def(schema, "StatusResponse", colab_runner.status_metadata(force_refresh=True))

    # 3. JobCreatedResponse, FileUploadResponse, JobStatusResponse, JobListResponse, JobEvent
    frame = b"fake-jpeg-bytes"
    rec, created = store.create_or_get_job(
        {
            "jobId": "job-live-recon-1",
            "stage": "reconstruct",
            "attemptId": "att-live-1",
            "sourceCaptureId": "cap-live-1",
            "files": [
                {
                    "role": "capture",
                    "relativePath": "cam-01/frame_001.jpg",
                    "byteCount": len(frame),
                    "sha256": sha256_bytes(frame),
                }
            ],
        }
    )
    assert created is True
    assert not _validate_def(schema, "JobCreatedResponse", store.creation_response(rec))

    upload_resp = store.receive_file_chunk(
        job_id=rec.job_id,
        role="capture",
        relative_path="cam-01/frame_001.jpg",
        offset=0,
        total_bytes=len(frame),
        expected_sha256=sha256_bytes(frame),
        is_final=True,
        data=frame,
    )
    assert not _validate_def(schema, "FileUploadResponse", upload_resp)

    import threading

    cancel_ev = threading.Event()
    store.mark_state(rec.job_id, "running")
    runner.execute(rec, cancel_ev)

    rec_final = store.get_job(rec.job_id)
    assert rec_final is not None and rec_final.state == "succeeded"
    assert not _validate_def(schema, "JobStatusResponse", store.status_dict(rec_final))
    assert not _validate_def(schema, "JobListResponse", {"jobs": store.query_jobs()})

    events = store.read_events_after(rec.job_id, 0)
    assert len(events) > 0
    for ev in events:
        errors = _validate_def(schema, "JobEvent", ev)
        assert not errors, f"Runtime reconstruct JobEvent failed schema validation: {errors}"

    # 4. Runtime train job events & status
    train_rec, _ = store.create_or_get_job(
        {
            "jobId": "job-live-train-1",
            "stage": "train",
            "attemptId": "att-live-train-1",
            "sourceCaptureId": "cap-live-1",
            "trainingConfig": {"iterations": 200, "maxSplats": 10000},
            "files": [
                {
                    "role": "capture",
                    "relativePath": "cam-01/frame_001.jpg",
                    "byteCount": len(frame),
                    "sha256": sha256_bytes(frame),
                }
            ],
        }
    )
    assert not _validate_def(schema, "JobCreatedResponse", store.creation_response(train_rec))
    store.mark_state(train_rec.job_id, "running")
    runner.execute(train_rec, cancel_ev)
    train_final = store.get_job(train_rec.job_id)
    assert train_final is not None and train_final.state == "succeeded"
    assert not _validate_def(schema, "JobStatusResponse", store.status_dict(train_final))
    for ev in store.read_events_after(train_rec.job_id, 0):
        errors = _validate_def(schema, "JobEvent", ev)
        assert not errors, f"Runtime train JobEvent failed schema validation: {errors}"

    # 5. Runtime refine job events & status (including eval + surfaceConstraints)
    import struct

    ply_header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "element vertex 4\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    ply_bytes = ply_header + b"".join(
        struct.pack("<14f", float(i), 0.0, 0.0, 0.1, 0.2, 0.3, 2.0, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0)
        for i in range(4)
    )
    refine_rec, _ = store.create_or_get_job(
        {
            "jobId": "job-live-refine-1",
            "stage": "refine",
            "attemptId": "att-live-refine-1",
            "sourceCaptureId": "cap-live-1",
            "refineConfig": {
                "mode": "water_reflective",
                "model": "mock",
                "strength": "balanced",
                "distillSteps": 200,
                "metersPerSourceUnit": 1.0,
                "surfaceConstraints": [
                    {
                        "kind": "water",
                        "center": [0.0, 0.0, 0.0],
                        "rotationXYZW": [0.0, 0.0, 0.0, 1.0],
                        "halfExtentsXZ": [2.0, 3.0],
                        "thicknessMeters": 0.25,
                    }
                ],
            },
            "files": [
                {
                    "role": "splat",
                    "relativePath": "parent.ply",
                    "byteCount": len(ply_bytes),
                    "sha256": sha256_bytes(ply_bytes),
                }
            ],
        },
        allowed_refine_models=runner.enabled_refine_models(),
    )
    assert not _validate_def(schema, "JobCreatedResponse", store.creation_response(refine_rec))
    splat_upload = store.receive_file_chunk(
        job_id=refine_rec.job_id,
        role="splat",
        relative_path="parent.ply",
        offset=0,
        total_bytes=len(ply_bytes),
        expected_sha256=sha256_bytes(ply_bytes),
        is_final=True,
        data=ply_bytes,
    )
    assert not _validate_def(schema, "FileUploadResponse", splat_upload)
    store.mark_state(refine_rec.job_id, "running")
    runner.execute(refine_rec, cancel_ev)
    refine_final = store.get_job(refine_rec.job_id)
    assert refine_final is not None and refine_final.state == "succeeded"
    assert not _validate_def(schema, "JobStatusResponse", store.status_dict(refine_final))
    for ev in store.read_events_after(refine_rec.job_id, 0):
        errors = _validate_def(schema, "JobEvent", ev)
        assert not errors, f"Runtime refine JobEvent failed schema validation: {errors}"
