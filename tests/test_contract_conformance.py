"""Contract conformance tests for Splats Compute HTTP v1 JSON Schema and golden fixtures."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from splat_gpu_kernels import cli as kernels_cli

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
        "DriveDropbox",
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
        ("valid_refine_brushed_repair.json", "JobSubmission"),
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


# ---------------------------------------------------------------------------
# 3. Invalid Submission Vectors Rejected by Structural JSON Schema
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
        "negative_eval_split_every",
        "drive_dropbox_directory_traversal",
    }
)


def test_invalid_submissions_rejected_by_schema():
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

        if name in _STRUCTURAL_SCHEMA_INVALID_CASES:
            schema_errors = _validate_def(schema, "JobSubmission", case["payload"])
            assert schema_errors, f"Expected structural schema rejection for {name!r}, but schema accepted it"


# ---------------------------------------------------------------------------
# 4. Docs Example & Stateless Kernel NDJSON Output Conform to Schema
# ---------------------------------------------------------------------------


def test_http_v1_spec_refine_doc_example_conforms_to_schema():
    schema = _load_json(SCHEMA_PATH)
    spec_path = REPO_ROOT / "docs" / "http-v1-spec.md"
    text = spec_path.read_text(encoding="utf-8")
    section = text.split('#### `stage: "refine"` Submission', 1)[1]
    match = re.search(r"```json\s*(\{.*?\})\s*```", section, re.DOTALL)
    assert match is not None, "Expected refine JSON example in docs/http-v1-spec.md"
    example = json.loads(match.group(1))
    for f in example["files"]:
        if f["sha256"] == "...":
            f["sha256"] = "0" * 64
    errors = _validate_def(schema, "JobSubmission", example)
    assert not errors, f"docs/http-v1-spec.md refine example failed JobSubmission schema: {errors}"
    assert {f["role"] for f in example["files"]} == {"splat", "capture", "reconstruction"}
    assert example["refineConfig"]["model"] == "difix_ref"


def test_kernel_cli_emitted_ndjson_events_conform_to_schema(tmp_path: Path, monkeypatch):
    schema = _load_json(SCHEMA_PATH)

    def _fake_train(sub: dict[str, Any], *, inputs_dir: Path, output_dir: Path, emit_fn: Any, **kw: Any):
        emit_fn(
            {
                "kind": "progress",
                "phase": "training",
                "subphase": "gsplat",
                "detail": "Step 100 / 100",
                "current": 100,
                "total": 100,
            }
        )
        emit_fn(
            {
                "kind": "artifact",
                "phase": "exporting",
                "detail": "Final trained PLY ready",
                "remoteArtifact": {
                    "kind": "splat-ply",
                    "label": "gsplat_100.ply",
                    "remotePath": str(output_dir / "gsplat_100.ply"),
                    "step": 100,
                },
            }
        )
        emit_fn({"kind": "finished", "phase": "completed", "detail": "Trained 100 steps on GPU"})
        return {}

    monkeypatch.setattr(kernels_cli, "run_train_job", _fake_train)

    job_dir = tmp_path / "job_in"
    out_dir = tmp_path / "job_out"
    ev_file = tmp_path / "events.jsonl"
    job_dir.mkdir()
    (job_dir / "submission.json").write_text(json.dumps({"stage": "train"}), encoding="utf-8")

    rc = kernels_cli.main(
        ["run", "--job-dir", str(job_dir), "--output-dir", str(out_dir), "--events-out", str(ev_file)]
    )
    assert rc == 0
    lines = [ln for ln in ev_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 3
    for idx, ln in enumerate(lines):
        ev = json.loads(ln)
        errors = _validate_def(schema, "KernelNDJSONEvent", ev)
        assert not errors, f"KernelNDJSONEvent[{idx}] failed schema validation: {errors}"
