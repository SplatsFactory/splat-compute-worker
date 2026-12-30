"""CPU-only tests for MON-51 Phase 2A multi-camera reconstruction & strict undistortion."""

from __future__ import annotations

import hashlib
import sqlite3
import sys
import tarfile
import types
from pathlib import Path
from typing import Any

import pytest

from splat_gpu_kernels import cli as kernels_cli
from splat_gpu_kernels import reconstruct as colmap_utils
from splat_gpu_kernels.reconstruct import normalize_camera_model_name, run_mapping
from splat_gpu_kernels.train import gsplat_trainer


def _file_entry(role: str, rel: str, payload: bytes = b"x") -> dict[str, Any]:
    return {
        "role": role,
        "relativePath": rel,
        "byteCount": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _seed_multicam_images(images_dir: Path, groups: dict[str, list[str]]) -> list[str]:
    names: list[str] = []
    for grp, files in groups.items():
        grp_dir = images_dir / grp
        grp_dir.mkdir(parents=True, exist_ok=True)
        for fname in files:
            (grp_dir / fname).write_bytes(b"img-bytes")
            names.append(f"{grp}/{fname}")
    return sorted(names)


def _create_colmap_db(db_path: Path, rows: list[tuple[int, str, int, int]]) -> None:
    """Create minimal COLMAP SQLite database. rows: (image_id, name, camera_id, model_id)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    try:
        con.execute("CREATE TABLE IF NOT EXISTS cameras (camera_id INTEGER PRIMARY KEY, model INTEGER)")
        con.execute("CREATE TABLE IF NOT EXISTS images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        for img_id, name, cam_id, model_id in rows:
            con.execute("INSERT OR REPLACE INTO cameras (camera_id, model) VALUES (?, ?)", (cam_id, model_id))
            con.execute(
                "INSERT OR REPLACE INTO images (image_id, name, camera_id) VALUES (?, ?, ?)",
                (img_id, name, cam_id),
            )
        con.commit()
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 1. Camera model normalization & pycolmap 4.x extract_features_compat
# ---------------------------------------------------------------------------


def test_normalize_camera_model_name_and_extract_features_compat():
    assert normalize_camera_model_name("simple-radial") == "SIMPLE_RADIAL"
    assert normalize_camera_model_name("opencv-fisheye") == "OPENCV_FISHEYE"

    fake = _FakeExtractPycolmap()
    colmap_utils.extract_features_compat(
        fake,
        Path("/work/db"),
        Path("/imgs"),
        camera_mode=fake.CameraMode.SINGLE,
        camera_model="SIMPLE_RADIAL",
    )
    assert fake.calls[0]["db"] == "/work/db"
    assert fake.calls[0]["images"] == "/imgs"
    assert fake.calls[0]["camera_model"] == "SIMPLE_RADIAL"
    assert "device" not in fake.calls[0]

    colmap_utils.extract_features_compat(
        fake,
        "/db",
        "/imgs",
        camera_mode=fake.CameraMode.AUTO,
        camera_model="OPENCV",
        device="cuda",
    )
    assert fake.calls[1]["camera_model"] == "OPENCV"
    assert fake.calls[1]["device"] == "cuda"


# ---------------------------------------------------------------------------
# 2. Homogeneous per_folder & heterogeneous per-group extraction
# ---------------------------------------------------------------------------


class _FakeExtractPycolmap:
    class CameraMode:
        SINGLE = "SINGLE"
        AUTO = "AUTO"
        PER_FOLDER = "PER_FOLDER"

    class CameraModelId:
        SIMPLE_RADIAL = 2
        OPENCV = 4
        OPENCV_FISHEYE = 5

    class ImageReaderOptions:
        def __init__(self, camera_model: str):
            self.camera_model = camera_model

    def __init__(self, *, write_db: bool = False, override_model_id: dict[str, int] | None = None, share_cam_id: bool = False):
        self.calls: list[dict[str, Any]] = []
        self._write_db = write_db
        self._override_model_id = override_model_id or {}
        self._share_cam_id = share_cam_id
        self._next_cam_id = 1
        self._next_img_id = 1

    def extract_features(self, db_path: str, image_path: str, *, camera_mode, reader_options, image_names=None, **kwargs):
        self.calls.append(
            {
                "db": db_path,
                "images": image_path,
                "camera_mode": camera_mode,
                "camera_model": reader_options.camera_model,
                "image_names": list(image_names) if image_names is not None else None,
                **kwargs,
            }
        )
        if self._write_db and image_names:
            cam_id = 1 if self._share_cam_id else self._next_cam_id
            self._next_cam_id += 1
            model_id = getattr(self.CameraModelId, reader_options.camera_model, 2)
            rows = []
            for nm in image_names:
                rows.append((self._next_img_id, nm, cam_id, self._override_model_id.get(nm, model_id)))
                self._next_img_id += 1
            _create_colmap_db(Path(db_path), rows)


def test_extract_features_grouped_homogeneous_modes(tmp_path: Path):
    imgs = tmp_path / "capture"
    names = _seed_multicam_images(imgs, {"cam-01-wide": ["a.jpg"], "cam-02-ultra": ["b.jpg"]})

    # Legacy singleCamera=True -> SINGLE
    fake_single = _FakeExtractPycolmap()
    colmap_utils.extract_features_grouped(
        fake_single, tmp_path / "db1.db", imgs, {"singleCamera": True, "cameraModel": "SIMPLE_RADIAL"}, image_names=names
    )
    assert len(fake_single.calls) == 1
    assert fake_single.calls[0]["camera_mode"] == "SINGLE"
    assert fake_single.calls[0]["image_names"] is None

    # Legacy singleCamera=False -> AUTO
    fake_auto = _FakeExtractPycolmap()
    colmap_utils.extract_features_grouped(
        fake_auto, tmp_path / "db2.db", imgs, {"singleCamera": False, "cameraModel": "OPENCV"}, image_names=names
    )
    assert len(fake_auto.calls) == 1
    assert fake_auto.calls[0]["camera_mode"] == "AUTO"
    assert fake_auto.calls[0]["camera_model"] == "OPENCV"

    # Homogeneous per_folder -> PER_FOLDER
    fake_pf = _FakeExtractPycolmap()
    group_models = colmap_utils.extract_features_grouped(
        fake_pf,
        tmp_path / "db3.db",
        imgs,
        {
            "cameraGrouping": "per_folder",
            "cameraModelsByGroup": {"cam-01-wide": "opencv", "cam-02-ultra": "opencv"},
            "cameraModel": "SIMPLE_RADIAL",
        },
        image_names=names,
    )
    assert len(fake_pf.calls) == 1
    assert fake_pf.calls[0]["camera_mode"] == "PER_FOLDER"
    assert fake_pf.calls[0]["camera_model"] == "OPENCV"
    assert group_models == {"cam-01-wide": "OPENCV", "cam-02-ultra": "OPENCV"}


def test_extract_features_grouped_heterogeneous_and_db_verification(tmp_path: Path):
    imgs = tmp_path / "capture"
    names = _seed_multicam_images(
        imgs,
        {
            "cam-01-wide": ["w1.jpg", "w2.jpg"],
            "cam-02-ultra": ["u1.jpg"],
            "cam-03-tele": ["t1.jpg"],
        },
    )
    cfg = {
        "cameraGrouping": "per_folder",
        "cameraModel": "SIMPLE_RADIAL",
        "cameraModelsByGroup": {
            "cam-01-wide": "simple-radial",
            "cam-02-ultra": "opencv",
            "cam-03-tele": "simple-radial",
        },
    }

    fake_ok = _FakeExtractPycolmap(write_db=True)
    db_ok = tmp_path / "ok.db"
    result = colmap_utils.extract_features_grouped(fake_ok, db_ok, imgs, cfg, image_names=names)
    assert result == {
        "cam-01-wide": "SIMPLE_RADIAL",
        "cam-02-ultra": "OPENCV",
        "cam-03-tele": "SIMPLE_RADIAL",
    }
    assert [(c["camera_mode"], c["camera_model"], c["image_names"]) for c in fake_ok.calls] == [
        ("SINGLE", "SIMPLE_RADIAL", ["cam-01-wide/w1.jpg", "cam-01-wide/w2.jpg"]),
        ("SINGLE", "OPENCV", ["cam-02-ultra/u1.jpg"]),
        ("SINGLE", "SIMPLE_RADIAL", ["cam-03-tele/t1.jpg"]),
    ]

    # Wrong camera model ID in SQLite must fail loudly.
    fake_bad_model = _FakeExtractPycolmap(write_db=True, override_model_id={"cam-02-ultra/u1.jpg": 2})
    with pytest.raises(RuntimeError, match="got camera model ID 2, expected 4"):
        colmap_utils.extract_features_grouped(
            fake_bad_model, tmp_path / "bad_model.db", imgs, cfg, image_names=names
        )

    # Shared camera_id across heterogeneous groups (even with matching model IDs) must fail loudly.
    fake_shared = _FakeExtractPycolmap(write_db=True, share_cam_id=True)
    with pytest.raises(RuntimeError, match="got camera model ID 2, expected 4"):
        colmap_utils.extract_features_grouped(
            fake_shared, tmp_path / "shared_diff_model.db", imgs, cfg, image_names=names
        )

    db_shared_same_model = tmp_path / "shared_same_model.db"
    _create_colmap_db(
        db_shared_same_model,
        [
            (1, "cam-01-wide/w1.jpg", 1, 2),
            (2, "cam-01-wide/w2.jpg", 1, 2),
            (3, "cam-02-ultra/u1.jpg", 2, 4),
            (4, "cam-03-tele/t1.jpg", 1, 2),
        ],
    )
    with pytest.raises(RuntimeError, match="unexpectedly shared"):
        colmap_utils.verify_database_camera_models(
            fake_ok,
            db_shared_same_model,
            {"cam-01-wide": "SIMPLE_RADIAL", "cam-02-ultra": "OPENCV", "cam-03-tele": "SIMPLE_RADIAL"},
            names,
        )


# ---------------------------------------------------------------------------
# 3. Custom matchPairs validation & matching invocation
# ---------------------------------------------------------------------------


def test_resolve_match_pairs_file_and_matching(tmp_path: Path):
    inputs = tmp_path / "inputs"
    cap = inputs / "capture"
    recon = inputs / "reconstruction"
    recon.mkdir(parents=True, exist_ok=True)
    _seed_multicam_images(cap, {"cam-01-wide": ["a.jpg", "b.jpg"], "cam-02-ultra": ["c.jpg"]})

    pairs_content = (
        "# cross-camera pairs\n"
        "\n"
        "cam-01-wide/a.jpg cam-02-ultra/c.jpg\n"
        "cam-01-wide/a.jpg cam-01-wide/b.jpg\n"
    )
    (recon / "colmap-match-pairs.txt").write_text(pairs_content, encoding="utf-8")
    sub = {
        "reconstructionConfig": {"matcher": "pairs", "matchPairsPath": "colmap-match-pairs.txt"},
        "files": [_file_entry("reconstruction", "colmap-match-pairs.txt", pairs_content.encode("utf-8"))],
    }
    resolved_path, pair_count = colmap_utils.resolve_match_pairs_file(sub, inputs, cap)
    assert resolved_path == (recon / "colmap-match-pairs.txt").resolve()
    assert pair_count == 2

    # Missing image referenced in pair line -> ValueError
    (recon / "bad_missing.txt").write_text("cam-01-wide/a.jpg cam-02-ultra/missing.jpg\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing image"):
        colmap_utils.resolve_match_pairs_file(
            {
                "reconstructionConfig": {"matcher": "pairs", "matchPairsPath": "bad_missing.txt"},
                "files": [_file_entry("reconstruction", "bad_missing.txt")],
            },
            inputs,
            cap,
        )

    # Traversal inside pair line -> ValueError
    (recon / "bad_trav.txt").write_text("cam-01-wide/a.jpg ../../etc/passwd\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Path traversal"):
        colmap_utils.resolve_match_pairs_file(
            {
                "reconstructionConfig": {"matcher": "pairs", "matchPairsPath": "bad_trav.txt"},
                "files": [_file_entry("reconstruction", "bad_trav.txt")],
            },
            inputs,
            cap,
        )

    # Symlinked match-pairs file -> ValueError
    secret = tmp_path / "secret.txt"
    secret.write_text("cam-01-wide/a.jpg cam-01-wide/b.jpg\n", encoding="utf-8")
    sym = recon / "sym_pairs.txt"
    sym.symlink_to(secret)
    with pytest.raises(ValueError, match="Symlink"):
        colmap_utils.resolve_match_pairs_file(
            {
                "reconstructionConfig": {"matcher": "pairs", "matchPairsPath": "sym_pairs.txt"},
                "files": [_file_entry("reconstruction", "sym_pairs.txt")],
            },
            inputs,
            cap,
        )

    # Empty pairs file -> ValueError
    (recon / "empty.txt").write_text("# only comments\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="0 image pairs"):
        colmap_utils.resolve_match_pairs_file(
            {
                "reconstructionConfig": {"matcher": "pairs", "matchPairsPath": "empty.txt"},
                "files": [_file_entry("reconstruction", "empty.txt")],
            },
            inputs,
            cap,
        )

    # pycolmap 4.x match_image_pairs + ImportedPairingOptions
    calls: list[Any] = []

    class _FakeImportedOpts:
        def __init__(self):
            self.match_list_path = None

    fake_v4 = types.SimpleNamespace(
        ImportedPairingOptions=_FakeImportedOpts,
        match_image_pairs=lambda db, pairing_options, **kw: calls.append((db, pairing_options.match_list_path, kw)),
        has_cuda=False,
    )
    colmap_utils.run_custom_pairs_matching(fake_v4, tmp_path / "db.db", resolved_path)
    assert calls == [(str(tmp_path / "db.db"), str(resolved_path), {})]

    # Legacy match_pairs fallback
    legacy_calls: list[Any] = []
    fake_legacy = types.SimpleNamespace(
        match_pairs=lambda db, pairs, **kw: legacy_calls.append((db, pairs, kw)),
        has_cuda=False,
    )
    colmap_utils.run_custom_pairs_matching(fake_legacy, tmp_path / "db.db", resolved_path)
    assert legacy_calls == [(str(tmp_path / "db.db"), str(resolved_path), {})]

    # Missing both APIs fails loudly
    with pytest.raises(RuntimeError, match="match_image_pairs"):
        colmap_utils.run_custom_pairs_matching(types.SimpleNamespace(), tmp_path / "db.db", resolved_path)


# ---------------------------------------------------------------------------
# 4. Per-lens registration breakdown & runner/remote_payload parity
# ---------------------------------------------------------------------------


def _make_fake_reconstruct_pycolmap(
    image_names: list[str],
    *,
    registered_subset: set[str],
    cam_models_by_group: dict[str, str],
) -> tuple[types.ModuleType, dict[str, Any]]:
    trace: dict[str, Any] = {"extract": [], "match_pairs": [], "mapped": []}

    class _Cam:
        def __init__(self, model: str):
            self.model = model

    class _Img:
        def __init__(self, name: str, cam_id: int, reg: bool):
            self.name = name
            self.camera_id = cam_id
            self.has_pose = reg
            self.frame_id = name
            self.num_points3D = 100

    class _Pt:
        xyz = [1.0, 2.0, 3.0]
        color = [120, 140, 160]

    class _Model:
        def __init__(self):
            groups = sorted({colmap_utils.image_group_name(n) for n in image_names})
            grp_to_cid = {g: i + 1 for i, g in enumerate(groups)}
            self.cameras = {cid: _Cam(cam_models_by_group[g]) for g, cid in grp_to_cid.items()}
            self.images = {
                i + 1: _Img(nm, grp_to_cid[colmap_utils.image_group_name(nm)], nm in registered_subset)
                for i, nm in enumerate(image_names)
            }
            self.points3D = {1: _Pt(), 2: _Pt()}

        def num_reg_images(self) -> int:
            return sum(1 for im in self.images.values() if im.has_pose)

        def num_points3D(self) -> int:
            return len(self.points3D)

        def compute_mean_reprojection_error(self) -> float:
            return 0.5

        def write_binary(self, out_dir: str) -> None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / "cameras.bin").write_bytes(b"bin")

        def write_text(self, out_dir: str) -> None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / "cameras.txt").write_text("# cam\n", encoding="utf-8")

    mod = types.ModuleType("pycolmap")
    mod.CameraMode = types.SimpleNamespace(SINGLE="SINGLE", AUTO="AUTO", PER_FOLDER="PER_FOLDER")
    mod.CameraModelId = types.SimpleNamespace(SIMPLE_RADIAL=2, OPENCV=4, OPENCV_FISHEYE=5)
    mod.Device = types.SimpleNamespace(auto="auto", cuda="cuda")
    mod.has_cuda = False
    mod.ImageReaderOptions = lambda camera_model: types.SimpleNamespace(camera_model=camera_model)

    class _ImportedOpts:
        match_list_path = None

    mod.ImportedPairingOptions = _ImportedOpts
    mod.extract_features = lambda db, imgs, **kw: trace["extract"].append(
        {"camera_mode": kw["camera_mode"], "camera_model": kw["reader_options"].camera_model, "image_names": kw.get("image_names")}
    )
    mod.match_image_pairs = lambda db, pairing_options, **kw: trace["match_pairs"].append(
        pairing_options.match_list_path
    )
    mod.calibrate_view_graph = lambda db: trace["mapped"].append("calibrate") or True
    mod.global_mapping = lambda db, imgs, sparse: (trace["mapped"].append("glomap") or {0: _Model()})
    mod.incremental_mapping = lambda db, imgs, sparse: (trace["mapped"].append("colmap") or {0: _Model()})
    return mod, trace


def test_reconstruct_emits_camera_groups_and_warns_on_dropped_lens(
    tmp_path: Path, monkeypatch
):
    groups = {
        "cam-01-wide": ["w1.jpg", "w2.jpg"],
        "cam-02-ultra": ["u1.jpg"],
        "cam-03-tele": ["t1.jpg", "t2.jpg"],
    }
    cam_models = {
        "cam-01-wide": "SIMPLE_RADIAL",
        "cam-02-ultra": "OPENCV",
        "cam-03-tele": "SIMPLE_RADIAL",
    }
    pairs_text = "cam-01-wide/w1.jpg cam-02-ultra/u1.jpg\ncam-01-wide/w1.jpg cam-03-tele/t1.jpg\n"
    pairs_bytes = pairs_text.encode("utf-8")

    # Simulate tele lens silently dropped (0/2 registered).
    reg_subset = {"cam-01-wide/w1.jpg", "cam-01-wide/w2.jpg", "cam-02-ultra/u1.jpg"}
    all_names = sorted(f"{g}/{f}" for g, fs in groups.items() for f in fs)
    fake_pycolmap, trace = _make_fake_reconstruct_pycolmap(
        all_names, registered_subset=reg_subset, cam_models_by_group=cam_models
    )
    monkeypatch.setitem(sys.modules, "pycolmap", fake_pycolmap)
    fake_np = types.ModuleType("numpy")
    fake_np.float32 = "float32"
    fake_np.array = lambda data, dtype=None: types.SimpleNamespace(shape=(len(data), 6), __iter__=lambda self: iter(data))
    monkeypatch.setitem(sys.modules, "numpy", fake_np)

    submission = {
        "jobId": "recon-multicam-kernel",
        "stage": "reconstruct",
        "attemptId": "a1",
        "sourceCaptureId": "c1",
        "reconstructionConfig": {
            "solver": "glomap",
            "matcher": "pairs",
            "cameraGrouping": "per_folder",
            "cameraModelsByGroup": {
                "cam-01-wide": "SIMPLE_RADIAL",
                "cam-02-ultra": "OPENCV",
                "cam-03-tele": "SIMPLE_RADIAL",
            },
            "matchPairsPath": "colmap-match-pairs.txt",
        },
        "files": [
            *[_file_entry("capture", nm, b"img-bytes") for nm in all_names],
            _file_entry("reconstruction", "colmap-match-pairs.txt", pairs_bytes),
        ],
    }

    expected_groups = [
        {"group": "cam-01-wide", "totalImages": 2, "registeredImages": 2, "cameraModel": "SIMPLE_RADIAL"},
        {"group": "cam-02-ultra", "totalImages": 1, "registeredImages": 1, "cameraModel": "OPENCV"},
        {"group": "cam-03-tele", "totalImages": 2, "registeredImages": 0, "cameraModel": "SIMPLE_RADIAL"},
    ]

    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "out"
    _seed_multicam_images(in_dir / "capture", groups)
    (in_dir / "reconstruction").mkdir(parents=True, exist_ok=True)
    (in_dir / "reconstruction" / "colmap-match-pairs.txt").write_bytes(pairs_bytes)
    events: list[dict[str, Any]] = []
    summary = kernels_cli.run_reconstruct_job(
        submission,
        inputs_dir=in_dir,
        output_dir=out_dir,
        emit_fn=events.append,
        query_gpu_fn=lambda: {},
        write_sparse_snapshot_fn=lambda p, pts: p.write_bytes(b"ply"),
    )
    assert summary["cameraGroups"] == expected_groups

    # Heterogeneous extraction ran once per group with SINGLE mode and exact model.
    assert len(trace["extract"]) == 3
    assert [c["camera_model"] for c in trace["extract"]] == ["SIMPLE_RADIAL", "OPENCV", "SIMPLE_RADIAL"]
    assert all(c["camera_mode"] == "SINGLE" for c in trace["extract"])
    assert len(trace["match_pairs"]) == 1

    # Match progress reports exact pair count, warning flags dropped tele lens, finished carries cameraGroups.
    assert any(ev.get("subphase") == "match:pairs" and "2 pairs" in ev.get("detail", "") for ev in events)
    assert any(
        ev.get("kind") == "warning" and "cam-03-tele" in ev.get("detail", "") and "0/2" in ev.get("detail", "")
        for ev in events
    )
    finished = events[-1]
    assert finished["kind"] == "finished"
    assert finished["reconstruction"]["cameraGroups"] == expected_groups


class _ClusterModel:
    points3D: dict[int, Any] = {}
    images: dict[int, Any] = {}
    cameras: dict[int, Any] = {}

    def __init__(self, size: int):
        self.size = size

    def num_reg_images(self) -> int:
        return self.size

    def num_points3D(self) -> int:
        return 0

    def compute_mean_reprojection_error(self) -> float:
        return 0.5

    def write_binary(self, out_dir: str) -> None:
        (Path(out_dir) / "images.bin").write_text(str(self.size))

    def write_text(self, out_dir: str) -> None:
        pass


@pytest.mark.parametrize(
    ("sizes", "kept"), [([4, 12, 40, 9], [40, 12]), ([3, 9, 4], [9, 4, 3]), ([10, 9], [10])]
)
def test_reconstruct_returns_every_cluster_worth_keeping(tmp_path: Path, monkeypatch, sizes, kept):
    fake, trace = _make_fake_reconstruct_pycolmap([], registered_subset=set(), cam_models_by_group={})
    fake.match_sequential = lambda db, **kw: None
    fake.global_mapping = lambda *_: trace["mapped"].append("glomap") or {
        i: _ClusterModel(size) for i, size in enumerate(sizes)
    }
    monkeypatch.setitem(sys.modules, "pycolmap", fake)
    monkeypatch.setitem(sys.modules, "numpy", types.ModuleType("numpy"))
    summary = kernels_cli.run_reconstruct_job(
        {"reconstructionConfig": {"solver": "glomap", "matcher": "sequential"}},
        inputs_dir=tmp_path / "inputs",
        output_dir=tmp_path / "out",
        emit_fn=lambda event: event,
        query_gpu_fn=lambda: {},
    )
    assert trace["mapped"] == ["calibrate", "glomap"]
    assert summary["solver"] == "glomap"
    assert [(c["id"], c["registeredImages"]) for c in summary["clusters"]] == [
        (str(i), size) for i, size in enumerate(kept)
    ]
    with tarfile.open(tmp_path / "out" / "reconstruction-bundle.tar") as tar:
        files = {m.name: tar.extractfile(m).read().decode() for m in tar if m.isfile()}
    assert files == {f"sparse/{i}/images.bin": str(size) for i, size in enumerate(kept)}


def test_glomap_photos_without_matches_are_left_out(tmp_path: Path):
    class _Scene(_ClusterModel):
        def __init__(self, points_by_image: list[tuple[int, int]]):
            self.images = {
                i: types.SimpleNamespace(has_pose=True, frame_id=frame, num_points3D=points)
                for i, (frame, points) in enumerate(points_by_image)
            }

        def num_reg_images(self) -> int:
            return sum(image.has_pose for image in self.images.values())

        def deregister_frame(self, frame_id: int) -> None:
            for image in self.images.values():
                image.has_pose = image.has_pose and image.frame_id != frame_id

    # Frame 3 is a rig: one of its photos sees little, but the other one places both.
    scene, stray = _Scene([(1, 88), (2, 3), (3, 0), (3, 500)]), _Scene([(1, 0)])
    fake = types.SimpleNamespace(
        calibrate_view_graph=lambda _: True, global_mapping=lambda *_: {0: scene, 1: stray}
    )
    warnings: list[str] = []
    maps = run_mapping(fake, tmp_path, tmp_path, tmp_path, "glomap", on_warning=warnings.append)
    assert list(maps) == [0] and [i.has_pose for i in scene.images.values()] == [True, False, True, True]
    assert len(warnings) == 1 and "2 images" in warnings[0]


def test_reconstruct_fails_before_matching_when_glomap_is_missing(tmp_path: Path, monkeypatch):
    fake, trace = _make_fake_reconstruct_pycolmap([], registered_subset=set(), cam_models_by_group={})
    del fake.global_mapping
    monkeypatch.setitem(sys.modules, "pycolmap", fake)
    monkeypatch.setitem(sys.modules, "numpy", types.ModuleType("numpy"))
    with pytest.raises(RuntimeError, match="GLOMAP was requested"):
        kernels_cli.run_reconstruct_job(
            {"reconstructionConfig": {"solver": "glomap"}},
            inputs_dir=tmp_path / "inputs",
            output_dir=tmp_path / "out",
            emit_fn=lambda event: event,
            query_gpu_fn=lambda: {},
        )
    assert trace["extract"] == [] and trace["mapped"] == []


# ---------------------------------------------------------------------------
# 5. Strict fail-closed undistortion & ultrawide UndistortCameraOptions guard
# ---------------------------------------------------------------------------


def test_undistort_options_and_fail_closed_guards(tmp_path: Path):
    sp = tmp_path / "sparse"
    im = tmp_path / "images"
    sp.mkdir()
    im.mkdir()
    (im / "a.jpg").write_bytes(b"img")

    class _Cam:
        def __init__(self, model: str):
            self.model = model

    class _Img:
        name = "a.jpg"
        camera_id = 1

    class _Rec:
        def __init__(self, model_name: str, reg_count: int = 1):
            self.cameras = {1: _Cam(model_name)}
            self.images = {1: _Img()} if reg_count else {}
            self._reg = reg_count

        def num_reg_images(self) -> int:
            return self._reg

    # Options WITH max_cam_point_norm
    class _OptsFull:
        def __init__(self):
            self.blank_pixels = None
            self.min_scale = None
            self.max_scale = None
            self.max_image_size = None
            self.max_cam_point_norm = None

    captured_opts: list[Any] = []

    class _PycolmapOpts:
        UndistortCameraOptions = _OptsFull

        def Reconstruction(self, path: str):
            if "und_ok" in path:
                return _Rec("PINHOLE", 1)
            return _Rec("OPENCV_FISHEYE", 1)

        def undistort_images(self, out_dir: str, sp_dir: str, im_dir: str, *, undistort_options=None):
            captured_opts.append(undistort_options)
            out = Path(out_dir)
            (out / "sparse").mkdir(parents=True, exist_ok=True)
            (out / "sparse" / "cameras.bin").write_bytes(b"ok")
            (out / "images").mkdir(parents=True, exist_ok=True)
            (out / "images" / "a.jpg").write_bytes(b"ok")

    colmap_utils.undistort_colmap_to_pinhole(
        _PycolmapOpts(), sp, im, tmp_path / "und_ok", max_image_size=1600
    )
    assert len(captured_opts) == 1
    opt = captured_opts[0]
    assert opt.blank_pixels == 0.0
    assert opt.min_scale == 0.2
    assert opt.max_scale == 1.0
    assert opt.max_image_size == 1600
    assert opt.max_cam_point_norm == 2.0

    # Options WITHOUT max_cam_point_norm (older bindings) must not crash.
    class _OptsOld:
        def __init__(self):
            self.blank_pixels = None
            self.min_scale = None
            self.max_scale = None
            self.max_image_size = None

    old_opt = colmap_utils.build_undistort_camera_options(
        types.SimpleNamespace(UndistortCameraOptions=_OptsOld), max_image_size=0
    )
    assert old_opt is not None
    assert old_opt.max_image_size == -1
    assert not hasattr(old_opt, "max_cam_point_norm")

    # Failure inside undistort_images must fail closed (never fall back to distorted images).
    class _PycolmapBoom:
        def Reconstruction(self, _path: str):
            return _Rec("OPENCV", 1)

        def undistort_images(self, *args, **kwargs):
            raise RuntimeError("solver blew up")

    with pytest.raises(RuntimeError, match="Camera undistortion failed"):
        colmap_utils.undistort_colmap_to_pinhole(_PycolmapBoom(), sp, im, tmp_path / "und_boom")

    # Undistortion leaving non-pinhole camera must fail closed.
    class _PycolmapStillDistorted:
        def Reconstruction(self, _path: str):
            return _Rec("OPENCV", 1)

        def undistort_images(self, out_dir: str, *args, **kwargs):
            out = Path(out_dir)
            (out / "sparse").mkdir(parents=True, exist_ok=True)
            (out / "sparse" / "cameras.bin").write_bytes(b"still-bad")
            (out / "images").mkdir(parents=True, exist_ok=True)
            (out / "images" / "a.jpg").write_bytes(b"still-bad")

    with pytest.raises(RuntimeError, match="left non-pinhole camera model"):
        colmap_utils.undistort_colmap_to_pinhole(_PycolmapStillDistorted(), sp, im, tmp_path / "und_still")


def test_prepare_training_frames_forwards_max_res_to_undistort(tmp_path: Path, monkeypatch):
    seen_max_res: list[int] = []

    def _spy_undistort(pycolmap, sparse_dir, images_dir, undistort_dir, *, max_image_size=0, on_progress=None):
        seen_max_res.append(max_image_size)
        raise RuntimeError("stop-here")

    monkeypatch.setattr(gsplat_trainer, "undistort_colmap_to_pinhole", _spy_undistort)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_pil.Image)

    with pytest.raises(RuntimeError, match="stop-here"):
        gsplat_trainer.prepare_training_frames(
            pycolmap=object(),
            sparse_dir=tmp_path / "sp",
            images_dir=tmp_path / "im",
            undistort_dir=tmp_path / "und",
            max_res=2160,
            device="cpu",
        )
    assert seen_max_res == [2160]


def test_compute_camera_group_stats_supports_pybind11_non_dict_mappings():
    """pycolmap.Reconstruction.images/cameras are pybind11 maps, not Python dict subclasses."""

    class _PybindMap:
        """Minimal mapping mirroring pycolmap MapImageIdToImage / MapCameraIdToCamera (not a dict, no .get())."""

        def __init__(self, entries: dict[int, Any]):
            self._entries = entries

        def values(self):
            return self._entries.values()

        def __contains__(self, key: object) -> bool:
            return key in self._entries

        def __getitem__(self, key: int) -> Any:
            return self._entries[key]

    class _Cam:
        def __init__(self, model: str):
            self.model = model

    class _Img:
        def __init__(self, name: str, camera_id: int, registered: bool):
            self.name = name
            self.camera_id = camera_id
            self._registered = registered

        def has_pose(self) -> bool:
            return self._registered

    model = types.SimpleNamespace(
        cameras=_PybindMap(
            {
                1: _Cam("CameraModelId.SIMPLE_RADIAL"),
                2: _Cam("CameraModelId.OPENCV"),
                3: _Cam("CameraModelId.SIMPLE_RADIAL"),
            }
        ),
        images=_PybindMap(
            {
                1: _Img("cam-01-wide/burst_0001_wide.jpg", 1, True),
                2: _Img("cam-02-ultra/burst_0001_ultra.jpg", 2, True),
                3: _Img("cam-03-tele/burst_0001_tele.jpg", 3, True),
                4: _Img("cam-03-tele/burst_0002_tele.jpg", 3, False),
            }
        ),
    )

    stats = colmap_utils.compute_camera_group_stats(
        model,
        [
            "cam-01-wide/burst_0001_wide.jpg",
            "cam-02-ultra/burst_0001_ultra.jpg",
            "cam-03-tele/burst_0001_tele.jpg",
            "cam-03-tele/burst_0002_tele.jpg",
        ],
    )
    assert stats == [
        {"group": "cam-01-wide", "totalImages": 1, "registeredImages": 1, "cameraModel": "SIMPLE_RADIAL"},
        {"group": "cam-02-ultra", "totalImages": 1, "registeredImages": 1, "cameraModel": "OPENCV"},
        {"group": "cam-03-tele", "totalImages": 2, "registeredImages": 1, "cameraModel": "SIMPLE_RADIAL"},
    ]
