//! Comprehensive unit tests for `splat-compute-core`:
//! protocol validation, path/symlink safety, secret redaction, binary 3DGS PLY validator,
//! durable JobStore idempotency, chunked uploads, capture cache, quota, lockfile, startup recovery, and GC.

use std::fs;
use std::path::Path;

use serde_json::{json, Value};
use tempfile::TempDir;

use splat_compute_core::ply::{
    parse_ply_header, tag_ply_copy, validate_splat_ply_file, validate_splat_ply_file_with_limits,
};
use splat_compute_core::preview::write_sparse_points_as_splat_ply;
#[cfg(unix)]
use splat_compute_core::protocol::safe_resolve_under;
use splat_compute_core::protocol::{
    is_loopback_host, normalize_camera_model_name, redact_secrets, redact_secrets_in_json,
    sha256_bytes, validate_job_submission, validate_relative_path, validate_rigid_w2c_matrix,
    JobState, DEFAULT_MAX_SPLAT_FILE_BYTES,
};
use splat_compute_core::store::{
    ChunkUploadParams, DataDirLock, JobQuery, JobStore, JobStoreOptions, StoreError,
};

fn make_valid_ply_bytes(count: usize, sh_rest_count: usize) -> Vec<u8> {
    let mut header = format!(
        "ply\n\
format binary_little_endian 1.0\n\
element vertex {count}\n\
property float x\n\
property float y\n\
property float z\n\
property float f_dc_0\n\
property float f_dc_1\n\
property float f_dc_2\n"
    );
    for i in 0..sh_rest_count {
        header.push_str(&format!("property float f_rest_{i}\n"));
    }
    header.push_str(
        "property float opacity\n\
property float scale_0\n\
property float scale_1\n\
property float scale_2\n\
property float rot_0\n\
property float rot_1\n\
property float rot_2\n\
property float rot_3\n\
end_header\n",
    );

    let mut out = header.into_bytes();
    for i in 0..count {
        let base: [f32; 6] = [i as f32, 0.5 * i as f32, -0.25 * i as f32, 0.1, 0.2, 0.3];
        for v in base {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for r in 0..sh_rest_count {
            let v = (r as f32) * 0.01;
            out.extend_from_slice(&v.to_le_bytes());
        }
        let tail: [f32; 8] = [2.0, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0];
        for v in tail {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn identity_w2c(tx: f64, ty: f64, tz: f64) -> Value {
    json!([
        [1.0, 0.0, 0.0, tx],
        [0.0, 1.0, 0.0, ty],
        [0.0, 0.0, 1.0, tz],
        [0.0, 0.0, 0.0, 1.0]
    ])
}

fn target_pin(id: &str, tx: f64) -> Value {
    json!({
        "id": id,
        "worldToCamera": identity_w2c(tx, 0.0, 0.0),
        "width": 1280,
        "height": 720,
        "fx": 1000.0,
        "fy": 1000.0,
        "cx": 640.0,
        "cy": 360.0
    })
}

fn file_entry(role: &str, rel: &str, data: &[u8]) -> Value {
    json!({
        "role": role,
        "relativePath": rel,
        "byteCount": data.len(),
        "sha256": sha256_bytes(data),
    })
}

// ---------------------------------------------------------------------------
// 1. Protocol Validation Tests
// ---------------------------------------------------------------------------

#[test]
fn test_loopback_detection() {
    assert!(is_loopback_host("127.0.0.1"));
    assert!(is_loopback_host("localhost"));
    assert!(is_loopback_host("LOCALHOST"));
    assert!(is_loopback_host("::1"));
    assert!(!is_loopback_host("0.0.0.0"));
    assert!(!is_loopback_host("192.168.1.50"));
    assert!(!is_loopback_host("worker.example.com"));
}

#[test]
fn test_legacy_submission_omits_optional_additive_fields() {
    let raw = json!({
        "jobId": "legacy-r1",
        "stage": "reconstruct",
        "attemptId": "a1",
        "sourceCaptureId": "c1",
        "refineConfig": {"ignored": true},
        "files": []
    });
    let norm = validate_job_submission(&raw, None, DEFAULT_MAX_SPLAT_FILE_BYTES, false).unwrap();
    let serialized = serde_json::to_value(&norm).unwrap();
    let obj = serialized.as_object().unwrap();
    assert!(!obj.contains_key("refineConfig"));
    let rcfg = obj["reconstructionConfig"].as_object().unwrap();
    assert_eq!(rcfg["solver"], "glomap");
    assert_eq!(rcfg["matcher"], "exhaustive");
    assert_eq!(rcfg["cameraModel"], "SIMPLE_RADIAL");
    assert_eq!(rcfg["singleCamera"], true);
    assert_eq!(rcfg["useGpu"], true);
    assert!(!rcfg.contains_key("cameraGrouping"));
    assert!(!rcfg.contains_key("cameraModelsByGroup"));
    assert!(!rcfg.contains_key("matchPairsPath"));
}

#[test]
fn test_multicam_reconstruct_validation_and_normalization() {
    assert_eq!(
        normalize_camera_model_name("simple-radial", "cameraModel").unwrap(),
        "SIMPLE_RADIAL"
    );
    assert_eq!(
        normalize_camera_model_name("opencv-fisheye", "cameraModel").unwrap(),
        "OPENCV_FISHEYE"
    );

    let pairs_bytes = b"cam-01-wide/a.jpg cam-02-ultra/a.jpg\n";
    let sub = validate_job_submission(
        &json!({
            "stage": "reconstruct",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "reconstructionConfig": {
                "solver": "glomap",
                "cameraModel": "simple-radial",
                "cameraGrouping": "per_folder",
                "cameraModelsByGroup": {
                    "cam-03-tele": "simple-radial",
                    "cam-02-ultra": "opencv",
                    "cam-01-wide": "simple-radial"
                },
                "matchPairsPath": "colmap-match-pairs.txt"
            },
            "files": [
                file_entry("capture", "cam-01-wide/a.jpg", b"a"),
                file_entry("capture", "cam-02-ultra/a.jpg", b"b"),
                file_entry("reconstruction", "colmap-match-pairs.txt", pairs_bytes)
            ]
        }),
        None,
        DEFAULT_MAX_SPLAT_FILE_BYTES,
        false,
    )
    .unwrap();

    assert_eq!(sub.reconstruction_config.matcher, "pairs");
    assert_eq!(
        sub.reconstruction_config.camera_grouping.as_deref(),
        Some("per_folder")
    );
    assert_eq!(
        sub.reconstruction_config.match_pairs_path.as_deref(),
        Some("colmap-match-pairs.txt")
    );
    let by_grp = sub.reconstruction_config.camera_models_by_group.unwrap();
    let pairs: Vec<(&String, &String)> = by_grp.iter().collect();
    assert_eq!(
        pairs,
        vec![
            (&"cam-01-wide".to_string(), &"SIMPLE_RADIAL".to_string()),
            (&"cam-02-ultra".to_string(), &"OPENCV".to_string()),
            (&"cam-03-tele".to_string(), &"SIMPLE_RADIAL".to_string()),
        ]
    );

    // Reject contradictory matcher != 'pairs' with matchPairsPath.
    let err = validate_job_submission(
        &json!({
            "stage": "reconstruct",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "reconstructionConfig": {
                "matcher": "exhaustive",
                "matchPairsPath": "colmap-match-pairs.txt"
            },
            "files": [file_entry("reconstruction", "colmap-match-pairs.txt", pairs_bytes)]
        }),
        None,
        DEFAULT_MAX_SPLAT_FILE_BYTES,
        false,
    )
    .unwrap_err();
    assert!(err.to_string().contains("requires matcher='pairs'"));

    // Reject matcher='pairs' without matchPairsPath.
    let err = validate_job_submission(
        &json!({
            "stage": "reconstruct",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "reconstructionConfig": {"matcher": "pairs"},
            "files": []
        }),
        None,
        DEFAULT_MAX_SPLAT_FILE_BYTES,
        false,
    )
    .unwrap_err();
    assert!(err.to_string().contains("matchPairsPath is required"));

    // Reject invalid group names and model names.
    for bad_grp in ["cam/sub", "../cam", " lead"] {
        assert!(validate_job_submission(
            &json!({
                "stage": "reconstruct",
                "attemptId": "a1",
                "sourceCaptureId": "c1",
                "reconstructionConfig": {"cameraModelsByGroup": { bad_grp: "OPENCV" }},
                "files": []
            }),
            None,
            DEFAULT_MAX_SPLAT_FILE_BYTES,
            false
        )
        .is_err());
    }
}

#[test]
fn test_refine_config_strict_invariants() {
    let ply = make_valid_ply_bytes(8, 0);
    let splat_f = file_entry("splat", "parent.ply", &ply);
    let cap_f = file_entry("capture", "frame_001.jpg", b"0123456789");
    let recon_f = file_entry("reconstruction", "sparse.tar", b"abcdefghij");
    let allowed = vec!["difix_ref".to_string()];

    // Valid refine submission with surfaceConstraints + fill_angles + flat 16 worldToCamera.
    let flat_pin = json!({
        "id": "pin_flat",
        "worldToCamera": [1,0,0,0, 0,1,0,0, 0,0,1,2, 0,0,0,1],
        "width": 1280,
        "height": 720,
        "fx": 1000.0,
        "fy": 1000.0,
        "cx": 640.0,
        "cy": 360.0
    });
    let valid = json!({
        "stage": "refine",
        "attemptId": "att-1",
        "sourceCaptureId": "cap-1",
        "files": [splat_f, cap_f, recon_f],
        "refineConfig": {
            "mode": "fill_angles",
            "model": "difix_ref",
            "strength": "balanced",
            "distillSteps": 1500,
            "anchorRealViewWeight": 0.7,
            "previewIntervalSteps": 250,
            "coordinateSpace": "parent-ply-v1",
            "metersPerSourceUnit": 1.0,
            "surfaceConstraints": [{
                "kind": "water",
                "center": [0.0, 0.0, 0.0],
                "rotationXYZW": [0.0, 0.0, 0.0, 1.0],
                "halfExtentsXZ": [4.0, 6.0],
                "thicknessMeters": 0.35
            }],
            "targetCameras": [flat_pin, target_pin("pin_2", 1.0), target_pin("pin_3", 2.0)]
        }
    });
    let norm = validate_job_submission(&valid, Some(&allowed), DEFAULT_MAX_SPLAT_FILE_BYTES, false)
        .unwrap();
    let rcfg = norm.refine_config.as_ref().unwrap();
    assert_eq!(rcfg.model, "difix_ref");
    assert_eq!(rcfg.target_cameras.len(), 3);
    assert_eq!(rcfg.surface_constraints.len(), 1);

    // Reject unadvertised model.
    assert!(validate_job_submission(
        &valid,
        Some(&["mock".to_string()]),
        DEFAULT_MAX_SPLAT_FILE_BYTES,
        false
    )
    .is_err());

    // Reject missing metersPerSourceUnit when surfaceConstraints non-empty.
    let mut no_scale = valid.clone();
    no_scale["refineConfig"]
        .as_object_mut()
        .unwrap()
        .remove("metersPerSourceUnit");
    let err =
        validate_job_submission(&no_scale, Some(&allowed), DEFAULT_MAX_SPLAT_FILE_BYTES, false)
            .unwrap_err();
    assert!(err.to_string().contains("metersPerSourceUnit is required"));

    // Reject non-unit quaternion in surfaceConstraints.
    let mut bad_quat = valid.clone();
    bad_quat["refineConfig"]["surfaceConstraints"][0]["rotationXYZW"] = json!([0.0, 0.0, 0.0, 2.0]);
    assert!(
        validate_job_submission(&bad_quat, Some(&allowed), DEFAULT_MAX_SPLAT_FILE_BYTES, false)
            .is_err()
    );

    // Reject reflection (det = -1) in targetCameras worldToCamera.
    let mut refl = valid.clone();
    refl["refineConfig"]["targetCameras"][1]["worldToCamera"][0][0] = json!(-1.0);
    let err = validate_job_submission(&refl, Some(&allowed), DEFAULT_MAX_SPLAT_FILE_BYTES, false)
        .unwrap_err();
    assert!(err.to_string().contains("proper rotation"));

    // Reject duplicate targetCamera IDs.
    let mut dup_cam = valid.clone();
    dup_cam["refineConfig"]["targetCameras"][2]["id"] = json!("pin_2");
    let err =
        validate_job_submission(&dup_cam, Some(&allowed), DEFAULT_MAX_SPLAT_FILE_BYTES, false)
            .unwrap_err();
    assert!(err.to_string().contains("Duplicate targetCameras id"));

    // Reject < 3 pins in fill_angles.
    let mut too_few = valid.clone();
    too_few["refineConfig"]["targetCameras"] = json!([target_pin("p1", 0.0), target_pin("p2", 1.0)]);
    assert!(
        validate_job_submission(&too_few, Some(&allowed), DEFAULT_MAX_SPLAT_FILE_BYTES, false)
            .is_err()
    );

    // Reject duplicate canonical manifest paths (`frame_001.jpg` vs `./frame_001.jpg`).
    let mut dup_manifest = valid.clone();
    dup_manifest["files"]
        .as_array_mut()
        .unwrap()
        .push(file_entry("capture", "./frame_001.jpg", b"0123456789"));
    assert!(validate_job_submission(
        &dup_manifest,
        Some(&allowed),
        DEFAULT_MAX_SPLAT_FILE_BYTES,
        false
    )
    .is_err());

    // Reject non-orthonormal 3x3 rotation matrix directly.
    assert!(validate_rigid_w2c_matrix(&json!([
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ]))
    .is_err());
}

#[test]
fn test_path_safety_and_symlink_rejection() {
    assert_eq!(
        validate_relative_path("./cam01/frame_001.jpg").unwrap(),
        "cam01/frame_001.jpg"
    );
    assert_eq!(
        validate_relative_path("a/b/../c.jpg").unwrap(),
        "a/c.jpg"
    );
    for bad in [
        "",
        ".",
        "..",
        "../secret",
        "a/../../secret",
        "/etc/passwd",
        "\\windows\\system32",
        "C:foo.txt",
        "bad\0name",
    ] {
        assert!(validate_relative_path(bad).is_err(), "expected {bad:?} to fail");
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("root");
        let outside = tmp.path().join("outside");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret.txt"), b"top-secret").unwrap();

        symlink(&outside, root.join("linkdir")).unwrap();
        assert!(safe_resolve_under(&root, "linkdir/secret.txt", None).is_err());
        assert!(safe_resolve_under(&root, "sub/ok.txt", None).is_ok());
    }
}

#[test]
fn test_secret_redaction_and_idempotency() {
    let raw = "Authorization: Bearer super_secret_token_123 \
               url=https://colab.test/?colab-runtime-proxy-token=proxy_abc_999&x=1 \
               jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyMSJ9.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c \
               api_key=sk-live-98765";
    let redacted = redact_secrets(raw);
    assert!(!redacted.contains("super_secret_token_123"));
    assert!(!redacted.contains("proxy_abc_999"));
    assert!(!redacted.contains("eyJhbGciOiJIUzI1NiJ9"));
    assert!(!redacted.contains("sk-live-98765"));
    assert!(redacted.contains("Bearer [REDACTED]"));
    assert!(redacted.contains("colab-runtime-proxy-token=[REDACTED]"));
    // Idempotent second pass.
    assert_eq!(redact_secrets(&redacted), redacted);

    let obj = json!({
        "event": "http_error",
        "authorization": "Bearer tok_xyz",
        "nested": {
            "proxyToken": "p_123",
            "detail": "failed with token=abc123"
        }
    });
    let safe = redact_secrets_in_json(&obj);
    let safe_str = serde_json::to_string(&safe).unwrap();
    assert!(!safe_str.contains("tok_xyz"));
    assert!(!safe_str.contains("p_123"));
    assert!(!safe_str.contains("abc123"));
    assert_eq!(safe["authorization"], "[REDACTED]");
    assert_eq!(safe["nested"]["proxyToken"], "[REDACTED]");
}

// ---------------------------------------------------------------------------
// 2. Native Streaming Binary 3DGS PLY Validator Tests
// ---------------------------------------------------------------------------

#[test]
fn test_ply_validator_sh_degrees_tagging_and_corruptions() {
    let tmp = TempDir::new().unwrap();

    // Valid SH0, SH1, SH2, SH3 PLYs.
    for (rest_count, expected_deg) in [(0usize, 0u8), (9, 1), (24, 2), (45, 3)] {
        let p = tmp.path().join(format!("valid_sh{expected_deg}.ply"));
        fs::write(&p, make_valid_ply_bytes(16, rest_count)).unwrap();
        let info = validate_splat_ply_file(&p).unwrap();
        assert_eq!(info.vertex_count, 16);
        assert_eq!(info.sh_degree, expected_deg);
        assert_eq!(info.vertex_stride, (14 + rest_count) * 4);
    }

    // Tagging preserves binary payload and vertex count.
    let src = tmp.path().join("valid_sh0.ply");
    let dst = tmp.path().join("tagged.ply");
    let tagged_info = tag_ply_copy(&src, &dst, &["splat_refine mode=repair_artifacts".to_string()])
        .unwrap();
    assert_eq!(tagged_info.vertex_count, 16);
    assert_eq!(tagged_info.sh_degree, 0);
    validate_splat_ply_file(&dst).unwrap();

    // Reject NaN inside vertex records (testing across chunk boundaries with chunk_vertices=4).
    let mut nan_bytes = make_valid_ply_bytes(10, 0);
    let nan_path = tmp.path().join("nan.ply");
    fs::write(&nan_path, &nan_bytes).unwrap();
    let nan_hdr = parse_ply_header(&nan_path).unwrap();
    // Overwrite vertex index 7's x coordinate with NaN.
    let bad_offset = nan_hdr.header_bytes + 7 * nan_hdr.vertex_stride;
    nan_bytes[bad_offset..bad_offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(&nan_path, &nan_bytes).unwrap();
    let err = validate_splat_ply_file_with_limits(&nan_path, 65536, 1000, 4).unwrap_err();
    assert!(err.to_string().contains("non-finite"));

    // Reject +Inf.
    let mut inf_bytes = make_valid_ply_bytes(4, 0);
    let inf_path = tmp.path().join("inf.ply");
    fs::write(&inf_path, &inf_bytes).unwrap();
    let inf_hdr = parse_ply_header(&inf_path).unwrap();
    inf_bytes[inf_hdr.header_bytes..inf_hdr.header_bytes + 4]
        .copy_from_slice(&f32::INFINITY.to_le_bytes());
    fs::write(&inf_path, &inf_bytes).unwrap();
    assert!(validate_splat_ply_file(&inf_path).is_err());

    // Reject truncated payload.
    let trunc_path = tmp.path().join("trunc.ply");
    let mut trunc = make_valid_ply_bytes(4, 0);
    trunc.pop();
    fs::write(&trunc_path, &trunc).unwrap();
    assert!(validate_splat_ply_file(&trunc_path)
        .unwrap_err()
        .to_string()
        .contains("byte size mismatch"));

    // Reject ASCII format.
    let ascii_path = tmp.path().join("ascii.ply");
    fs::write(
        &ascii_path,
        b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n0\n",
    )
    .unwrap();
    assert!(validate_splat_ply_file(&ascii_path).is_err());

    // Preview builder writes valid SH0 PLY that passes validator.
    let sparse_path = tmp.path().join("sparse.ply");
    let pts = vec![(0.0, 0.0, 0.0, 255, 0, 0), (1.0, 2.0, 3.0, 0, 255, 128)];
    assert_eq!(
        write_sparse_points_as_splat_ply(&sparse_path, &pts, None, 100).unwrap(),
        2
    );
    let sp_info = validate_splat_ply_file(&sparse_path).unwrap();
    assert_eq!(sp_info.vertex_count, 2);
    assert_eq!(sp_info.sh_degree, 0);
}

// ---------------------------------------------------------------------------
// 3. Durable JobStore, Chunked Upload, Cache, Lockfile, Recovery, GC Tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_store_idempotency_uploads_cache_recovery_lock_and_gc() {
    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("store-data");

    // Cross-platform exclusive lockfile prevents concurrent ownership.
    {
        let _lock1 = DataDirLock::acquire(&data_dir).unwrap();
        let err = DataDirLock::acquire(&data_dir).err().expect("lock should fail");
        assert!(matches!(err, StoreError::DataDirLocked(_)));
    }
    // Re-acquiring succeeds once previous lock is dropped.
    let _lock2 = DataDirLock::acquire(&data_dir).unwrap();

    let store = JobStore::open_default(&data_dir).unwrap();

    let img = b"JPEG-DATA-FRAME-01-PAYLOAD-BYTES";
    let sha = sha256_bytes(img);
    let payload = json!({
        "jobId": "job-idem-1",
        "stage": "reconstruct",
        "attemptId": "att-1",
        "sourceCaptureId": "cap-shared",
        "files": [file_entry("capture", "img_001.jpg", img)]
    });

    // Idempotent creation returns (rec, true) then (rec, false); differing payload returns Conflict.
    let (rec1, created1) = store.create_or_get_job(&payload, None).unwrap();
    let (rec2, created2) = store.create_or_get_job(&payload, None).unwrap();
    assert!(created1);
    assert!(!created2);
    assert_eq!(rec1.job_id, rec2.job_id);

    let mut diff = payload.clone();
    diff["stage"] = json!("train");
    assert!(matches!(
        store.create_or_get_job(&diff, None),
        Err(StoreError::Conflict(_))
    ));

    // Hole rejection on chunked upload.
    assert!(matches!(
        store.receive_file_chunk(ChunkUploadParams {
            job_id: "job-idem-1",
            role: "capture",
            relative_path: "img_001.jpg",
            offset: 10,
            total_bytes: img.len() as u64,
            expected_sha256: &sha,
            is_final: false,
            data: &img[10..],
        }),
        Err(StoreError::Validation(_))
    ));

    // Upload first half.
    let mid = img.len() / 2;
    let r1 = store
        .receive_file_chunk(ChunkUploadParams {
            job_id: "job-idem-1",
            role: "capture",
            relative_path: "img_001.jpg",
            offset: 0,
            total_bytes: img.len() as u64,
            expected_sha256: &sha,
            is_final: false,
            data: &img[..mid],
        })
        .unwrap();
    assert!(!r1.complete);
    assert_eq!(r1.received_bytes, mid as u64);

    // Inconsistent overlapping retry rejected.
    let mut bad_overlap = img[..mid].to_vec();
    bad_overlap[0] ^= 0xFF;
    assert!(matches!(
        store.receive_file_chunk(ChunkUploadParams {
            job_id: "job-idem-1",
            role: "capture",
            relative_path: "img_001.jpg",
            offset: 0,
            total_bytes: img.len() as u64,
            expected_sha256: &sha,
            is_final: false,
            data: &bad_overlap,
        }),
        Err(StoreError::Validation(_))
    ));

    // Consistent overlapping retry + tail completes file and populates capture cache.
    let r2 = store
        .receive_file_chunk(ChunkUploadParams {
            job_id: "job-idem-1",
            role: "capture",
            relative_path: "img_001.jpg",
            offset: 4,
            total_bytes: img.len() as u64,
            expected_sha256: &sha,
            is_final: true,
            data: &img[4..],
        })
        .unwrap();
    assert!(r2.complete);
    assert!(r2.sha256_verified);

    // Capture deduplication cache: second job with same sourceCaptureId auto-accepts img_001.jpg!
    let (train_rec, _) = store
        .create_or_get_job(
            &json!({
                "jobId": "job-cached-train",
                "stage": "train",
                "attemptId": "att-1",
                "sourceCaptureId": "cap-shared",
                "files": [file_entry("capture", "img_001.jpg", img)]
            }),
            None,
        )
        .unwrap();
    assert!(train_rec.missing_files().is_empty());
    assert_eq!(train_rec.accepted_files.len(), 1);

    // Startup recovery marks queued/running jobs as interrupted, leaves uploading/succeeded intact.
    store
        .mark_state("job-idem-1", JobState::Running, None, None)
        .unwrap();
    store
        .mark_state("job-cached-train", JobState::Queued, None, None)
        .unwrap();
    let (done_rec, _) = store
        .create_or_get_job(
            &json!({
                "jobId": "job-done-1",
                "stage": "train",
                "attemptId": "att-done",
                "sourceCaptureId": "cap-done",
                "files": []
            }),
            None,
        )
        .unwrap();
    store
        .finish_job(
            &done_rec.job_id,
            JobState::Succeeded,
            json!({"kind": "finished", "phase": "completed", "detail": "ok"}),
            Some("ok".to_string()),
            Some(json!({"status": "succeeded", "message": "ok", "artifacts": []})),
        )
        .unwrap();

    drop(store);
    let reopened = JobStore::open_default(&data_dir).unwrap();
    assert_eq!(
        reopened.get_job("job-idem-1").unwrap().state,
        JobState::Interrupted
    );
    assert_eq!(
        reopened.get_job("job-cached-train").unwrap().state,
        JobState::Interrupted
    );
    assert_eq!(
        reopened.get_job("job-done-1").unwrap().state,
        JobState::Succeeded
    );
    let recovery_events = reopened.read_events_after("job-idem-1", 0).unwrap();
    assert!(recovery_events.iter().any(|e| e["kind"] == "failed"));

    // Storage quota rejection test.
    let small_quota_store = JobStore::open(
        tmp.path().join("quota-data"),
        JobStoreOptions {
            max_job_upload_bytes: Some(100),
            ..JobStoreOptions::default()
        },
    )
    .unwrap();
    let big_data = vec![42u8; 200];
    assert!(matches!(
        small_quota_store.create_or_get_job(
            &json!({
                "stage": "reconstruct",
                "attemptId": "q1",
                "sourceCaptureId": "qc1",
                "files": [file_entry("capture", "big.jpg", &big_data)]
            }),
            None
        ),
        Err(StoreError::StorageQuota(_))
    ));

    // Query jobs & GC dry-run vs apply protecting active job.
    let (active_rec, _) = reopened
        .create_or_get_job(
            &json!({
                "jobId": "job-active-uploading",
                "stage": "train",
                "attemptId": "att-active",
                "sourceCaptureId": "cap-shared",
                "files": []
            }),
            None,
        )
        .unwrap();
    let found = reopened.query_jobs(&JobQuery {
        attempt_id: Some("att-active".to_string()),
        ..JobQuery::default()
    });
    assert_eq!(found.len(), 1);
    assert_eq!(found[0]["jobId"], active_rec.job_id);

    let dry = reopened.garbage_collect(0, 0.0, true, None, 0.0);
    assert!(dry.protected_jobs.contains(&"job-active-uploading".to_string()));
    assert!(!dry.removed_jobs.contains(&"job-active-uploading".to_string()));
    assert!(dry.removed_jobs.contains(&"job-done-1".to_string()));
    assert!(reopened.get_job("job-done-1").is_some()); // dry-run did not delete!

    let real = reopened.garbage_collect(0, 0.0, false, None, 0.0);
    assert!(real.removed_jobs.contains(&"job-done-1".to_string()));
    assert!(reopened.get_job("job-done-1").is_none());
    assert!(reopened.get_job("job-active-uploading").is_some());
    let _ = Path::new("");
}

// ---------------------------------------------------------------------------
// 4. Contract Golden Fixtures Conformance Test (`contract/golden_fixtures`)
// ---------------------------------------------------------------------------

#[test]
fn test_contract_golden_fixtures_conformance() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fixtures_dir = manifest_dir
        .join("..")
        .join("..")
        .join("..")
        .join("contract")
        .join("golden_fixtures");
    if !fixtures_dir.is_dir() {
        return;
    }

    let allowed = vec![
        "difix_ref".to_string(),
        "genfusion".to_string(),
        "mock".to_string(),
    ];

    for valid_file in [
        "valid_reconstruct_single_camera.json",
        "valid_reconstruct_multicam_pairs.json",
        "valid_train_gsplat.json",
        "valid_refine_water_reflective.json",
        "valid_refine_fill_angles.json",
        "valid_refine_brushed_repair.json",
    ] {
        let p = fixtures_dir.join(valid_file);
        let raw: Value = serde_json::from_str(&fs::read_to_string(&p).unwrap()).unwrap();
        validate_job_submission(&raw, Some(&allowed), DEFAULT_MAX_SPLAT_FILE_BYTES, false)
            .unwrap_or_else(|e| panic!("Expected valid fixture {valid_file} to pass, got: {e}"));
    }

    let invalid_raw: Value = serde_json::from_str(
        &fs::read_to_string(fixtures_dir.join("invalid_submissions.json")).unwrap(),
    )
    .unwrap();
    let cases = invalid_raw
        .as_array()
        .expect("invalid_submissions.json must be an array");
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let payload = &case["payload"];
        let case_allowed: Vec<String> = case
            .get("allowedRefineModels")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_else(|| allowed.clone());
        let res = validate_job_submission(
            payload,
            Some(&case_allowed),
            DEFAULT_MAX_SPLAT_FILE_BYTES,
            false,
        );
        assert!(
            res.is_err(),
            "Expected invalid fixture {name:?} to be rejected by validate_job_submission, but it succeeded!"
        );
    }
}

#[test]
fn test_eval_split_every_is_optional_and_drive_dropbox_is_rejected() {
    let submission = |training: Value| {
        json!({
            "stage": "train",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "trainingConfig": training,
            "files": [{
                "role": "capture",
                "relativePath": "a.jpg",
                "byteCount": 1,
                "sha256": "1".repeat(64),
            }],
        })
    };
    let validate = |raw: &Value| validate_job_submission(raw, None, DEFAULT_MAX_SPLAT_FILE_BYTES, false);

    let held_out = validate(&submission(json!({"evalSplitEvery": 8}))).unwrap();
    assert_eq!(held_out.training_config.eval_split_every, Some(8));
    let wire = serde_json::to_value(&held_out).unwrap();
    assert_eq!(wire["trainingConfig"]["evalSplitEvery"], json!(8));

    let legacy = serde_json::to_value(validate(&submission(json!({}))).unwrap()).unwrap();
    assert!(legacy["trainingConfig"].get("evalSplitEvery").is_none());

    assert!(validate(&submission(json!({"evalSplitEvery": -1}))).is_err());

    let mut with_dropbox = submission(json!({}));
    with_dropbox["driveDropbox"] = json!({"directory": "/content/drive/MyDrive/Jobs/j1"});
    let err = validate(&with_dropbox).unwrap_err();
    assert!(err.to_string().contains("driveDropbox"), "{err}");
}
