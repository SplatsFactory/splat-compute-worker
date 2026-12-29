//! NVIDIA GPU discovery and telemetry via optional dynamic NVML probe (`--features nvml`)
//! with automatic `nvidia-smi` fallback. Zero proprietary C SDK headers required at build time.

use std::process::Command;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuInfo {
    pub device_name: String,
    pub vram_total_bytes: Option<u64>,
    pub driver_version: Option<String>,
    pub utilization_percent: Option<f64>,
    pub vram_used_bytes: Option<u64>,
}

impl GpuInfo {
    /// Format as the `gpu` block for `GET /v1/health`.
    pub fn to_health_json(&self) -> Value {
        json!({
            "deviceName": self.device_name,
            "vramTotalBytes": self.vram_total_bytes,
            "driverVersion": self.driver_version,
        })
    }

    /// Format as the `gpu` block for SSE telemetry events.
    pub fn to_telemetry_json(&self, provider_name: &str) -> Value {
        json!({
            "providerName": provider_name,
            "deviceName": self.device_name,
            "utilizationPercent": self.utilization_percent,
            "vramUsedBytes": self.vram_used_bytes,
            "vramTotalBytes": self.vram_total_bytes,
        })
    }
}

/// Platform-appropriate CUDA provider identifier.
pub fn cuda_provider_name() -> &'static str {
    #[cfg(windows)]
    {
        "windows-cuda"
    }
    #[cfg(not(windows))]
    {
        "linux-cuda"
    }
}

/// Parse one CSV row from:
/// `nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits`
pub fn parse_nvidia_smi_csv(stdout: &str) -> Option<GpuInfo> {
    let first_line = stdout.lines().map(str::trim).find(|l| !l.is_empty())?;
    let parts: Vec<&str> = first_line.split(',').map(str::trim).collect();
    if parts.len() < 5 {
        return None;
    }
    let device_name = parts[0].to_string();
    if device_name.is_empty() {
        return None;
    }
    let driver_version = if parts[1].is_empty() || parts[1].eq_ignore_ascii_case("[N/A]") {
        None
    } else {
        Some(parts[1].to_string())
    };
    let utilization_percent = parts[2].parse::<f64>().ok().filter(|v| v.is_finite());
    let vram_used_bytes = parts[3]
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|mib| (mib * 1024.0 * 1024.0) as u64);
    let vram_total_bytes = parts[4]
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|mib| (mib * 1024.0 * 1024.0) as u64);

    Some(GpuInfo {
        device_name,
        vram_total_bytes,
        driver_version,
        utilization_percent,
        vram_used_bytes,
    })
}

/// Query local NVIDIA GPU telemetry via optional NVML feature first, falling back to `nvidia-smi`.
pub fn query_nvidia_gpu() -> Option<GpuInfo> {
    #[cfg(feature = "nvml")]
    if let Some(info) = nvml_probe::query_nvml() {
        return Some(info);
    }

    query_via_nvidia_smi()
}

/// Query NVIDIA GPU via `nvidia-smi` CLI.
pub fn query_via_nvidia_smi() -> Option<GpuInfo> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8(output.stdout).ok()?;
    parse_nvidia_smi_csv(&stdout)
}

/// Check whether a CLI binary is discoverable on `PATH` (or as a direct file path).
pub fn find_binary_in_path(name: &str) -> Option<std::path::PathBuf> {
    let direct = std::path::Path::new(name);
    if direct.components().count() > 1 {
        return direct.is_file().then(|| direct.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            if !name.to_ascii_lowercase().ends_with(".exe") {
                let with_exe = dir.join(format!("{name}.exe"));
                if with_exe.is_file() {
                    return Some(with_exe);
                }
            }
        }
    }
    None
}

#[cfg(feature = "nvml")]
mod nvml_probe {
    use std::ffi::{c_char, c_int, c_uint, c_void, CStr};

    use libloading::{Library, Symbol};

    use super::GpuInfo;

    const NVML_SUCCESS: c_int = 0;

    #[repr(C)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }

    #[repr(C)]
    struct NvmlUtilization {
        gpu: c_uint,
        memory: c_uint,
    }

    type NvmlInitV2 = unsafe extern "C" fn() -> c_int;
    type NvmlShutdown = unsafe extern "C" fn() -> c_int;
    type NvmlDeviceGetHandleByIndexV2 = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int;
    type NvmlDeviceGetName = unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_int;
    type NvmlSystemGetDriverVersion = unsafe extern "C" fn(*mut c_char, c_uint) -> c_int;
    type NvmlDeviceGetMemoryInfo = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int;
    type NvmlDeviceGetUtilizationRates =
        unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> c_int;

    fn load_nvml_library() -> Option<Library> {
        #[cfg(windows)]
        let candidates = ["nvml.dll"];
        #[cfg(not(windows))]
        let candidates = ["libnvidia-ml.so.1", "libnvidia-ml.so"];

        for name in candidates {
            if let Ok(lib) = unsafe { Library::new(name) } {
                return Some(lib);
            }
        }
        None
    }

    pub fn query_nvml() -> Option<GpuInfo> {
        let lib = load_nvml_library()?;
        unsafe {
            let init: Symbol<'_, NvmlInitV2> = lib.get(b"nvmlInit_v2\0").ok()?;
            let shutdown: Symbol<'_, NvmlShutdown> = lib.get(b"nvmlShutdown\0").ok()?;
            let get_handle: Symbol<'_, NvmlDeviceGetHandleByIndexV2> =
                lib.get(b"nvmlDeviceGetHandleByIndex_v2\0").ok()?;
            let get_name: Symbol<'_, NvmlDeviceGetName> = lib.get(b"nvmlDeviceGetName\0").ok()?;
            let get_driver: Symbol<'_, NvmlSystemGetDriverVersion> =
                lib.get(b"nvmlSystemGetDriverVersion\0").ok()?;
            let get_mem: Symbol<'_, NvmlDeviceGetMemoryInfo> =
                lib.get(b"nvmlDeviceGetMemoryInfo\0").ok()?;
            let get_util: Symbol<'_, NvmlDeviceGetUtilizationRates> =
                lib.get(b"nvmlDeviceGetUtilizationRates\0").ok()?;

            if init() != NVML_SUCCESS {
                return None;
            }

            let mut dev: *mut c_void = std::ptr::null_mut();
            let result = if get_handle(0, &mut dev) == NVML_SUCCESS && !dev.is_null() {
                let mut name_buf = [0 as c_char; 96];
                let device_name =
                    if get_name(dev, name_buf.as_mut_ptr(), name_buf.len() as c_uint) == NVML_SUCCESS
                    {
                        CStr::from_ptr(name_buf.as_ptr())
                            .to_string_lossy()
                            .into_owned()
                    } else {
                        "NVIDIA GPU".to_string()
                    };

                let mut drv_buf = [0 as c_char; 80];
                let driver_version = if get_driver(drv_buf.as_mut_ptr(), drv_buf.len() as c_uint)
                    == NVML_SUCCESS
                {
                    Some(
                        CStr::from_ptr(drv_buf.as_ptr())
                            .to_string_lossy()
                            .into_owned(),
                    )
                } else {
                    None
                };

                let mut mem = NvmlMemory {
                    total: 0,
                    free: 0,
                    used: 0,
                };
                let (vram_total_bytes, vram_used_bytes) = if get_mem(dev, &mut mem) == NVML_SUCCESS {
                    (Some(mem.total), Some(mem.used))
                } else {
                    (None, None)
                };

                let mut util = NvmlUtilization { gpu: 0, memory: 0 };
                let utilization_percent = if get_util(dev, &mut util) == NVML_SUCCESS {
                    Some(f64::from(util.gpu))
                } else {
                    None
                };

                Some(GpuInfo {
                    device_name,
                    vram_total_bytes,
                    driver_version,
                    utilization_percent,
                    vram_used_bytes,
                })
            } else {
                None
            };

            let _ = shutdown();
            result
        }
    }
}
