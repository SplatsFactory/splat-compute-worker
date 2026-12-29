# Windows Headless NVIDIA GPU Setup

Run native `splat-worker.exe` on a Windows 10/11 NVIDIA PC so **Splats Factory** on your Mac can offload COLMAP/GLOMAP reconstruction, `gsplat` training, and optional refinement over **Splats Compute HTTP v1**.

## Prerequisites

- Windows 10/11 (x86_64) with an NVIDIA CUDA GPU
- Current NVIDIA Game Ready or Studio driver (`nvml.dll` and `nvidia-smi.exe` available)
- One execution backend:
  - **Python CUDA kernels (`--runner cuda`, recommended):** `uv` + Python 3.11–3.13 CUDA environment running `splat-gpu-kernels`
  - **Native CLI binaries (`--runner native-cli`, zero Python):** native Windows builds of `colmap.exe`, `glomap.exe`, and `brush.exe`

---

## 1. Install `splat-worker.exe`

Download the latest `splat-worker-windows-x86_64.zip` and `SHA256SUMS.txt` from [GitHub Releases](https://github.com/SplatsFactory/splat-compute-worker/releases) into `C:\splat-worker`:

```powershell
$InstallDir = "C:\splat-worker"
New-Item -ItemType Directory -Force -Path $InstallDir, "$InstallDir\data", "$InstallDir\logs" | Out-Null

# Replace <TAG> with a release tag such as v0.1.0
$Tag = "<TAG>"
$BaseUrl = "https://github.com/SplatsFactory/splat-compute-worker/releases/download/$Tag"

Invoke-WebRequest "$BaseUrl/splat-worker-windows-x86_64.zip" -OutFile "$InstallDir\splat-worker-windows-x86_64.zip"
Invoke-WebRequest "$BaseUrl/SHA256SUMS.txt" -OutFile "$InstallDir\SHA256SUMS.txt"

# Verify SHA-256 against SHA256SUMS.txt
$Actual = (Get-FileHash "$InstallDir\splat-worker-windows-x86_64.zip" -Algorithm SHA256).Hash.ToLower()
$Expected = (Select-String -Path "$InstallDir\SHA256SUMS.txt" -Pattern "splat-worker-windows-x86_64\.zip").Line.Split()[0].ToLower()
if ($Actual -ne $Expected) { throw "SHA-256 mismatch: $Actual != $Expected" }

Expand-Archive -Path "$InstallDir\splat-worker-windows-x86_64.zip" -DestinationPath $InstallDir -Force
& "$InstallDir\splat-worker.exe" --version
```

*(To build from source instead: install Rust with the MSVC toolchain and run `cargo build --release --locked --manifest-path rust/Cargo.toml --bin splat-worker --features splat-worker/nvml`.)*

---

## 2. Configure an Execution Backend

### Option A: `uv` Python CUDA Environment (`--runner cuda`, recommended)

Supports `reconstruct` (`pycolmap-cuda12`), `train` (`gsplat` MCMC), and optional `refine` (`difix_ref` / `genfusion`).

```powershell
# Install uv if not already installed
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Clone the repo into C:\splat-worker\src-repo (or install directly from git)
git clone https://github.com/SplatsFactory/splat-compute-worker.git C:\splat-worker\repo
cd C:\splat-worker\repo

# Create a dedicated Python 3.12 venv and install PyTorch CUDA + splat-gpu-kernels
uv venv C:\splat-worker\.venv --python 3.12
uv pip install --python C:\splat-worker\.venv\Scripts\python.exe `
  torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python C:\splat-worker\.venv\Scripts\python.exe -e ".[cuda]"
```

Verify `splat-gpu-kernels.exe` is ready:

```powershell
C:\splat-worker\.venv\Scripts\splat-gpu-kernels.exe --help
```

Pass `--kernel-cmd "C:\splat-worker\.venv\Scripts\splat-gpu-kernels.exe"` (or set `SPLAT_KERNEL_CMD`) when running `splat-worker.exe`.

> **Optional refine models:** To advertise opt-in diffusion enhancers in `/v1/health`, install the refine dependencies into the same venv and pass `--enable-refine-model difix_ref` (or set `SPLAT_REFINE_MODELS=difix_ref`).

### Option B: Native CLI Binaries (`--runner native-cli`, zero Python)

If you prefer running without Python, install native Windows binaries for `colmap.exe`, `glomap.exe`, and `brush.exe`, add them to `PATH` (or pass explicit paths):

```powershell
C:\splat-worker\splat-worker.exe serve `
  --runner native-cli `
  --colmap-bin "C:\tools\colmap\colmap.exe" `
  --glomap-bin "C:\tools\glomap\glomap.exe" `
  --brush-bin "C:\tools\brush\brush.exe" `
  --data-dir "C:\splat-worker\data"
```

---

## 3. Run Readiness Checks (`doctor`)

```powershell
C:\splat-worker\splat-worker.exe doctor `
  --data-dir "C:\splat-worker\data" `
  --kernel-cmd "C:\splat-worker\.venv\Scripts\splat-gpu-kernels.exe" `
  --no-endpoint-check
```

`doctor` checks GPU detection (dynamic `nvml.dll` first, `nvidia-smi` fallback), kernel/native binary paths, disk usage and free space, and lockfile state without allocating GPU memory.

---

## 4. Generate a Bearer Token & Test Interactively

Generate a 32-byte URL-safe bearer token and save it to an ACL-restricted file:

```powershell
$Bytes = New-Object byte[] 32
[System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($Bytes)
$Token = [Convert]::ToBase64String($Bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_')

$TokenFile = "C:\splat-worker\token.txt"
Set-Content -Path $TokenFile -Value $Token -NoNewline -Encoding ASCII

# Restrict token file ACL to current user + Administrators + SYSTEM only
icacls $TokenFile /inheritance:r /grant:r "${env:USERNAME}:(R)" "Administrators:(F)" "SYSTEM:(F)" | Out-Null
Write-Host "Bearer token saved to $TokenFile"
Write-Host $Token
```

Start the worker interactively on loopback first:

```powershell
$env:SPLAT_WORKER_TOKEN = Get-Content "C:\splat-worker\token.txt" -Raw
$env:SPLAT_WORKER_DATA_DIR = "C:\splat-worker\data"
$env:SPLAT_KERNEL_CMD = "C:\splat-worker\.venv\Scripts\splat-gpu-kernels.exe"

C:\splat-worker\splat-worker.exe serve --host 127.0.0.1 --port 8765 --runner cuda
```

Verify from another terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8765/v1/health
```

> **Auth enforcement:** `splat-worker.exe` refuses to bind non-loopback addresses (`0.0.0.0` or LAN IP) without an explicit `--token` or `SPLAT_WORKER_TOKEN`. Always front non-loopback listeners with TLS.

---

## 5. Secure Remote Access from Your Mac

### Recommended: Tailscale HTTPS (`tailscale serve`)

Keep `splat-worker.exe` bound to loopback (`--host 127.0.0.1 --port 8765`) with zero open Windows Firewall ports, and let Tailscale provide automatic trusted HTTPS certificates on your private tailnet:

```powershell
tailscale serve --bg http://127.0.0.1:8765
tailscale serve status
```

In **Splats Factory → Remote GPU Settings**, enter:
- **Worker URL:** `https://<your-windows-pc>.<your-tailnet>.ts.net`
- **Bearer Token:** contents of `C:\splat-worker\token.txt`

### Alternative: Direct Built-In Rustls TLS (`--tls-cert` / `--tls-key`)

`splat-worker.exe` natively serves HTTPS (HTTP/1.1 + HTTP/2) via `rustls` when given PEM certificate and private key files (for example, issued by `tailscale cert`, your LAN CA, or Let's Encrypt):

```powershell
C:\splat-worker\splat-worker.exe serve `
  --host 0.0.0.0 `
  --port 8765 `
  --data-dir "C:\splat-worker\data" `
  --runner cuda `
  --tls-cert "C:\splat-worker\certs\fullchain.pem" `
  --tls-key "C:\splat-worker\certs\privkey.pem"
```

Open Windows Firewall only on Private networks (never Public):

```powershell
New-NetFirewallRule `
  -DisplayName "Splats Worker HTTPS (8765)" `
  -Direction Inbound `
  -Protocol TCP `
  -LocalPort 8765 `
  -Profile Private `
  -Action Allow
```

---

## 6. Run Headlessly at Boot

First, prevent the Windows GPU host from sleeping while plugged in:

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```

### Option 1: Windows Service via NSSM (recommended)

Install [NSSM](https://nssm.cc/) (e.g. `winget install NSSM.NSSM`), then register `SplatWorker` in an elevated PowerShell prompt:

```powershell
$Token = (Get-Content "C:\splat-worker\token.txt" -Raw).Trim()

nssm install SplatWorker "C:\splat-worker\splat-worker.exe" `
  serve --host 127.0.0.1 --port 8765 --data-dir "C:\splat-worker\data" --runner cuda

nssm set SplatWorker AppDirectory "C:\splat-worker"
nssm set SplatWorker AppEnvironmentExtra `
  "SPLAT_WORKER_TOKEN=$Token" `
  "SPLAT_WORKER_DATA_DIR=C:\splat-worker\data" `
  "SPLAT_KERNEL_CMD=C:\splat-worker\.venv\Scripts\splat-gpu-kernels.exe"
nssm set SplatWorker AppStdout "C:\splat-worker\logs\stdout.log"
nssm set SplatWorker AppStderr "C:\splat-worker\logs\stderr.log"
nssm set SplatWorker AppRotateFiles 1
nssm set SplatWorker AppRotateBytes 10485760
nssm set SplatWorker Start SERVICE_AUTO_START

Start-Service SplatWorker
Get-Service SplatWorker
```

### Option 2: Windows Task Scheduler (zero extra tools)

Create a small launcher script `C:\splat-worker\start-worker.ps1` so the bearer token stays in the ACL-protected file instead of Task Scheduler arguments:

```powershell
# C:\splat-worker\start-worker.ps1
$ErrorActionPreference = "Stop"
$env:SPLAT_WORKER_TOKEN = (Get-Content "C:\splat-worker\token.txt" -Raw).Trim()
$env:SPLAT_WORKER_DATA_DIR = "C:\splat-worker\data"
$env:SPLAT_KERNEL_CMD = "C:\splat-worker\.venv\Scripts\splat-gpu-kernels.exe"

& "C:\splat-worker\splat-worker.exe" serve `
  --host 127.0.0.1 `
  --port 8765 `
  --data-dir "C:\splat-worker\data" `
  --runner cuda
```

Register it to start at boot (run in an elevated PowerShell prompt):

```powershell
$Action = New-ScheduledTaskAction `
  -Execute "powershell.exe" `
  -Argument "-NoProfile -ExecutionPolicy Bypass -File C:\splat-worker\start-worker.ps1" `
  -WorkingDirectory "C:\splat-worker"
$Trigger = New-ScheduledTaskTrigger -AtStartup
$Settings = New-ScheduledTaskSettingsSet `
  -AllowStartIfOnBatteries `
  -DontStopIfGoingOnBatteries `
  -ExecutionTimeLimit ([TimeSpan]::Zero) `
  -RestartCount 3 `
  -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask `
  -TaskName "SplatWorker" `
  -Action $Action `
  -Trigger $Trigger `
  -Settings $Settings `
  -User "SYSTEM" `
  -RunLevel Highest `
  -Force

Start-ScheduledTask -TaskName "SplatWorker"
```

### Periodic Disk Cleanup (`gc`)

Reclaim old terminal jobs and cached captures (never touches active jobs or lock-protected uploads):

```powershell
C:\splat-worker\splat-worker.exe gc --data-dir "C:\splat-worker\data" --max-gb 20 --max-age-days 7
```

---

## 7. Win32 Job Object VRAM Safety Guarantees

On Windows, terminating only a parent `python.exe` process often leaves child CUDA or COLMAP worker processes alive, pinning gigabytes of VRAM until reboot.

`splat-worker.exe` prevents orphaned GPU processes at the OS kernel level (`rust/crates/splat-worker/src/supervisor.rs`):

1. Every spawned kernel or native CLI subprocess is launched with `CREATE_NEW_PROCESS_GROUP` and immediately assigned to a dedicated Win32 Job Object (`CreateJobObjectW` + `AssignProcessToJobObject`) configured with **`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`**.
2. **Job cancellation (`POST /v1/jobs/{jobId}/cancel`) or graceful shutdown (`Ctrl+C` / service stop):** `splat-worker.exe` calls `TerminateJobObject`, atomically terminating the entire process tree and releasing all GPU VRAM immediately.
3. **Daemon crash or forced kill (`taskkill /F` / service restart):** Because `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` is enforced by the Windows kernel, closing the Job Object handle automatically kills every child and grandchild CUDA process—guaranteeing zero zombie VRAM leaks even if `splat-worker.exe` terminates unexpectedly.
