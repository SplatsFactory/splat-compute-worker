# Security Policy

## Reporting a Vulnerability

Do not open public GitHub issues for security vulnerabilities. Report them privately via GitHub Security Advisories on this repository with reproduction details and affected versions.

## Trust Boundaries & Hardening

- **Remote Linux/Windows NVIDIA workers (`splat-worker`):** Always supply a strong random `--token` (`SPLAT_WORKER_TOKEN`) and front non-loopback deployments with TLS/HTTPS (`--tls-cert` / `--tls-key`, Tailscale HTTPS, or a private VPN/SSH tunnel). `--no-auth` is restricted to `--runner mock` on loopback.
- **Secret handling:** Bearer tokens and Colab proxy/OAuth/API tokens are scrubbed from error messages, NDJSON kernel events (`splat-gpu-kernels`), and rotating daemon logs (`<data_dir>/logs/`).
- **Upload & archive safety:** All relative paths are checked against traversal, uploaded chunks are bounded (8 MiB PUT chunks, 1 MiB JSON payloads) and SHA-256 verified, and tar extraction rejects symlinks and path escapes.
