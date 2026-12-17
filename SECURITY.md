# Security Policy

## Security Boundaries & Trust Model

The controller, workload manifests, interpreters, site configuration, model files and operator-supplied Python callbacks are trusted. Review them before use. Model proposals can change source code and must be treated as untrusted.

### Execution modes

- Built-in GPU pilot drivers default to `MYINFRA_EXECUTION_MODE=isolated`. Linux must support unprivileged bubblewrap namespaces. The host needs NVIDIA inventory access and the selected device nodes. Workers have a private network namespace with loopback for rank rendezvous, read-only runtime and input mounts, and writable per-arm scratch. An isolation failure stops that arm.
- `MYINFRA_EXECUTION_MODE=trusted` explicitly permits local execution without this boundary. Use it only with reviewed code on a trusted host. Operator-defined generic callbacks, synthetic fixtures and external services have their own execution policies. Callbacks needing isolation must launch their workers through an appropriate boundary.
- Use dedicated source, data, interpreter and model directories. Anything under a mounted directory may be readable by the worker. Audio manifests can reference files from extra directories via `resource_roots`. Only files referenced by the selected slice are added as mounts. Keep credentials and private application state outside these paths. The built-in worker launcher passes a restricted environment and uses a private home.

### Evidence and limitations

- The separate A0 harness checks its pinned `judge.sha256` manifest. Pilot runs record launch settings and a digest of pilot Python files in `launch.json`. The host checks the code digest after execution. This comparison cannot attest to Python behavior inside the worker.
- The fixed kernel catalog is pinned independently. The planning loop snapshots the task skill catalog for a run and records selected content digests. Skill text cannot grant filesystem permissions.
- Candidates and measurement code can share one interpreter. CUDA driver access, timing integrity, forged self-reports, resource exhaustion and malicious native code remain concerns. Use disposable machines and an independent externally controlled judge for adversarial workloads. Keep run logs and proposal traces private.

## Reporting a Vulnerability

If you discover a security vulnerability — including sandbox escapes, judge integrity bypasses, credential leaks, or unauthorized GPU/device access — please **do not** open a public GitHub issue.

Instead, report it privately via **GitHub Security Advisories** ("Report a vulnerability" in the repository's **Security** tab), including:

1. Affected component (e.g., `harness/sandbox`, `mcp_server`, `skills_loader`, `drivers/api`, `web/monitor`).
2. Reproduction steps or proof-of-concept.
3. Potential impact on host isolation, judge integrity, or credential confidentiality.

We will acknowledge receipt and work with you on a coordinated fix before public disclosure.
