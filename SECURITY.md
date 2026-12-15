# Security Policy

## Security Boundaries & Trust Model

MyInfra is designed with strict separation between the untrusted optimization loop and the trusted evaluation/control plane:

- **Hardware & Filesystem Isolation**: Optimization agents execute inside a rootless `bwrap` sandbox with network access disabled and only authorized `/dev/nvidiaN` device nodes and isolated task worktrees mounted.
- **Frozen Judge Integrity**: Evaluation harnesses and reference probes are SHA-256 locked (`agent_framework/harness/judge.sha256`) and verified outside the sandbox before and after execution.
- **Skill Index Verification**: Built-in optimization skill cards in `skills/` are verified against `INDEX_SHA256` and audited for answer leakage.
- **Credential Hygiene**: `OPENAI_API_KEY`, `MYINFRA_API_KEY`, SSH host keys, and provider TOML configs remain strictly on the controller side and are never injected into the GPU sandbox, committed to git, or logged to artifacts.

## Reporting a Vulnerability

If you discover a security vulnerability — including sandbox escapes, judge integrity bypasses, credential leaks, or unauthorized GPU/device access — please **do not** open a public GitHub issue.

Instead, report it privately via **GitHub Security Advisories** ("Report a vulnerability" in the repository's **Security** tab), including:

1. Affected component (e.g., `harness/sandbox`, `mcp_server`, `skills_loader`, `drivers/api`, `web/monitor`).
2. Reproduction steps or proof-of-concept.
3. Potential impact on host isolation, judge integrity, or credential confidentiality.

We will acknowledge receipt and work with you on a coordinated fix before public disclosure.
