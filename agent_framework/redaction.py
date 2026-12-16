"""Credential patterns shared by mailbox, diagnostics and workload snapshots."""

import re

_CREDENTIAL = (
    r"(?<![A-Za-z0-9])(?:(?:api|secret|private)[._ -]?key|"
    r"(?:access|auth|refresh|bearer)[._ -]?token|password|passwd|authorization|cookie)"
    r"(?![A-Za-z0-9])"
)
PRIVATE_KEY = re.compile(_CREDENTIAL, re.I)
PRIVATE_VALUE = re.compile(
    r"-----BEGIN [^-]*PRIVATE KEY-----.*|"
    r"(?<![A-Za-z0-9_])(?:sk[-_]|sh_|gh[pousr]_|github_pat_|xox[baprs]-|AKIA|ASIA|eyJ)[\w.+/=-]{16,}|"
    rf"(?:{_CREDENTIAL}[\"']?\s*(?:[:=]\s*|\s+)|\b(?:bearer|basic)\s+)"
    r"(?:(?:is|bearer|basic)\s+)?(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)|"
    r"\b[\w+.-]+://[^/\s]+@\S*",
    re.I | re.S,
)
