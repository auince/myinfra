"""Host-only binding for the optional, reviewed local runtime."""

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from .config import IDENTITY

if TYPE_CHECKING:
    from agent_framework.source_runtime import TrustedLocal


@dataclass(frozen=True, kw_only=True)
class RuntimeGrant:
    """A host can authorize exactly one attempt, or revoke its future calls."""

    task_id: str
    run_id: str
    attempt_id: str
    state_dir: str
    policy: "TrustedLocal" = field(repr=False)
    _revoked: Event = field(default_factory=Event, init=False, repr=False, compare=False)

    def revoke(self):
        self._revoked.set()

    def matches(self, context):
        return (not self._revoked.is_set()
                and all(getattr(self, key) == context[key] for key in IDENTITY)
                and Path(self.state_dir).is_absolute()
                and Path(self.state_dir).resolve(strict=True) == Path(context["state_dir"]))


REASONS = {
    "authorized": None,
    "disabled": "Operation disabled by task policy.",
    "not_installed": "Runtime module or dependency not installed.",
    "missing_policy": "Runtime installed. Trusted host policy required.",
    "unsupported": "Incompatible runtime, policy or source resolver.",
    "denied": "Host grant revoked or bound to another attempt.",
    "unreviewed": "Current source or dependency pins not approved.",
}


class RuntimeAccess:
    """Only pass a typed, attempt-bound policy to the fixed runtime module."""

    def __init__(self, grant):
        self.grant = grant
        self.state = "unsupported"
        self.policy = None

    def bind(self, module, context, resolve):
        expected = getattr(module, "TrustedLocal", None)
        if not (isinstance(expected, type) and callable(getattr(module, "create_backend", None))
                and callable(resolve)):
            return None
        if self.grant is None:
            self.state = "missing_policy"
            return None
        if type(self.grant) is not RuntimeGrant or type(self.grant.policy) is not expected:
            return None
        if not self.grant.matches(context):
            self.state = "denied"
            return None
        # No merge with JSON, no host-controlled factory names on the wire.
        backend = module.create_backend({**context, "resolve_revision": resolve,
                                         "runtime": {"policy": deepcopy(self.grant.policy)}})
        if not all(callable(getattr(backend, method, None)) for method in ("call", "inspect")):
            return None
        self.policy = backend.policy
        self.state = "authorized"
        return backend

    @property
    def revoked(self):
        return self.grant is None or self.grant._revoked.is_set()

    def capability(self, snapshot):
        state = self.state
        if state == "authorized":
            if self.revoked:
                state = "denied"
            else:
                try:
                    repos = snapshot["repos"]
                    self.policy.check({r["repo_id"]: r["commit"] for r in repos})
                    if any(self.policy.exported_trees.get(r["commit"]) != r["tree"] for r in repos):
                        state = "unreviewed"
                except Exception:
                    state = "unreviewed"
        return {"state": state, "available": state == "authorized", "reason": REASONS[state]}
