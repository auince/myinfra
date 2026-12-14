"""Local checks for #14. Nothing here issues a grant, starts a process or deletes a release."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import xml.etree.ElementTree as XML


DEFAULT_PROFILE_PATH = Path(__file__).resolve().parents[1] / "sites" / "l40-frp-profile.json"
NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*")
ENGINE_KEYS = {
    "codex": {"OPENAI_API_KEY"},
    "api": {"OPENAI_API_KEY", "ANTHROPIC_API_KEY"},
    "claude": {"ANTHROPIC_API_KEY"},
    "agy": {"GEMINI_API_KEY", "GOOGLE_API_KEY", "AGY_API_KEY"},
}


class StrictEnvError(PermissionError, ValueError):
    """No user input in diagnostics, including malformed keys and credential values."""


def identifier(value: str) -> str:
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise ValueError("Invalid job identifier")
    return value


def digest(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def private_directory(path: str | Path) -> Path:
    """Check an existing controller-owned directory, including its path components."""
    path = Path(path).absolute()
    # The system paths /tmp and /var on Darwin are aliases of /private/{tmp,var}.
    if os.uname().sysname == "Darwin" and path.parts[1:2] in (("tmp",), ("var",)):
        path = Path("/private").joinpath(*path.parts[1:])
    if ".." in path.parts or path.resolve(strict=True) != path:
        raise PermissionError("Expected a canonical private path")
    st = path.lstat()
    if st.st_uid != os.geteuid() or st.st_mode != stat.S_IFDIR | 0o700:
        raise PermissionError("Expected a private directory owned by this controller")
    return path


def read_private(path: Path) -> bytes:
    private_directory(path.parent)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise StrictEnvError("Expected a regular file")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        st = os.fstat(stream.fileno())
        if (not os.path.samestat(before, st) or st.st_uid != os.geteuid() or
                st.st_nlink != 1 or st.st_mode != stat.S_IFREG | 0o600):
            raise StrictEnvError("Expected a private regular file with mode 0600")
        return stream.read()


def read_strict_env_file(env_file: str | Path, *, engine=None, source_root=None,
                         check_ignored=None) -> tuple[str, ...]:
    """Validate only. A controller must verify the exact untracked, ignored source.

    Never hand a value to the command builder or include one in an exception.
    """
    try:
        root = private_directory(source_root)
        path = Path(env_file).absolute()
        if path != root / ".env" or check_ignored(path) is not True:
            raise StrictEnvError("Untrusted source")
        content = read_private(path).decode("utf-8")
        keys = set()
        for raw in content.splitlines():
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            key, sep, value = raw.partition("=")
            if (key not in ENGINE_KEYS[engine] or key in keys or not sep or
                    not re.fullmatch(r"""[^\s'"\x00]+""", value)):
                raise StrictEnvError("Malformed entry")
            keys.add(key)
        if keys:
            return tuple(sorted(keys))
    except Exception:
        # The external verifier may itself raise an exception containing credential material.
        pass
    raise StrictEnvError("Credential source or format rejected")


def load_profile(profile=None) -> dict:
    """Use the bundled execution profile. A B0 document or CLI path cannot override it."""
    local = json.loads(DEFAULT_PROFILE_PATH.read_text(encoding="utf-8"))
    if profile is not None and (not isinstance(profile, Mapping) or digest(dict(profile)) != digest(local)):
        raise PermissionError("Local execution profile mismatch")
    return local


def project_b0_site(profile: Mapping, metadata: Mapping, *, validate_site_profile=None) -> dict:
    """Pure projection for a trusted controller with independent B0 metadata and validator."""
    local = load_profile(profile)
    required = {"runner", "protected_resources", "capabilities", "inventory_ref", "lease_policy_ref"}
    if not callable(validate_site_profile) or set(metadata) != required:
        raise PermissionError("Missing B0 projection inputs")
    site, revision = local["site_ref"].split("@")
    projection = {
        **metadata,
        "site_id": site, "revision": revision, "site_ref": local["site_ref"],
        "devices": [{k: d[k] for k in ("index", "uuid", "protected", "numa_node")}
                    for d in local["devices"]],
        "writable_mounts": [local["work_root_default"], local["local_tmp_default"]],
        "ro_mounts": local["readonly_paths"],
    }
    # A schema check is not approval to register this revision or to use a GPU.
    if (projection["runner"] != "bwrap_local" or not projection["protected_resources"]
            or not projection["capabilities"]):
        raise PermissionError("Missing site policy")
    snapshot = json.loads(json.dumps(projection, allow_nan=False))
    if validate_site_profile(snapshot) != projection:
        raise ValueError("Invalid B0 projection")
    return snapshot


def parse_gpu_indices(gpu_indices: int | str | Iterable[int | str]) -> list[int]:
    items = re.split(r"[\s,]+", gpu_indices.strip()) if isinstance(gpu_indices, str) else (
        [gpu_indices] if isinstance(gpu_indices, int) else list(gpu_indices)
    )
    if not items or not all(isinstance(i, (str, int)) and re.fullmatch(r"[0-9]+", str(i))
                            for i in items):
        raise ValueError("Invalid GPU indices")
    indices = list(map(int, items))
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate GPU indices")
    return indices


def requested_devices(profile: dict, indices) -> list[dict]:
    devices = {d["index"]: d for d in profile["devices"]}
    selected = parse_gpu_indices(indices)
    if any(i not in devices or devices[i].get("protected") is not False for i in selected):
        raise PermissionError("Unknown or protected device")
    return [devices[i] for i in selected]


def _query_gpu_xml(device, query):
    idx, uuid = device["index"], device["uuid"]
    observed = query("nvidia-smi", "-i", str(idx), "--query-gpu=uuid", "--format=csv,noheader")
    if observed.strip() != uuid:
        raise RuntimeError("GPU UUID mismatch")
    gpus = XML.fromstring(query("nvidia-smi", "-q", "-x", "-i", uuid)).findall("gpu")
    if len(gpus) != 1 or gpus[0].findtext("uuid") != uuid:
        raise RuntimeError("GPU XML identity mismatch")
    gpu = gpus[0]
    minor = gpu.findtext("minor_number", "").strip()
    if not minor.isdecimal() or gpu.find("processes") is None:
        raise RuntimeError("Incomplete device inventory")
    busy = any(p.findtext("type", "").strip() != "G" for p in gpu.findall("processes/process_info"))
    return int(minor), busy


def resolve_gpu_devices(profile, gpu_indices, *, allow_protected=False, host_cmd_fn=None) -> list[dict]:
    """Diagnostic mapping from an injected reader only. Not a lease or builder input."""
    if allow_protected or host_cmd_fn is None:
        raise PermissionError("Device override or missing inventory")
    selected = requested_devices(load_profile(profile), gpu_indices)
    resolved = []
    for dev in selected:
        minor, busy = _query_gpu_xml(dev, host_cmd_fn)
        if busy or any(r["minor_number"] == minor for r in resolved):
            raise RuntimeError("Busy device or duplicate minor")
        resolved.append({"index": dev["index"], "uuid": dev["uuid"],
                         "minor_number": minor, "device_path": Path(f"/dev/nvidia{minor}")})
    return resolved


@contextmanager
def local_locks(directory: Path, resources: Iterable[str]):
    """Local contention check only. No claim on SiteRunner's lease namespace."""
    directory = private_directory(directory)
    keys = sorted(identifier(k) for k in resources)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Expected unique resource keys")
    with ExitStack() as locks:
        for key in keys:
            fd = os.open(directory / (key + ".lock"), os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600)
            locks.callback(os.close, fd)
            st = os.fstat(fd)
            if st.st_uid != os.geteuid() or st.st_nlink != 1 or st.st_mode != stat.S_IFREG | 0o600:
                raise PermissionError("Unsafe lock")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@dataclass(frozen=True)
class ReleaseRecord:
    """External registry evidence, never inferred from filenames or local mtimes."""
    job_id: str
    owner_uid: int
    device: int
    inode: int
    expires_at: int


@contextmanager
def expired_sample(sample_root: Path, path: Path, record: ReleaseRecord, *, job_id: str, now: int):
    """Model the controller's locked eligibility check. No production deletion operation."""
    parent = private_directory(sample_root)
    if path.parent != parent or record.job_id != job_id:
        raise PermissionError("Sample scope mismatch")
    with local_locks(parent, [job_id]):
        st = private_directory(path).stat()
        if (record.owner_uid != st.st_uid or (record.device, record.inode) != (st.st_dev, st.st_ino)
                or type(record.expires_at) is not int or type(now) is not int
                or not 0 < record.expires_at <= now):
            raise PermissionError("Sample ownership or expiry unverified")
        yield path


def check_site_health(profile=None, gpu_indices=None, *, release_root=None,
                      cleanup_stale_releases=False, host_cmd_fn=None, disk_usage_fn=None) -> dict:
    """Read injected diagnostics. Protected service identity and release registry are absent."""
    if cleanup_stale_releases:
        raise PermissionError("No trusted release registry")
    local = load_profile(profile)
    errors = ["Protected service identity unverified"]
    disks, requested, protected = {}, [], []
    if release_root is not None:
        errors.append("Release ownership and expiry unverified")
    if disk_usage_fn is not None:
        for mount, limit in local["disk_min_gb"].items():
            try:
                free = disk_usage_fn(mount)[2] / 1024**3
                disks[mount] = {"free_gib": free, "min_gib": limit, "ok": free >= limit}
                if not free >= limit:
                    errors.append("Insufficient disk space")
            except OSError:
                errors.append("Disk check failed")
    if host_cmd_fn is not None:
        try:
            if gpu_indices is not None:
                requested = resolve_gpu_devices(local, gpu_indices, host_cmd_fn=host_cmd_fn)
            for dev in local["devices"]:
                if dev["protected"]:
                    minor, active = _query_gpu_xml(dev, host_cmd_fn)
                    protected.append({"index": dev["index"], "minor_number": minor, "active": active})
        except (ValueError, RuntimeError, OSError, XML.ParseError):
            errors.append("Incomplete or invalid inventory")
    return {"site_ref": local["site_ref"], "healthy": False, "errors": errors,
            "disks": disks, "requested_gpus": requested, "protected_gpus": protected,
            "stale_releases": [], "removed_releases": []}
