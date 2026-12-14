"""Join role-scoped evidence to the live loop without changing the frozen result."""

import os

from . import dimension_queue as queue
from . import dimensions, retest
from . import verifier as v
from .observe import event

_STATES = ("PASS", "REJECT", "MISSING", "INVALID")


def project(data):
    """Expose only the three controlled status codes to agents."""
    if not isinstance(data, dict) or not isinstance(data.get("status"), dict):
        return None
    rows = data["status"]
    if set(rows) != set(dimensions.KEYS) or any(x not in _STATES for x in rows.values()):
        return None
    return {k: rows[k] for k in dimensions.KEYS}


def _folder(work, turn):
    return work if turn == 1 else work / ("review-" + str(turn))


def _observation(work, device):
    if (work / "observation.json").is_file():
        return work.name
    entries = v._load(work.parent / "sites.json")
    (name,) = [s["observation"] for s in entries if s["device"] == device]
    return name


def attach(result, root, work, turn, first, device):
    """A failed supplemental measurement never replaces an original usable result."""
    label = result["label"]
    tasks = (first, "UC" + label.upper(), "UR" + label.upper())
    folder = _folder(work, turn)
    event(work, "dimension.review.start", turn=turn)
    try:
        if turn != 1:
            folder.mkdir(mode=0o700)
        if (work / "observation.json").is_file():
            queue._publish(folder / "review-site.json", queue._encode({"device": device}))
        review = retest.record(
            folder,
            root,
            label,
            tasks,
            device,
            _observation(work, device),
            stops=(work / "STOP", work.parent / "STOP"),
        )
    except (ValueError, OSError, KeyError, TypeError, v._Invalid) as error:
        # SiteUnsafe propagates: unconfirmed release must always halt the site.
        event(work, "dimension.unavailable", turn=turn, reason=type(error).__name__)
        review = {
            "status": dict.fromkeys(dimensions.KEYS, "INVALID"),
            "unavailable": True,
            "formal": False,
            "acceptance_eligible": False,
        }
    result["dimension_review"] = review
    if result["status"] == "PASS" and any(state != "PASS" for state in review["status"].values()):
        result.update(
            status="INVALID",
            passed=False,
            formal=False,
            acceptance_eligible=False,
            reasons=["dimension_evidence_incomplete"],
        )
    event(work, "dimension.review.end", turn=turn, status=review["status"])


def verify_saved(root, work, entry, turn, first, device):
    """Bind live feedback to source files, tickets, and independent replay at read time."""
    path = _folder(work, turn)
    if "dimension_review" not in entry:
        if os.path.lexists(path / "dimensions.json"):
            raise ValueError("missing dimension review")
        return
    data = entry["dimension_review"]
    label = entry["label"]
    tasks = (first, "UC" + label.upper(), "UR" + label.upper())
    if data.get("unavailable") is True:
        if entry["status"] == "PASS" or data.get("status") != dict.fromkeys(
            dimensions.KEYS, "INVALID"
        ):
            raise ValueError("unavailable dimension promotion")
        return
    if device is None:
        device = v._load(path / "review-site.json")["device"]
    original = dimensions.assess(root, label, *tasks, device)
    if v._digest(original) != v._digest(v._load(path / "dimensions.json")):
        raise ValueError("changed dimension review")
    requested = queue.plan(original)
    if requested:
        retest._verify_ticket(path, original)
    elif os.path.lexists(path / "dimension-retest.json"):
        raise ValueError("unsolicited retest")
    completed = os.path.lexists(path / "dimensions-final.json")
    current = retest.replay(path, root, label, tasks, device) if completed else original
    expected = dict(
        status={k: current["dimensions"][k]["status"] for k in dimensions.KEYS},
        requested=requested,
        completed=completed,
        evidence_sha256=current["evidence_sha256"],
        formal=False,
        acceptance_eligible=False,
    )
    if v._digest(expected) != v._digest(data) or (
        entry["status"] == "PASS" and any(x != "PASS" for x in expected["status"].values())
    ):
        raise ValueError("changed dimension feedback")
