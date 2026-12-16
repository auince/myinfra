from ..proposal_api import complete_reserved as complete
from .observe import save, sha
from .planner import catalog, load, propose
from .verifier import inspect_baseline


def generate(root, source, work, config, history, turn, ask=complete):
    obs = load(work / "observation.json")
    if any(sha(root / p) != value for p, value in obs["inputs"].items()):
        raise ValueError("site drift")
    if sha(work / "profile.json") != obs["profile_sha256"]:
        raise ValueError("profile drift")
    base = obs["baseline"]
    perf = inspect_baseline(root, base)
    if perf["status"] != "READY":
        raise ValueError("baseline validation")
    index = catalog(root, base, source)
    decision, req = propose(
        work,
        source,
        index,
        perf,
        load(work / "profile.json"),
        history,
        turn,
        lambda p, out: ask(config, p, out),
    )
    save(
        work / f"decision{turn}.json",
        {"request": req.name, "response_sha256": sha(req / "proposal.json"), "decision": decision},
    )
    return decision, req
