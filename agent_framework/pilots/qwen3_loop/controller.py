"""Local, one-candidate policy optimization. The trusted operator supplies a site adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from urllib.request import Request, build_opener

from agent_framework.drivers.api import load_target, _NoRedirect
from . import judge
from .guard import check_source
from .profile import instruction

SOURCE = "vllm/config/vllm.py"
ANCHOR = "        default_config = OPTIMIZATION_LEVEL_TO_CONFIG[self.optimization_level]"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, ensure_ascii=False, allow_nan=False)


def complete(directory, prompt, work):
    """No secrets or sample texts are included in the source editor context."""
    files = [directory / f for f in ("config.toml", "api.key", "allowed_endpoint.sha256")]
    for file in files:
        if (file.is_symlink() or not file.is_file() or file.stat().st_uid != os.getuid()
                or file.stat().st_mode & 0o077):
            raise PermissionError("expected private provider files")
    config, secret, endpoint = files
    target = load_target(None, config)
    if sha(target.endpoint.encode()) != endpoint.read_text().strip():
        raise PermissionError("endpoint pin mismatch")
    request = dict(model=target.model, store=False, input=prompt)
    if target.service_tier:
        request["service_tier"] = target.service_tier
    save(work / "request.json", {"prompt_sha256": sha(prompt.encode()), "model": target.model})
    req = Request(target.endpoint, json.dumps(request).encode(), headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + secret.read_text().strip(),
    })
    with build_opener(_NoRedirect()).open(req, timeout=180) as stream:
        response = json.load(stream)
    if response["model"] != target.model or response["status"] != "completed":
        raise ValueError("provider did not complete the selected model")
    text = "\n".join(p["text"] for o in response["output"] if o["type"] == "message"
                     for p in o.get("content", []) if p["type"] == "output_text")
    save(work / "proposal.json", dict(response=sha(response["id"].encode()),
                                     model=target.model, text=text))
    return text


def optimize(work, source, profile, adapter, ask):
    """No retries of a billed call. Only a validated local insertion reaches the host."""
    work.mkdir(mode=0o700, parents=True, exist_ok=False)
    if source.is_symlink() or not source.is_file():
        raise ValueError("expected a regular source file")
    original = source.read_bytes()
    text = original.decode()
    if text.count(ANCHOR) != 1:
        raise ValueError("wrong source revision")
    start = text.index(ANCHOR)
    prompt = profile + "\nSource insertion point:\n" + text[max(start-258, 0):start+155]
    answer = ask(prompt, work)
    insertion = check_source(answer)
    patch = textwrap.indent(insertion, "        ")
    revised = text.replace(ANCHOR, patch + "\n" + ANCHOR).encode()
    compile(revised, SOURCE, "exec", dont_inherit=True)
    (work / "candidate.py").write_bytes(revised)
    plan = dict(judge.POLICY, judge_sha256=sha(Path(judge.__file__).read_bytes()),
                base_sha256=sha(original), candidate_sha256=sha(revised))
    save(work / "pins.json", plan)
    # The external host must never execute candidate code outside the GPU sandbox.
    adapter(work)
    for role in judge.ROLES:
        run, _ = judge.load(work / (role + ".json"))
        holdout = run.get("holdout_ids")
        if not isinstance(holdout, list) or len(holdout) != 8 or any(
                not isinstance(row, list) or len(row) != 24 for row in holdout):
            raise ValueError("incomplete holdout")
    if sha(Path(judge.__file__).read_bytes()) != plan["judge_sha256"]:
        raise ValueError("judge changed")
    actual, _ = judge.load(work / "plan.json")
    if any(actual.get(k) != v for k, v in plan.items()):
        raise ValueError("host changed pinned measurements or source")
    if source.read_bytes() != original or (work / "candidate.py").read_bytes() != revised:
        raise ValueError("mutable source during measurement")
    command = [sys.executable, "-I", "-B", "-S", judge.__file__]
    command.extend(str(work / (k + ".json")) for k in ("plan", *judge.ROLES))
    verdict = subprocess.run(command, capture_output=True, timeout=30)
    data = json.loads(verdict.stdout)
    if data["status"] != {0:"PASS", 1:"REJECT", 2:"INVALID"}.get(verdict.returncode):
        raise ValueError("bad judge exit code")
    save(work / "decision.json", data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("controller", "source", "eager", "graph", "adapter", "work"):
        parser.add_argument("--" + item, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    host = args.adapter.resolve(strict=True)
    def execute(work):
        subprocess.run([sys.executable, "-IB", str(host), str(work.resolve())], check=True,
                       timeout=1200, env={"PATH": os.defpath, "HOME": str(Path.home())})
    decision = optimize(args.work, args.source / SOURCE, instruction(args.eager, args.graph), execute,
                        lambda prompt, work: complete(args.controller, prompt, work))
    print(json.dumps(decision, sort_keys=True))
    return {"PASS": 0, "REJECT": 1, "INVALID": 2}[decision["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
