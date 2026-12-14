"""Site-side admission for the billed A0 Responses request."""

import argparse
from contextlib import contextmanager
import json
import signal
import subprocess
from threading import Event, Lock

from .site import SiteError, SiteRunner, exclusive
from .store import attempt_id, timestamp


def _job_lock(runner, job_id):
    return exclusive(runner.store.path / f"{job_id}.lock")


def _finish(runner, job_id, prior, outcome):
    site_ref = runner.profile["site_ref"]
    runner.store.finish({
        "task_id": f"a0-{site_ref.partition('@')[0]}", "attempt_id": job_id, "job_id": job_id,
        "site_ref": site_ref, "driver": prior["driver"],
        "started_at": prior["started_at"], "finished_at": timestamp(),
        "harness_unchanged": False, **outcome,
    })
    return runner.store.status(job_id)


def _recover(runner, job_id, prior):
    if prior is not None and prior["status"] == "running":
        return _finish(runner, job_id, prior, {
            "status": "failed_retryable", "error_code": "infra_error",
            "detail": "Previous attempt was interrupted",
        })
    return prior


def status(runner, job_id):
    prior = runner.store.status(job_id)
    if prior is None or prior["status"] != "running":
        return prior
    with _job_lock(runner, job_id) as acquired:
        prior = runner.store.status(job_id)
        return _recover(runner, job_id, prior) if acquired else prior


class _ApiAttempt:
    def __init__(self, runner, job_id, stop, acquired):
        self.runner = runner
        self.job_id = job_id
        self.stop = stop
        self.acquired = acquired
        self.reserved = False
        self.closed = False
        self.started = False
        self.worker = Lock()

    def reserve(self):
        with self.worker:
            if not self.acquired or self.reserved or self.closed or self.stop.is_set():
                return False
            prior = self.runner.store.status(self.job_id)
            if _recover(self.runner, self.job_id, prior) is not None:
                return False
            # This row is durable before the controller can send a model request.
            self.reserved = self.runner.store.claim(self.job_id, "api")
            return self.reserved

    def run(self):
        with self.worker:
            if not self.reserved or self.closed:
                raise ValueError("A0 API attempt was not reserved in this session")
            prior = self.runner.store.status(self.job_id)
            if self.started or prior["status"] != "running":
                return prior
            self.started = True
            try:
                outcome = self.runner.execute(self.job_id, self.stop)
                outcome.update(status="succeeded", error_code=None)
            except SiteError as failure:
                outcome = {"status": failure.status, "error_code": failure.code, "detail": str(failure)}
            except (OSError, ValueError, subprocess.SubprocessError) as failure:
                outcome = {"status": "failed_fatal", "error_code": "infra_error", "detail": str(failure)}
            return _finish(self.runner, self.job_id, prior, outcome)

    def close(self):
        self.stop.set()
        # Keep the site lock until the probe has observed cancellation and exited.
        with self.worker:
            self.closed = True
            if self.reserved:
                _recover(self.runner, self.job_id, self.runner.store.status(self.job_id))


@contextmanager
def api_attempt(runner, job_id, stop):
    with _job_lock(runner, job_id) as acquired:
        attempt = _ApiAttempt(runner, job_id, stop, acquired)
        try:
            yield attempt
        finally:
            attempt.close()


def serve(runner, job_id, stop):
    from anyio import to_thread
    from mcp.server.mcpserver import MCPServer
    from pydantic import BaseModel

    from .mcp_server import Ack

    class Reservation(BaseModel):
        job_id: str
        accepted: bool

    server = MCPServer("MyInfra")

    with api_attempt(runner, job_id, stop) as attempt:
        @server.tool()
        def reserve_a0() -> Reservation:
            """Reserve this API attempt in the trusted site ledger before requesting a model."""
            return Reservation(job_id=job_id, accepted=attempt.reserve())

        @server.tool()
        async def run_a0() -> Ack:
            """Run the fixed, frozen BF16 probe for the reserved attempt."""
            try:
                result = await to_thread.run_sync(attempt.run, abandon_on_cancel=True)
            except BaseException:
                stop.set()
                raise
            return Ack(job_id=result["job_id"], status=result["status"])

        server.run(transport="stdio")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("status", "mcp"))
    parser.add_argument("job_id", type=attempt_id)
    args = parser.parse_args()
    runner = SiteRunner()
    if args.action == "status":
        print(json.dumps(status(runner, args.job_id), sort_keys=True))
    else:
        stop = Event()
        for signo in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            signal.signal(signo, lambda *_: stop.set())
        serve(runner, args.job_id, stop)


if __name__ == "__main__":
    main()
