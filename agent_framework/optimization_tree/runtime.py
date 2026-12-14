"""Cooperative host lifecycle. No callbacks run under a database transaction."""

from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
import threading
import time

from .contract import TreeError, identifier, number, require
from .ledger import submission, uid


def site_lease(state_dir, allowed_devices):
    """Share the site's <GPU UUID>.lock files, including the frozen A0 lock."""
    from agent_framework.site import PROFILE, exclusive

    root = Path(state_dir)
    allowed = frozenset(allowed_devices)
    require(root.is_dir() and allowed)
    for device in allowed:
        identifier(device)
    profile = json.loads(PROFILE.read_text())
    if profile["gpu_uuid"] in allowed:
        require(root.samefile(profile["state_dir"]), "unavailable")

    @contextmanager
    def acquire(job):
        resources = job["resources"]
        require(resources and set(resources) <= allowed, "unavailable")
        with ExitStack() as stack:
            for device in sorted(resources):
                if not stack.enter_context(exclusive(root / f"{device}.lock")):
                    stack.close()
                    yield False
                    return
            yield True

    return acquire


class Runtime:
    """One dispatch loop per slot. Each callback runs outside the calling tool thread."""

    def __init__(self, tree, *, execute, lease, analyze=None):
        require(callable(execute) and callable(lease) and (analyze is None or callable(analyze)))
        require(tree.continuous is None or analyze is None, "unavailable")
        self.tree = tree
        self.execute = execute
        self.analyze = analyze
        self.lease = lease
        self._actor = tree.bind(actor_id=uid("host"), scopes={"analyze", "propose"})
        self._halt = threading.Event()
        self._halt.set()
        self._gate = threading.Condition()
        self._pause = None
        self._claiming = self._active = 0
        self._threads = []
        self.errors = []

    def start(self):
        with self._gate:
            require(not self._threads, "busy")
            self._halt.clear()
            budget = self.tree.budget
            kinds = ["run"] * budget.parallel
            if self.analyze is not None:
                kinds.extend(["analysis"] * budget.analyses)
            for kind in kinds:
                thread = threading.Thread(target=self._loop, args=(kind,), name=f"tree-{kind}")
                thread.start()
                self._threads.append(thread)
        return self

    def stop(self):
        with self._gate:
            self._halt.set()
            self._pause = None
            threads = self._threads
            self._gate.notify_all()
        self.tree._notify()
        for thread in threads:
            thread.join()
        with self._gate:
            if self._threads is threads:
                self._threads = []

    def pause_dispatch(self) -> None:
        """Fence this host's claims at commit, without cancelling admitted work."""
        with self._gate:
            require(not self._halt.is_set(), "stopped")
            ticket = self._pause = self._pause or object()
            self._gate.wait_for(lambda: not self._claiming or self._pause is not ticket)
            require(self._pause is ticket, "stopped")

    def wait_drained(self, timeout=0.1) -> bool:
        """Only local callbacks and claims. Unknown receipts still need reconciliation."""
        number(timeout)
        require(timeout <= threading.TIMEOUT_MAX)
        with self._gate:
            ticket = self._pause
            if ticket is None:
                return False
            ready = self._gate.wait_for(
                lambda: self._pause is not ticket or not (self._claiming or self._active), timeout)
            return ready and self._pause is ticket

    def resume_dispatch(self) -> None:
        """Reopen the same host only after authorization and accounting checks."""
        with self._gate:
            require(not self._halt.is_set(), "stopped")
            ticket = self._pause
            require(ticket is not None and not (self._claiming or self._active), "busy")
        with self.tree._transaction() as ledger:
            running = ledger.data["state"] == "running"
            clear = not ledger.holds
        with self._gate:
            require(running and not self._halt.is_set(), "stopped")
            require(clear and self._pause is ticket, "busy")
            self._pause = None
            self._gate.notify_all()
        self.tree._notify()

    @contextmanager
    def _claim_slot(self):
        # Include the commit in the fence. Never hold the condition over SQLite or a callback.
        with self._gate:
            self._gate.wait_for(lambda: self._pause is None)
            self._claiming += 1
        try:
            yield
        finally:
            with self._gate:
                self._claiming -= 1
                self._gate.notify_all()

    def _loop(self, kind):
        while not self._halt.is_set():
            generation = self.tree._generation
            try:
                with self._claim_slot():
                    if self._halt.is_set():
                        return
                    with self.tree._transaction() as ledger:
                        if self._halt.is_set() or ledger.data["state"] in ("completed", "exhausted"):
                            return
                        if self._pause is not None:
                            continue
                        job = (ledger.take_run() if kind == "run"
                               else ledger.take_analysis(self._actor.actor_id))
                    if job:
                        with self._gate:
                            self._active += 1
                if job:
                    try:
                        self._perform(kind, job)
                    finally:
                        with self._gate:
                            self._active -= 1
                            self._gate.notify_all()
                    continue
            except Exception as error:
                self.errors.append(("dispatcher", type(error).__name__))
            if not self._halt.is_set():
                self.tree._wait(generation, 0.5)

    def _perform(self, kind, job):
        key = job["attempt_id" if kind == "run" else "analysis_id"]
        deadline = job["expires_at"]

        def cancelled():
            return self._halt.is_set() or time.time() >= deadline or self.tree._cancelled(key)

        try:
            if kind == "analysis":
                if cancelled():
                    raise TreeError("stopped")
                response = self.analyze(job, cancelled)
                if self._halt.is_set():
                    raise TreeError("stopped")
                self._actor.call("tree_submit_analysis", submission(job, response))
            else:
                with self.lease(job) as acquired:
                    require(type(acquired) is bool, "unavailable")
                    if acquired and not cancelled():
                        result = self.execute(job, cancelled)
                        require(result is not None, "invalid_evidence")
                    else:
                        result = None
                # Release the site lease before publishing anything to analyzers.
                with self.tree._transaction() as ledger:
                    ledger.seal(key, result)
        except Exception as error:
            # No speculative retry after a crash, bad receipt, expired lease or failed release.
            self.errors.append((key, error.code if isinstance(error, TreeError) else type(error).__name__))
            self.tree._unknown(key, revoke=self._halt.is_set())
