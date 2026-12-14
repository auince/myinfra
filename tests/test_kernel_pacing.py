"""Offline planning with scripted telemetry and replayed outcomes."""

import json
import unittest

from agent_framework.pilots.kernel_loop import pacing, roles, topup


def sample(*load, used=1000, samples=5, missed=0):
    def metric(value):
        return {"avg": value, "now": value, "p90": value}

    return {
        "ready": True,
        "interval_s": 1,
        "window_s": 60,
        "sites": [
            {
                "site": i,
                "state": "ready",
                "age_s": 0,
                "samples": samples,
                "missed": missed,
                "gpu_pct": metric(gpu),
                "used_mib": metric(used),
                "total_mib": 10000,
                "idle_pct": 100 if not gpu else 0,
                "busy_pct": 100 if gpu >= 90 else 0,
                "mem_active_pct": None,
                "power_w": None,
                "temp_c": None,
                "sm_mhz": None,
            }
            for i, gpu in enumerate(load)
        ],
    }


def ceiling(**changes):
    settings = {"width": 16, "reserve": 8, "devices": 2, "remaining": 48}
    return pacing.window(**(settings | changes))


class PacingTest(unittest.TestCase):
    def test_sensor_limits_apply_only_to_planning(self):
        for hw, label, slots in (
            (sample(10, 20), "light", 12),
            (sample(10, 98), "normal", 8),
            (sample(91, 92), "busy", 6),
            (sample(10, 15, used=9800), "memory_pressure", 4),
        ):
            plan = ceiling(hardware=hw)
            self.assertEqual((plan["hardware_state"], plan["slots"]), (label, slots))
            self.assertEqual(plan["held"], 24)
            self.assertEqual(plan["queue"]["devices"], 2)

    def test_unknown_data_never_implies_idle(self):
        stale = sample(0, 0)
        stale["sites"][0]["age_s"] = 30
        for hw in (
            None,
            {},
            stale,
            sample(0),
            sample(0, 0, samples=2),
            sample(0, 0, missed=15),
            sample(0, float("nan")),
        ):
            self.assertEqual(ceiling(hardware=hw), ceiling())
        self.assertEqual(ceiling()["hardware_state"], "unknown")

    def test_invalid_and_unmeasured_results_do_not_unlock_refills(self):
        for results, valid in ((0, 0), (3, 0), (3, 1)):
            plan = ceiling(assigned=8, completed=5, queued=3, device_results=results, valid=valid)
            self.assertEqual(plan["reason"], "insufficient_feedback")
            self.assertEqual(plan["slots"], 0)
        one = ceiling(assigned=8, completed=5, queued=3, device_results=2, valid=1)
        self.assertEqual(one["slots"], 1)
        # A further preflight rejection is no new credit.
        again = ceiling(assigned=9, completed=6, queued=3, device_results=2, valid=1)
        self.assertEqual(again["reason"], "await_feedback")
        self.assertEqual(again["slots"], 0)

    def test_congestion_and_drain_need_no_more_consultations(self):
        working = {"assigned": 8, "completed": 2, "device_results": 2, "valid": 2}
        self.assertEqual(ceiling(**working, queued=6)["reason"], "queue_covered")
        self.assertEqual(ceiling(**working, queued=0)["slots"], 0)
        self.assertEqual(ceiling(**working, queued=4, reserve=0)["slots"], 0)
        self.assertEqual(ceiling(**working, queued=4)["slots"], 2)
        self.assertEqual(ceiling(assigned=8, completed=8, valid=8, device_results=8)["slots"], 0)

    def test_exhaustion_and_tiny_tails_always_make_progress(self):
        for width, reserve in ((1, 0), (2, 1), (16, 8), (1, 199), (200, 0)):
            for devices in (1, 2, 8):
                for budget in range(53):
                    plan = ceiling(width=width, reserve=reserve, devices=devices, remaining=budget)
                    q = plan["queue"]
                    self.assertEqual(q["target"], plan["slots"])
                    self.assertEqual(q["target"], q["width"] + q["reserve"])
                    self.assertLessEqual(q["reserve"], reserve)
                    self.assertLessEqual(q["width"], width)
                    self.assertLessEqual(plan["slots"], budget - plan["held"])
                    self.assertEqual(q["width"] > 0, budget > 0)
                    if budget > devices * 2:
                        self.assertGreaterEqual(plan["held"], budget // 2)
        self.assertEqual(ceiling(remaining=1)["slots"], 1)
        self.assertEqual(ceiling(remaining=0)["slots"], 0)
        self.assertEqual(ceiling(remaining=10000, devices=100)["wave_limit"], 200)

    def test_reject_contradictory_counts(self):
        for changes in (
            {"width": 0},
            {"width": 200},
            {"devices": 0},
            {"assigned": 49},
            {"valid": True},
            {"valid": 1},
            {"completed": 1},
            {"device_results": 1},
            {"queued": -1},
            {"assigned": 4, "queued": 3, "completed": 2},
        ):
            with self.assertRaises(ValueError):
                ceiling(**changes)

    def test_rolling_respects_existing_role_bounds_and_leaves_new_parent_budget(self):
        first = ceiling()
        state = {
            "round": 1,
            "slots": first["slots"],
            "queue": first["queue"],
            "remaining": 48,
            "profile": {},
            "nodes": [{"node_id": "root", "status": "BASELINE"}],
            "no_gain_streak": 0,
            "lookahead": 16,
        }
        approvals = {}
        results = []

        def approve(snapshot, number):
            decision = {
                "action": "brainstorm",
                "parents": ["root"],
                "instructions": f"group {number}",
                "reason": "test",
                "count": snapshot["slots"],
            }
            key = f"d1-{number}"
            (approvals[key],) = roles.parse_batch(json.dumps(decision), snapshot)
            results.extend(
                {"decision_id": key, "status": "REJECT"} for _ in range(decision["count"])
            )

        approve(state, 0)
        number = 1
        for count in range(1, 49):
            assigned = len(results)
            if count >= assigned:
                break
            plan = ceiling(
                assigned=assigned,
                completed=count,
                queued=assigned - count,
                device_results=count,
                valid=count,
            )
            extra = topup.rolling(state, approvals, results[:count], number)
            if extra and extra["slots"] <= plan["slots"]:
                approve(extra, number)
                number += 1
        self.assertGreater(number, 1)
        self.assertEqual(len(results), first["wave_limit"])
        self.assertEqual(48 - len(results), 24)
