"""Rolling admission uses sealed counts, not failed-request retries or a new seed."""

import unittest

from test_kernel_pacing import sample

from agent_framework.pilots.kernel_loop import admission, pacing, topup

BUDGET = {"remaining": 48, "width": 16, "reserve": 8, "devices": 2}
OPENING = pacing.window(**BUDGET)["queue"]


def offer(**changes):
    params = dict(**BUDGET, opening=OPENING, assigned=8, completed=6, hardware=sample(0, 0), policy_version=2)
    return admission.window(**(params | changes))


class AdmissionTest(unittest.TestCase):
    def test_starved_devices_do_not_have_to_wait_for_the_last_planners(self):
        self.assertEqual(OPENING, {"target": 8, "width": 6, "reserve": 2, "devices": 2})
        # Six losses before device handoff. Two planners are still running.
        plan = offer()
        self.assertEqual((plan["slots"], plan["reason"]), (2, "preflight_bridge"))
        self.assertEqual(plan["queue"], {"target": 2, "width": 2, "reserve": 0, "devices": 2})
        self.assertEqual(offer(queued=1)["slots"], 1)
        self.assertEqual(offer(queued=2)["slots"], 0)
        self.assertEqual(offer(hardware=sample(0, 95))["slots"], 1)
        # Same shortage, but five out of six planners are still running.
        self.assertEqual(offer(completed=3)["slots"], 1)
        self.assertEqual(offer(completed=2)["slots"], 0)

    def test_no_credit_from_preflight_loss_or_repeated_device_errors(self):
        self.assertEqual(offer(assigned=10, completed=8)["slots"], 0)
        self.assertEqual(offer(assigned=10, completed=9, valid=1, device_results=1)["slots"], 1)
        self.assertEqual(offer(device_results=3)["slots"], 0)
        self.assertEqual(offer(device_results=3, valid=1)["slots"], 1)
        self.assertEqual(offer(device_results=3, valid=1, queued=2)["slots"], 0)

    def test_partial_opening_cannot_spend_the_unused_slots_as_receipts(self):
        # Six of eight proposed slots were approved. A four-job queue needs
        # no speculative bridge, so only fresh receipts may add new work.
        self.assertEqual(offer(approved=6, assigned=6, completed=2, queued=4)["slots"], 0)
        for assigned in (6, 7, 8):
            spent = assigned - 6
            state = {"approved": 6, "assigned": assigned, "completed": assigned - 4, "queued": 4}
            self.assertEqual(offer(**state, device_results=spent, valid=spent)["slots"], 0)
            self.assertEqual(offer(**state, device_results=spent + 1, valid=spent + 1)["slots"], 1)

    def test_version_one_still_requires_a_full_opening(self):
        state = {"queue": OPENING, "lookahead": 4, "remaining": 48}
        orders = {"d1-1": {"count": 6}}
        self.assertIsNone(topup.rolling(state, orders, [], 1, approved=6))
        state["admission"] = {"version": 1, "opening": OPENING}
        self.assertIsNone(topup.rolling(state, orders, [], 1, approved=6))
        state["admission"]["version"] = 2
        for count in (None, True, 0, 7, 6.0):
            with self.subTest(count=count), self.assertRaises(ValueError):
                topup.rolling(state, orders, [], 1, approved=count)

    def test_only_fresh_capacity_can_justify_speculation(self):
        for hw in (None, {}, sample(0, 0, samples=2), sample(0, 0, used=9800), sample(99, 99)):
            with self.subTest(hardware=hw):
                self.assertEqual(offer(hardware=hw)["slots"], 0)
                # A receipt, unlike speculation, can still replace a spent slot.
                self.assertEqual(offer(hardware=hw, valid=1, device_results=1)["slots"], 1)

    def test_low_water_anticipates_the_next_round_but_never_reseeds(self):
        # The live sample's light band would have opened twelve slots.
        # Under normal coverage only the one strong verdict unlocks work.
        self.assertEqual(pacing.window(**BUDGET, hardware=sample(0, 0))["slots"], 12)
        counts = {"valid": 1, "device_results": 1, "completed": 4}
        self.assertEqual(offer(**counts, queued=4)["slots"], 1)
        low = offer(**counts, queued=3)
        self.assertEqual((low["slots"], low["reason"]), (2, "low_water"))
        self.assertEqual(offer(**counts, queued=0)["slots"], 2)
        self.assertEqual(offer(**counts, assigned=11, queued=3)["slots"], 0)
        self.assertEqual(offer(**counts, assigned=11, queued=5)["slots"], 0)

    def test_exhaustion_defers_to_next_epoch_without_an_empty_loop(self):
        self.assertEqual(offer(completed=8, valid=8, device_results=8)["slots"], 0)
        self.assertEqual(offer(completed=0, queued=4)["slots"], 0)
        full = offer(assigned=24, completed=23, device_results=23, valid=23)
        self.assertEqual((full["slots"], full["held"]), (0, 24))
        for budget in (1, 2, 3, 4, 5, 6, 7, 8):
            settings = dict(BUDGET, remaining=budget)
            initial = pacing.window(**settings)
            self.assertEqual(admission.window(opening=initial["queue"], **settings), initial)
        settings = {"remaining": 600, "width": 125, "reserve": 75, "devices": 30}
        opening = pacing.window(**settings)["queue"]
        for issued in (199, 200):
            plan = admission.window(
                **settings,
                opening=opening,
                assigned=issued,
                completed=198,
                valid=198,
                device_results=198,
            )
            self.assertEqual(plan["slots"], 200 - issued)

    def test_invalid_opening_or_counts_are_rejected(self):
        for changes in ({"devices": 1}, {"target": 5}, {"width": True}, {"extra": 0}):
            with self.assertRaises(ValueError):
                offer(opening=OPENING | changes)
        for changes in ({"assigned": 7}, {"valid": 1}, {"queued": 3}, {"completed": True}):
            with self.assertRaises(ValueError):
                offer(**changes)
