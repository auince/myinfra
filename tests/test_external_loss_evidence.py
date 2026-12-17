"""Exercise observable external supervision without requiring a local GPU."""
import unittest
from types import SimpleNamespace

from agent_framework.pilots.eval_drivers.evidence import ExternalLossObserver
from agent_framework.pilots.eval_drivers.sft_lora_driver import capture_batch, verify_updates, update_fingerprints


class Tensor:
    requires_grad = True

    def __init__(self, contents=None):
        self.contents = contents or []
        self.hooks = []

    def detach(self):
        return self

    def clone(self):
        return Tensor([x.copy() for x in self.contents])

    def tolist(self):
        return self.contents

    def register_hook(self, hook):
        self.hooks.append(hook)

    def backward(self):
        for hook in self.hooks:
            hook(self)


class ExternalSupervisionTests(unittest.TestCase):
    def setUp(self):
        self.observer = ExternalLossObserver(
            lambda args, fields: list(capture_batch(args, fields, external=True)),
            lambda output: output.logits)
        self.expected = update_fingerprints([([1, 2], [-100, 2], 1), ([3, 4], [-100, 4], 1)], 2)

    def forward(self, first, labels=None):
        batch = self.observer.begin((), dict(input_ids=Tensor([[first, first+1]]), labels=labels))
        logits = Tensor()
        self.observer.end(None, (), SimpleNamespace(logits=logits))
        return batch, logits

    def objective(self, logits, labels):
        return self.observer.loss(lambda x, y: Tensor(), logits, labels)

    def test_matches_outputs_even_for_delayed_reverse_order(self):
        a, x = self.forward(1)
        b, y = self.forward(3)
        for t, last in ((y, 4), (x, 2)):
            labels = Tensor([[-100, last]])
            loss = self.objective(t, labels)
            labels.contents[0][1] = 0
            loss.backward()
            t.backward()
        update = self.observer.finish([a, b])
        self.assertEqual(verify_updates(self.expected, [update])["supervised_tokens"], 2)

    def test_relabeling_fails_even_with_backward(self):
        a, x = self.forward(1)
        b, _ = self.forward(3, Tensor([[-100, 4]]))
        self.objective(x, Tensor([[-100, 5]])).backward()
        x.backward()
        with self.assertRaisesRegex(ValueError, "labels differ"):
            verify_updates(self.expected, [self.observer.finish([a, b])])

    def test_unknown_reused_disconnected_and_missing_targets(self):
        a, x = self.forward(1)
        labels = Tensor([[-100, 2]])
        with self.assertRaises(ValueError):
            self.objective(Tensor(), labels)
        with self.assertRaises(ValueError):
            self.observer.finish([a])
        loss = self.objective(x, labels)
        with self.assertRaises(ValueError):
            self.objective(x, labels)
        with self.assertRaises(ValueError):
            self.observer.finish([a])
        loss.backward()
        with self.assertRaises(ValueError):
            self.observer.finish([a])
        x.backward()
        x.backward()
        with self.assertRaises(ValueError):
            self.observer.finish([a])

    def test_legacy_pipeline_still_requires_observed_labels(self):
        with self.assertRaisesRegex(ValueError, "observed_loss"):
            capture_batch((), dict(input_ids=Tensor([[1, 2]])))
