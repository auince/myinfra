"""Controller-owned observers for mutable training loops.

The observer snapshots tensors on their existing device. CPU conversion, content
checks and hashing run after the timing window. A hook that is never reached
leaves missing evidence, not a default count taken from the input manifest.
"""

from contextlib import contextmanager


@contextmanager
def observe_forwards(model, capture):
    batches = []

    def record(module, args, kwargs):
        batches.append(capture(args, kwargs))

    handle = model.register_forward_pre_hook(record, with_kwargs=True)
    try:
        yield batches
    finally:
        handle.remove()


@contextmanager
def observe_updates(model, capture, *, finalize=None):
    """Group model calls by actual optimizer updates in this arm's process."""
    from torch.optim.optimizer import register_optimizer_step_post_hook

    parameters = {id(p) for p in model.parameters() if p.requires_grad}
    with observe_forwards(model, capture) as pending:
        updates = []

        def record(optimizer, args, kwargs):
            if any(id(p) in parameters for group in optimizer.param_groups for p in group["params"]):
                updates.append(finalize(pending) if finalize is not None else pending.copy())
                pending.clear()

        handle = register_optimizer_step_post_hook(record)
        try:
            yield updates
        finally:
            handle.remove()
        if pending:
            raise ValueError("uncommitted training inputs")

class ExternalLossObserver:
    """Associate supervised targets with their exact forward and backward, before each step.

    No label is inferred from the dataset or from the magnitude of a gradient.
    Only the small target snapshot survives the invocation. The caller provides
    the model-specific input capture and output selection functions.
    """

    def __init__(self, capture, select_output):
        self.capture = capture
        self.select_output = select_output
        self.stack = []
        self.bindings = {}
        self.backwards = []

    def begin(self, args, kwargs):
        batch = self.capture(args, kwargs)
        self.stack.append(batch)
        return batch

    def end(self, module, args, result):
        import weakref

        batch = self.stack.pop()
        if batch[1] is not None:
            return
        output = self.select_output(result)
        if output is None or not output.requires_grad or id(output) in self.bindings:
            raise ValueError("expected unique differentiable model output")
        self.bindings[id(output)] = (weakref.ref(output), batch, [])

    def loss(self, function, output, targets, *args, **kwargs):
        entry = self.bindings.get(id(output))
        if entry is None or entry[0]() is not output or entry[1][1] is not None:
            raise ValueError("loss must consume a fresh observed model output")
        _, batch, events = self.bindings.pop(id(output))
        self.backwards.append(events)
        batch[1] = targets.detach().clone()
        loss = function(output, targets, *args, **kwargs)
        if loss is output or not loss.requires_grad:
            raise ValueError("expected differentiable loss")
        loss.register_hook(lambda grad: events.append("loss"))
        output.register_hook(lambda grad: events.append("output"))
        return loss

    def finish(self, pending):
        if self.stack or self.bindings or any(batch[1] is None for batch in pending):
            raise ValueError("missing observed supervision for optimizer update")
        for events in self.backwards:
            if events != ["loss", "output"]:
                raise ValueError("external loss must backpropagate exactly once before update")
        self.backwards.clear()
        return [tuple(batch) for batch in pending]
