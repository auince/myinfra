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
def observe_updates(model, capture):
    """Group model calls by actual optimizer updates in this arm's process."""
    from torch.optim.optimizer import register_optimizer_step_post_hook

    parameters = {id(p) for p in model.parameters() if p.requires_grad}
    with observe_forwards(model, capture) as pending:
        updates = []

        def record(optimizer, args, kwargs):
            if any(id(p) in parameters for group in optimizer.param_groups for p in group["params"]):
                updates.append(pending.copy())
                pending.clear()

        handle = register_optimizer_step_post_hook(record)
        try:
            yield updates
        finally:
            handle.remove()
        if pending:
            raise ValueError("uncommitted training inputs")
