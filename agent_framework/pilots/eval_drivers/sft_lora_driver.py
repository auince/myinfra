import functools
import operator
import inspect

from .common import cli, digest, driver_trace, load_pipeline, records, stamp, training_stages
from .evidence import ExternalLossObserver, observe_updates
from .workloads import SFT_BATCH, sft_size


def encode(tokenizer, messages):
    ids, labels = [], []
    for msg in messages:
        header = tokenizer.encode("<|im_start|>" + msg["role"] + "\n", add_special_tokens=False)
        body = tokenizer.encode(msg["content"] + "<|im_end|>\n", add_special_tokens=False)
        ids.extend(header + body)
        labels.extend([-100] * len(header) + (body if msg["role"] == "assistant" else [-100] * len(body)))
    return ids, labels, sum(x != -100 for x in labels)


def sample(args, tok, n):
    buckets = [[], [], []]
    limits = [n // 2, 3 * n // 8, n // 8]
    seen = set()
    for r in records(args.data):
        entry = encode(tok, r["messages"])
        key = digest(entry[0])
        if key in seen:
            continue
        seen.add(key)
        size = len(entry[0])
        if 256 <= size <= 4096 and entry[2]:
            i = 0 if size < 1024 else 1 if size < 2048 else 2
            if len(buckets[i]) < limits[i]:
                buckets[i].append(entry)
        if sum(map(len, buckets)) == n:
            return functools.reduce(operator.iadd, buckets, [])
    raise ValueError("insufficient unique UltraChat conversations by length")


def capture_batch(args, kwargs, *, external=False):
    ids = kwargs.get("input_ids", args[0] if args else None)
    labels, mask = kwargs.get("labels"), kwargs.get("attention_mask")
    if ids is None or (labels is None and not external):
        raise ValueError("pass labels to the model or use the observed_loss callback")
    return tuple(t.detach().clone() if t is not None else None for t in (ids, labels, mask))


def update_fingerprints(train, batch_size):
    # Batching and padding may change within one update, membership may not.
    return [sorted(digest(row[:2]) for row in train[i:i + batch_size])
            for i in range(0, len(train), batch_size)]


def verify_updates(expected, updates):
    if len(updates) != len(expected):
        raise ValueError("optimizer update count mismatch")
    supervised = active = padding = sequences = 0
    for required, observed in zip(expected, updates, strict=True):
        actual = []
        for tokens, labels, mask in observed:
            rows, targets = tokens.tolist(), labels.tolist()
            masks = mask.tolist() if mask is not None else [None] * len(rows)
            for ids, y, m in zip(rows, targets, masks, strict=True):
                if len(ids) != len(y):
                    raise ValueError("invalid target shape")
                if m is not None:
                    if len(m) != len(ids) or not all(v in (0, 1) for v in m):
                        raise ValueError("invalid sequence mask")
                    kept = [i for i, keep in enumerate(m) if keep]
                    if (not kept or kept[-1] - kept[0] + 1 != len(kept)
                            or any(t != -100 for t, keep in zip(y, m) if not keep)):
                        raise ValueError("invalid padding or sequence boundaries")
                    padding += len(ids) - len(kept)
                    ids, y = [ids[i] for i in kept], [y[i] for i in kept]
                actual.append(digest([ids, y]))
                active += len(ids)
                supervised += sum(t != -100 for t in y)
                sequences += 1
        if sorted(actual) != required:
            raise ValueError("model inputs or labels differ from the frozen update")
    return dict(verified_sequences=sequences, verified_updates=len(updates),
                input_tokens=active, supervised_tokens=supervised, padding_tokens=padding)


def run(args):
    """Qwen3-1.7B-Base directory and UltraChat messages JSONL. Global batch 16."""
    with driver_trace(args, ("load", "forward", "backward", "optim", "verify", "eval")) as trace:
        with trace.stage("load"):
            import random
            import tempfile

            import torch
            from peft import LoraConfig, PeftModel, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer

            torch.manual_seed(42)
            n = sft_size(args.stage)
            tok = AutoTokenizer.from_pretrained(args.model)
            rows = sample(args, tok, n + n // 4)
            # Each bucket has a multiple of five entries. Reserve every fifth
            # conversation before shuffling so confirmation extends both splits.
            train = [x for i, x in enumerate(rows) if i % 5]
            held = rows[::5]
            random.Random(43).shuffle(train)

            def base():
                return AutoModelForCausalLM.from_pretrained(
                    args.model, torch_dtype=torch.bfloat16 if args.device != "cpu" else torch.float32
                ).to(args.device)

            model = get_peft_model(
                base(), LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
            )
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            pipeline = load_pipeline(args, "sft_lora_pipeline")

        def forward(row):
            ids, labels, _ = row
            return model(
                input_ids=torch.tensor([ids], device=args.device),
                labels=torch.tensor([labels], device=args.device),
                use_cache=False,
            )

        expected = update_fingerprints(train, SFT_BATCH)
        inputs = digest([expected, held])
        options = {}
        capture, finalize, handle = capture_batch, None, None
        if "observed_loss" in inspect.signature(pipeline.run_training).parameters:
            observer = ExternalLossObserver(
                lambda args, kwargs: list(capture_batch(args, kwargs, external=True)),
                lambda output: output.logits,
            )
            options["observed_loss"] = observer.loss
            capture, finalize = observer.begin, observer.finish
            handle = model.register_forward_hook(observer.end)
        try:
            with (observe_updates(model, capture, finalize=finalize) as updates,
                  training_stages(model, trace)):
                start = stamp(args.device)
                result = pipeline.run_training(model, train, args.device, **options)
                elapsed = stamp(args.device) - start
        finally:
            if handle is not None:
                handle.remove()
        with trace.stage("verify"):
            evidence = verify_updates(expected, updates)
        del updates
        model = result.pop("model")
        losses, grads = result["loss"], result["grad_norm"]
        with trace.stage("eval"):
            model.eval()
            with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
                nll = sum(forward(x).loss.item() * x[2] for x in held) / sum(x[2] for x in held)
                logits = forward(held[0]).logits[:, -1].clone()
                model.save_pretrained(tmp)
                del model
                model = PeftModel.from_pretrained(base(), tmp).eval()
                reload_ok = torch.allclose(logits, forward(held[0]).logits[:, -1], atol=1e-4, rtol=1e-4)
        return {
            "inputs": inputs,
            "conversations": n,
            "held_out": len(held),
            "steps": len(losses),
            "loss": losses,
            "grad_norm": grads,
            "held_out_nll": nll,
            "reload_ok": reload_ok,
            **evidence,
            "elapsed_s": elapsed,
            "supervised_tokens_per_s": evidence["supervised_tokens"] / elapsed,
        }


def main(argv=None):
    cli(run, argv)


if __name__ == "__main__":
    main()
