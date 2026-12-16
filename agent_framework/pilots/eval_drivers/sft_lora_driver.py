import functools
import operator

from .common import cli, digest, records, stamp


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
        key = digest(r["messages"])
        if key in seen:
            continue
        seen.add(key)
        entry = encode(tok, r["messages"])
        size = len(entry[0])
        if 256 <= size <= 4096 and entry[2]:
            i = 0 if size < 1024 else 1 if size < 2048 else 2
            if len(buckets[i]) < limits[i]:
                buckets[i].append(entry)
        if sum(map(len, buckets)) == n:
            return functools.reduce(operator.iadd, buckets, [])
    raise ValueError("insufficient unique UltraChat conversations by length")


def run(args):
    """Qwen3-1.7B-Base directory and UltraChat messages JSONL. Global batch 16."""
    import random
    import tempfile

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(42)
    n = 256 if args.stage == 1 else 1024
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
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

    def forward(row):
        ids, labels, _ = row
        return model(
            input_ids=torch.tensor([ids], device=args.device),
            labels=torch.tensor([labels], device=args.device),
            use_cache=False,
        )

    losses, grads = [], []
    tokens = sum(x[2] for x in train)
    model.train()
    start = stamp(args.device)
    for i in range(0, n, 16):
        batch = train[i : i + 16]
        denom = sum(x[2] for x in batch)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for row in batch:
            loss = forward(row).loss * (row[2] / denom)
            loss.backward()
            total += loss.detach()
        grads.append(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        losses.append(total.item())
    elapsed = stamp(args.device) - start
    model.eval()
    with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
        nll = sum(forward(x).loss.item() * x[2] for x in held) / sum(x[2] for x in held)
        logits = forward(held[0]).logits[:, -1].clone()
        model.save_pretrained(tmp)
        del opt, model
        model = PeftModel.from_pretrained(base(), tmp).eval()
        reload_ok = torch.allclose(logits, forward(held[0]).logits[:, -1], atol=1e-4, rtol=1e-4)
    return {
        "inputs": digest(rows),
        "conversations": n,
        "held_out": len(held),
        "steps": len(losses),
        "loss": losses,
        "grad_norm": grads,
        "held_out_nll": nll,
        "reload_ok": reload_ok,
        "input_tokens": sum(len(x[0]) for x in train),
        "padding_tokens": 0,
        "supervised_tokens": tokens,
        "elapsed_s": elapsed,
        "supervised_tokens_per_s": tokens / elapsed,
    }


def main(argv=None):
    cli(run, argv)


if __name__ == "__main__":
    main()
