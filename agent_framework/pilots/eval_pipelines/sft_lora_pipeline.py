ENV_OVERRIDES = {}


def run_training(model, train_rows, device, *, observed_loss=None):
    """For external objectives call observed_loss(loss_fn, output.logits, labels)."""
    import torch

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

    def forward(row):
        ids, labels, _ = row
        return model(
            input_ids=torch.tensor([ids], device=device),
            labels=torch.tensor([labels], device=device),
            use_cache=False,
        )

    losses, grads = [], []
    model.train()
    for i in range(0, len(train_rows), 16):
        batch = train_rows[i : i + 16]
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
    return {"model": model, "loss": losses, "grad_norm": grads}
