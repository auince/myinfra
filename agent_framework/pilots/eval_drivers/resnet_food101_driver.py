import random

from .common import cli, digest, stamp


def samples(root, n):
    # Official Food-101 metadata excludes the test split. Also accept train/class/*.jpg.
    meta = root / "meta/train.txt"
    groups = {}
    if meta.exists():
        for line in meta.read_text().splitlines():
            groups.setdefault(line.split("/")[0], []).append(root / "images" / (line + ".jpg"))
    else:
        for path in (root / "train" if (root / "train").exists() else root).glob("*/*.jpg"):
            groups.setdefault(path.parent.name, []).append(path)
    train, val = [], []
    rng = random.Random(42)
    if len(groups) != 101:
        raise ValueError("expected 101 classes")
    for label, name in enumerate(sorted(groups)):
        paths = sorted(set(groups[name]))
        if len(paths) < n + 2:
            raise ValueError("insufficient JPEGs")
        rng.shuffle(paths)
        val.extend((str(p), label) for p in paths[:2])
        train.extend((str(p), label) for p in paths[2 : n + 2])
    rng.shuffle(train)
    return train, val


def run(args):
    """Local ResNet-18 ImageNet state dict and Food-101 root."""
    import torch
    from PIL import Image
    from torchvision import models
    from torchvision import transforms as T

    torch.manual_seed(42)
    train, val = samples(args.data, 20 if args.stage == 1 else 100)
    model = models.resnet18()
    model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Linear(model.fc.in_features, 101)
    model.to(args.device)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    norm = [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    aug = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), *norm])
    test = T.Compose([T.Resize(256), T.CenterCrop(224), *norm])

    def batches(rows, transform):
        for i in range(0, len(rows), 128):
            images, labels = [], []
            for p, label in rows[i : i + 128]:
                with Image.open(p) as img:
                    images.append(transform(img.convert("RGB")))
                labels.append(label)
            yield torch.stack(images).to(args.device), torch.tensor(labels, device=args.device)

    sizes = []
    start = stamp(args.device)
    train_loss = 0.0
    for x, y in batches(train, aug):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        sizes.append(len(y))
        train_loss += loss.detach() * len(y)
    model.eval()
    correct = loss_sum = 0
    with torch.no_grad():
        for x, y in batches(val, test):
            logits = model(x)
            correct += (logits.argmax(1) == y).sum().item()
            loss_sum += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
    elapsed = stamp(args.device) - start
    return {
        "inputs": digest([train, val]),
        "batches": sizes,
        "validation": len(val),
        "top1": correct / len(val),
        "loss": loss_sum / len(val),
        "train_loss": train_loss.item() / len(train),
        "elapsed_s": elapsed,
        "images_per_s": sum(sizes) / elapsed,
    }


def main(argv=None):
    cli(run, argv)


if __name__ == "__main__":
    main()
