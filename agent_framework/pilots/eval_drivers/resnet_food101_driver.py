import random

from .common import cli, digest, driver_trace, load_pipeline, stamp, training_stages
from .evidence import observe_forwards
from .workloads import FOOD_BATCH, FOOD_CLASSES, FOOD_HELD_PER_CLASS, images_per_class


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
    if len(groups) != FOOD_CLASSES:
        raise ValueError("expected 101 classes")
    for label, name in enumerate(sorted(groups)):
        paths = sorted(set(groups[name]))
        if len(paths) < n + FOOD_HELD_PER_CLASS:
            raise ValueError("insufficient JPEGs")
        rng.shuffle(paths)
        val.extend((str(p), label) for p in paths[:FOOD_HELD_PER_CLASS])
        train.extend((str(p), label) for p in paths[FOOD_HELD_PER_CLASS : n + FOOD_HELD_PER_CLASS])
    rng.shuffle(train)
    return train, val


def run(args):
    """Local ResNet-18 ImageNet state dict and Food-101 root."""
    with driver_trace(args) as trace:
        with trace.stage("load"):
            import torch
            from PIL import Image
            from torchvision import models
            from torchvision import transforms as T

            torch.manual_seed(42)
            train, val = samples(args.data, images_per_class(args.stage))
            model = models.resnet18()
            model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
            model.fc = torch.nn.Linear(model.fc.in_features, FOOD_CLASSES)
            model.to(args.device)
            pipeline = load_pipeline(args, "resnet_food101_pipeline")
            norm = [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
            test = T.Compose([T.Resize(256), T.CenterCrop(224), *norm])

        def batches(rows, transform):
            for i in range(0, len(rows), FOOD_BATCH):
                images, labels = [], []
                for p, label in rows[i : i + FOOD_BATCH]:
                    with Image.open(p) as img:
                        images.append(transform(img.convert("RGB")))
                    labels.append(label)
                yield torch.stack(images).to(args.device), torch.tensor(labels, device=args.device)

        fc_before = model.fc.weight.detach().clone()
        expected = [min(FOOD_BATCH, len(train) - i) for i in range(0, len(train), FOOD_BATCH)]
        inputs = digest([train, val])
        with training_stages(model, trace):
            start = stamp(args.device)
            with observe_forwards(model, lambda args, kwargs: len(args[0] if args else kwargs["x"])) as sizes:
                result = pipeline.run_training(model, train, args.device)
        with trace.stage("eval"):
            model = result["model"]
            if not torch.any(model.fc.weight != fc_before):
                raise ValueError("weights_not_updated")
            if sizes != expected or sizes != result["batches"]:
                raise ValueError("incomplete training batches")
            model.eval()
            correct = loss_sum = 0
            with torch.no_grad():
                for x, y in batches(val, test):
                    logits = model(x)
                    correct += (logits.argmax(1) == y).sum().item()
                    loss_sum += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
        elapsed = stamp(args.device) - start
        return {
            "inputs": inputs,
            "batches": sizes,
            "validation": len(val),
            "top1": correct / len(val),
            "loss": loss_sum / len(val),
            "train_loss": result["train_loss"],
            "elapsed_s": elapsed,
            "images_per_s": sum(sizes) / elapsed,
        }


def main(argv=None):
    cli(run, argv)


if __name__ == "__main__":
    main()
