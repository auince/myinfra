ENV_OVERRIDES = {}


def run_training(model, train_rows, device):
    import torch
    from PIL import Image
    from torchvision import transforms as T

    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    norm = [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    aug = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), *norm])

    def batches(rows, transform):
        for i in range(0, len(rows), 128):
            images, labels = [], []
            for p, label in rows[i : i + 128]:
                with Image.open(p) as img:
                    images.append(transform(img.convert("RGB")))
                labels.append(label)
            yield torch.stack(images).to(device), torch.tensor(labels, device=device)

    sizes = []
    train_loss = 0.0
    for x, y in batches(train_rows, aug):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        sizes.append(len(y))
        train_loss += loss.detach() * len(y)
    return {"model": model, "batches": sizes, "train_loss": train_loss.item() / len(train_rows)}
