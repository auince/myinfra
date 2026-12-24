ENV_OVERRIDES = {}


def prepare_model(model, device):
    return model.to(device).eval()


def _embed(model, tokenizer, texts, device):
    import torch

    with torch.inference_mode():
        inputs = tokenizer(texts, padding=True, return_tensors="pt").to(device)
        return torch.nn.functional.normalize(model(**inputs).last_hidden_state[:, -1].float(), dim=-1)


def encode_corpus(model, tokenizer, texts, device):
    import torch

    return torch.cat([_embed(model, tokenizer, texts[i : i + 8], device) for i in range(0, len(texts), 8)])


def encode_query(model, tokenizer, text, device):
    prompt = "Instruct: Retrieve relevant documents for this query\nQuery: " + text
    return _embed(model, tokenizer, [prompt], device)
