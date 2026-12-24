import csv
import math

from .common import cli, digest, driver_trace, load_pipeline, percentile, records, stamp
from .workloads import RETRIEVAL_CORPORA, retrieval_size


def scores(ranked, positive):
    def dcg(values):
        return sum(v / math.log2(i + 2) for i, v in enumerate(values[:10]))

    return (
        dcg([positive.get(k, 0) for k in ranked]) / dcg(sorted(positive.values(), reverse=True)),
        len(set(ranked[:100]) & positive.keys()) / len(positive),
    )


def dataset(root, n, q):
    rel = {}
    with (root / "qrels/train.tsv").open() as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for query, doc, score in reader:
            if int(score) > 0:
                rel.setdefault(query, {})[doc] = int(score)
    queries = {r["_id"]: r["text"] for r in records(root / "queries.jsonl") if r["_id"] in rel}
    queries = dict(list(queries.items())[:q])
    corpus = {r["_id"]: r.get("title", "") + " " + r["text"] for r in records(root / "corpus.jsonl")}
    ids = dict.fromkeys(d for key in queries for d in rel[key])
    if len(ids) > n or len(queries) != q or len(corpus) < n:
        raise ValueError("invalid BEIR slice")
    ids.update(dict.fromkeys(corpus))
    return {k: corpus[k] for k in list(ids)[:n]}, queries, {k: rel[k] for k in queries}


def run(args):
    """Qwen3-Embedding-0.6B and BEIR root containing scifact/ and fiqa/ with train qrels."""
    with driver_trace(args) as trace:
        with trace.stage("load"):
            from transformers import AutoModel, AutoTokenizer

            n, q = retrieval_size(args.stage)
            tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
            pipeline = load_pipeline(args, "embed_retrieval_pipeline")
            model = pipeline.prepare_model(AutoModel.from_pretrained(args.model, torch_dtype="auto"), args.device)

        elapsed = 0
        latencies = []
        results = {}
        hashes = []
        for name in RETRIEVAL_CORPORA:
            with trace.stage("load"):
                docs, queries, rel = dataset(args.data / name, n, q)
                hashes.append(digest([docs, queries, rel]))
                keys = list(docs)
                texts = list(docs.values())
            with trace.stage("forward"):
                start = stamp(args.device)
                index = pipeline.encode_corpus(model, tok, texts, args.device)
                elapsed += stamp(args.device) - start
            with trace.stage("eval"):
                values = []
                for k, text in queries.items():
                    start = stamp(args.device)
                    vector = pipeline.encode_query(model, tok, text, args.device)
                    ranked = [keys[i] for i in (vector @ index.T)[0].topk(100).indices.tolist()]
                    latencies.append((stamp(args.device) - start) * 1000)
                    values.append(scores(ranked, rel[k]))
                results[name] = {
                    "ndcg_at_10": sum(x for x, y in values) / q,
                    "recall_at_100": sum(y for x, y in values) / q,
                    "docs": len(index),
                    "queries": len(values),
                }
        return dict(
            inputs=digest(hashes),
            docs_per_s=len(RETRIEVAL_CORPORA) * n / elapsed,
            index_s=elapsed,
            query_p95_ms=percentile(latencies),
            **results,
        )


def main(argv=None):
    cli(run, argv)


if __name__ == "__main__":
    main()
