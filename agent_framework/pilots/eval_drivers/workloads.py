"""Frozen work definitions shared by each driver and its controller-side judge."""

SFT_BATCH = 16
FOOD_BATCH = 128
FOOD_CLASSES = 101
FOOD_HELD_PER_CLASS = 2
SERVING_EXECUTION = dict(prefix_caching=False, concurrency=(1, 4), max_tokens=256,
                         temperature=0, seed=42, timing="sum of both closed-loop replays")
RETRIEVAL_CORPORA = ("scifact", "fiqa")


def sft_size(stage):
    return 256 if stage == 1 else 1024


def images_per_class(stage):
    return 20 if stage == 1 else 100


def retrieval_size(stage):
    return (1024, 32) if stage == 1 else (4096, 128)


def serving_size(stage):
    return 128 if stage == 1 else 512
