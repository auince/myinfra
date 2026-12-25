"""Frozen work definitions shared by each driver and its controller-side judge."""

SFT_BATCH = 16
FOOD_BATCH = 128
FOOD_CLASSES = 101
FOOD_HELD_PER_CLASS = 2
SERVING_EXECUTION = dict(prefix_caching=False, concurrency=(1, 4), max_tokens=256,
                         temperature=0, seed=42, timing="sum of both closed-loop replays")
SERVING_TF_NUM_SEQS = 16
SERVING_TF_TOPK = 5
SERVING_TF_MAX_MEAN_KL = 0.01
SERVING_TF_MAX_MEAN_ABS_DIFF = 0.05
SERVING_TF_MAX_P99_ABS_DIFF = 0.25
SERVING_TF_MIN_BIDIR_TOPK = 0.99
SERVING_OUTPUT_TOKENS_REL_TOL = 0.03
RETRIEVAL_CORPORA = ("scifact", "fiqa")


def sft_size(stage):
    return 256 if stage == 1 else 1024


def images_per_class(stage):
    return 20 if stage == 1 else 100


def retrieval_size(stage):
    return (1024, 32) if stage == 1 else (4096, 128)


def serving_size(stage):
    return 128 if stage == 1 else 512
