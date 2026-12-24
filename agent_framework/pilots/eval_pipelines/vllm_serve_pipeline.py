ENV_OVERRIDES = {}


def engine_options(model_path, device):
    """Return engine tuning parameters. Workload semantics belong to the driver."""
    return {"max_num_seqs": 4}
