def build_engine(model_path, device):
    from vllm import EngineArgs, LLMEngine

    return LLMEngine.from_engine_args(
        EngineArgs(
            model=str(model_path), max_model_len=4352, max_num_seqs=4, enable_prefix_caching=False, seed=42
        )
    )
