"""Bounded, best-effort public metadata from the workload's vLLM interpreter."""
import json
import os
from pathlib import Path
import subprocess

from agent_framework.director_chat import public_data


def _without_paths(value):
    if isinstance(value, str):
        return "[path]" if "/" in value or "\\" in value else value
    if isinstance(value, dict):
        return {k: _without_paths(v) for k, v in value.items() if "/" not in k and "\\" not in k}
    if isinstance(value, list):
        return [_without_paths(item) for item in value]
    return value


def vllm_schema(python_bin, source_root):
    probe = Path(__file__).with_name('vllm_schema_probe.py').read_text()
    env = {k: os.environ[k] for k in ('PATH', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(HOME='/nonexistent', PYTHONDONTWRITEBYTECODE='1', VLLM_NO_USAGE_STATS='1',
               HF_HUB_OFFLINE='1', VLLM_CONFIG_ROOT='/nonexistent', VLLM_CACHE_ROOT='/nonexistent')
    try:
        result = subprocess.run([str(python_bin), '-B', '-', str(source_root)], input=probe,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                env=env, timeout=30, check=True)
        line = result.stdout.splitlines()[-1]
        if len(line) > 200000:
            raise ValueError('oversized schema')
        data = json.loads(line)
        if not isinstance(data, dict) or data.get('status') != 'ok' or not isinstance(data.get('classes'), dict):
            raise ValueError('unavailable')
        data = _without_paths(public_data(data))
        fixed = {'model', 'max_model_len', 'enable_prefix_caching', 'seed'}
        engine = data['classes'].get('EngineArgs', {}).get('parameters', {})
        data['pipeline_accepted_keys'] = sorted(set(engine) - fixed)
        data['pipeline_fixed_keys'] = sorted(fixed)
        return data
    except (OSError, ValueError, IndexError, TypeError, subprocess.SubprocessError):
        return {'status': 'unavailable'}
