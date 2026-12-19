import json
import sys
from types import SimpleNamespace

from agent_framework.pilots.adapters.open_eval import Serving
from agent_framework.pilots.vllm_schema import vllm_schema


def test_schema_from_target_python_and_sanitization(tmp_path):
    package = tmp_path / 'vllm'
    package.mkdir()
    (package / '__init__.py').write_text('''\
__version__ = "0.10.1"
class EngineArgs:
    def __init__(self, model=None, max_num_seqs: int=4, seed=0, cache_dir="/private/location", model_name="private/model", api_key="secret"):
        pass
class AsyncEngineArgs(EngineArgs): pass
class LLM:
    def __init__(self, dtype: str="auto", **kwargs): pass
''')
    schema = vllm_schema(sys.executable, tmp_path)
    assert schema['status'] == 'ok'
    assert schema['version'] == '0.10.1'
    engine = schema['classes']['EngineArgs']['parameters']
    assert engine['max_num_seqs']['default'] == 4
    assert 'max_num_seqs' in schema['pipeline_accepted_keys']
    assert 'model' not in schema['pipeline_accepted_keys']
    assert 'api_key' not in engine
    assert '/private/location' not in json.dumps(schema)
    assert 'private/model' not in json.dumps(schema)
    assert 'secret' not in json.dumps(schema)
    assert len(json.dumps(schema)) < 200000


def test_missing_python_falls_back(tmp_path):
    assert vllm_schema(str(tmp_path / 'absent-python'), tmp_path) == {'status': 'unavailable'}


def test_missing_vllm_offline(tmp_path):
    package = tmp_path / 'vllm.py'
    package.write_text('raise ImportError("offline")')
    assert vllm_schema(sys.executable, tmp_path) == {'status': 'unavailable'}


def test_adapter_exposes_schema(monkeypatch, tmp_path):
    from agent_framework.pilots import vllm_schema as module
    monkeypatch.setattr(module, 'vllm_schema', lambda python, root: {'status': 'ok'})
    spec = SimpleNamespace(data=tmp_path, model=tmp_path, python_bin=sys.executable, source_root=tmp_path)
    assert Serving().snapshot_inputs(spec)['vllm_schema'] == {'status': 'ok'}


def test_schema_size_guard(monkeypatch, tmp_path):
    from agent_framework.pilots import vllm_schema as module
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout='x' * 200001))
    assert vllm_schema(sys.executable, tmp_path) == {'status': 'unavailable'}


def test_schema_reaches_snapshot_director_and_optimizer(monkeypatch, tmp_path):
    from agent_framework.pilots import unified_loop
    from agent_framework.pilots.adapters.open_eval import ServingWorkload
    from agent_framework.pilots import vllm_schema as module
    source = tmp_path / 'repo'
    package = source / 'vllm'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('value = 1\n')
    schema = {'status': 'ok', 'version': '1.0'}
    monkeypatch.setattr(module, 'vllm_schema', lambda *args: schema)
    seen = {}
    def snapshot(*args, **kwargs):
        seen['snapshot'] = kwargs['workload']['vllm_schema']
        return {}
    def complete(config, prompt, path, *args, **kwargs):
        context = json.loads(prompt.splitlines()[-1])
        if path.name.startswith('director_'):
            seen['director'] = context['workload']['vllm_schema']
            return json.dumps(dict(action='branch', parent_id='base', reason='test', branches=[
                dict(focus='source', hypothesis='test', instructions='test')]))
        seen['optimizer'] = context['workload']['vllm_schema']
        return json.dumps(dict(action='skip', reason='no edit'))
    monkeypatch.setattr(unified_loop, 'complete_with_retry', complete)
    spec = ServingWorkload(source, source, source, devices=())
    unified_loop.run_unified_loop(spec, tmp_path / 'work', tmp_path, adapter=Serving(), task_id='test',
                                 targets=('vllm/__init__.py',), max_rounds=1, branches_per_wave=1,
                                 snapshot_fn=snapshot)
    assert seen == dict(snapshot=schema, director=schema, optimizer=schema)
