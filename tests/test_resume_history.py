import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from agent_framework import studio_data, director_chat
from agent_framework import multi_task_scheduler as scheduler_module
from agent_framework.node_naming import NodeIdAllocator
from agent_framework.pilots import unified_loop
from agent_framework.pilots.resume_state import validate_resume
from agent_framework.task_registry import GenericWorkloadSpec
from agent_framework.multi_task_scheduler import MultiTaskScheduler


def digest_tree(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file() and not p.is_symlink()}


def fixture(tmp_path, failures=False):
    repo = tmp_path / 'repo'
    (repo / 'pkg').mkdir(parents=True)
    (repo / 'pkg/__init__.py').write_text('value = 1\n')
    prev = tmp_path / 'old' / 'task'
    prev.mkdir(parents=True)
    alloc = NodeIdAllocator('task')
    rows = []
    for i in range(1, 4):
        node, = alloc.allocate(['base'])
        rows.append(dict(task_id='task', node_id=node, parent_id='base', parent_ids=['base'],
                         wave=i, round=i, layer='L1', director_reason='test',
                         status='INVALID' if failures or i != 1 else 'PASS',
                         promoted=not failures and i == 1, speedup=1.2 if i == 1 else 0.0,
                         gpu_attempted=not failures, reasons=['provider_failed'] if failures else [],
                         stage1_screen=None, stage2_realistic=None))
    alloc.write_lineage(prev / 'lineage.json')
    (prev / 'journal.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows) + '{broken')
    (prev / 'monitor.json').write_text(json.dumps({'task_id': 'task'}))
    if not failures:
        (prev / 'A1/overlay/pkg').mkdir(parents=True)
        (prev / 'A1/overlay/pkg/__init__.py').write_text('value = 2\n')
        (prev / 'A1/verdict.json').write_text('{}')
    (prev / 'A2').mkdir()
    (prev / 'A2/verdict.json').write_text('{}')
    (prev / 'A2/large.bin').write_bytes(b'ignored')
    (prev / 'api-traces/director_0007').mkdir(parents=True)
    (prev / 'api-traces/round_09').mkdir()
    (prev / 'api-traces/director_0007/request.json').write_text('{}')
    (prev / 'director_events.jsonl').write_text('{"event":"old"}\n')
    director_chat.append_message(prev, 'user', 'try the earlier suggestion')
    (prev / 'api-traces' / 'linked').symlink_to(prev / 'A2', target_is_directory=True)
    return GenericWorkloadSpec(repo, 'pkg'), prev


def test_resume_history_and_round_budget(tmp_path):
    spec, prev = fixture(tmp_path)
    before = digest_tree(prev)
    contexts = []
    def complete(config, prompt, path, *args, **kwargs):
        context = json.loads(prompt.splitlines()[-1])
        if path.name.startswith('director_'):
            contexts.append(context)
            path.mkdir()
            return json.dumps(dict(action='branch', parent_id='base', reason='next', branches=[
                dict(focus='source', hypothesis='test', instructions='test')]))
        return json.dumps(dict(action='skip', reason='no edit'))
    with patch.object(unified_loop, 'complete_with_retry', complete):
        result = unified_loop.run_unified_loop(spec, tmp_path / 'new', tmp_path, task_id='task',
                    resume_from=prev, max_rounds=2, branches_per_wave=1,
                    max_stagnant_waves=100, snapshot_fn=lambda *a, **kw: {})
    assert result['rounds_run'] == 5
    assert [r['node_id'] for r in result['history']] == ['A1', 'A2', 'A3', 'A4', 'A5']
    assert [r['round'] for r in result['history'][-2:]] == [10, 11]
    assert contexts[0]['wave'] == 8
    assert len(contexts[0]['history']) == 3
    assert contexts[0]['prior_conversation_summary']['best_node_id'] == 'A1'
    assert result['best_node_id'] == 'A1' and result['best_speedup'] == 1.2
    assert result['gpu_attempted_nodes'] == 3
    assert (tmp_path / 'new/A1/overlay/pkg/__init__.py').read_text() == 'value = 2\n'
    assert (tmp_path / 'new/A2/verdict.json').exists()
    assert not (tmp_path / 'new/A2/large.bin').exists()
    assert (tmp_path / 'new/director_events.jsonl').read_text().startswith('{"event":"old"}')
    assert (tmp_path / 'new/director_chat.jsonl').exists()
    assert not (tmp_path / 'new/api-traces/linked').exists()
    projected = studio_data.detail('session::task', tmp_path / 'new', 'session', [])
    assert projected['task']['nodes'] == 6
    assert projected['task']['best_node'] == 'A1'
    assert projected['chat'][0]['text'] == 'try the earlier suggestion'
    assert digest_tree(prev) == before


def test_prior_provider_failure_does_not_end_new_run(tmp_path):
    spec, prev = fixture(tmp_path, failures=True)
    def complete(config, prompt, path, *args, **kwargs):
        if path.name.startswith('director_'):
            return json.dumps(dict(action='branch', parent_id='base', reason='next', branches=[
                dict(focus='source', hypothesis='test', instructions='test')]))
        return json.dumps(dict(action='skip', reason='no edit'))
    with patch.object(unified_loop, 'complete_with_retry', complete):
        result = unified_loop.run_unified_loop(spec, tmp_path / 'new', tmp_path, task_id='task',
                 resume_from=prev, max_rounds=2, branches_per_wave=1, max_stagnant_waves=100,
                 snapshot_fn=lambda *a, **kw: {})
    assert result['rounds_run'] == 5
    assert result['termination'] == 'max_rounds'


def test_blocked_resume_delivers_new_factual_guidance_with_history(tmp_path):
    spec, prev = fixture(tmp_path, failures=True)
    (prev / 'summary.json').write_text(json.dumps({'termination': 'blocked'}))
    work = tmp_path / 'new'
    director_chat.append_message(work, 'user', 'The compile guard has been fixed; reassess A13.')
    contexts = []
    def complete(config, prompt, path, *args, **kwargs):
        if path.name.startswith('director_'):
            contexts.append(json.loads(prompt.splitlines()[-1]))
            return json.dumps(dict(action='branch', parent_id='base', reason='reassess', branches=[
                dict(focus='source', hypothesis='test', instructions='test')]))
        return json.dumps(dict(action='skip', reason='no edit'))
    with patch.object(unified_loop, 'complete_with_retry', complete):
        result = unified_loop.run_unified_loop(spec, work, tmp_path, task_id='task',
                    resume_from=prev, max_rounds=1, branches_per_wave=1,
                    max_stagnant_waves=100, snapshot_fn=lambda *a, **kw: {})
    assert result['rounds_run'] == 4
    assert contexts[0]['prior_conversation_summary']['resumed_rounds'] == 3
    assert any('compile guard has been fixed' in m['text'] for m in contexts[0]['user_guidance'])
    assert any(m['text'] == 'try the earlier suggestion' for m in contexts[0]['user_guidance'])


def test_validation_is_fail_closed(tmp_path):
    spec, prev = fixture(tmp_path)
    with pytest.raises(ValueError):
        validate_resume(prev, tmp_path / 'new', spec.source_root, 'different')
    with pytest.raises(ValueError):
        validate_resume(tmp_path / 'missing', tmp_path / 'new', spec.source_root, 'task')
    link = tmp_path / 'link'
    link.symlink_to(prev, target_is_directory=True)
    with pytest.raises(ValueError):
        validate_resume(link, tmp_path / 'new', spec.source_root, 'task')
    with pytest.raises(ValueError):
        validate_resume(prev, prev / 'nested', spec.source_root, 'task')
    assert not (tmp_path / 'new').exists()


def test_scheduler_session_and_per_task_resume(tmp_path):
    spec, prev = fixture(tmp_path)
    entry = dict(task_id='task', adapter='generic', spec=dict(source_root=spec.source_root, package_name='pkg',
                 run_arm_fn=lambda *a: None, judge_bcb_fn=lambda *a: None),
                 config_dir=tmp_path, max_rounds=1)
    with patch('agent_framework.pilots.qwen3_loop.transport.validate_provider_config'):
      with MultiTaskSchedulerForTest(tmp_path / 'newsession', [entry], resume_from=prev.parent) as scheduler:
        assert scheduler._prepared['task'][2]['resume_from'] == prev
    entry['resume_from'] = str(prev)
    with patch('agent_framework.pilots.qwen3_loop.transport.validate_provider_config'):
      with MultiTaskSchedulerForTest(tmp_path / 'newsession2', [entry]) as scheduler:
        assert scheduler._prepared['task'][2]['resume_from'] == str(prev)
    entry['resume_from'] = str(tmp_path / 'missing')
    with patch('agent_framework.pilots.qwen3_loop.transport.validate_provider_config'), pytest.raises(ValueError):
        MultiTaskScheduler(tmp_path / 'newsession3', [entry])


class MultiTaskSchedulerForTest(MultiTaskScheduler):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.queue.shutdown()


def test_cli_forwards_session_resume(tmp_path):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'tasks': [{'task_id': 'task', 'adapter': 'generic'}]}))
    with patch.object(scheduler_module, 'MultiTaskScheduler') as cls:
        cls.return_value.run.return_value = {}
        scheduler_module.main(['--manifest', str(manifest), '--session-dir', str(tmp_path / 'out'),
                               '--resume-from', str(tmp_path / 'old')])
        assert cls.call_args.kwargs['resume_from'] == tmp_path / 'old'


def test_rebuild_incomplete_lineage_and_continue_generation(tmp_path):
    from agent_framework.pilots.resume_state import load_history, restore_allocator
    _, prev = fixture(tmp_path)
    payload = json.loads((prev / 'lineage.json').read_text())
    del payload['nodes']['A2']
    (prev / 'lineage.json').write_text(json.dumps(payload))
    allocator = restore_allocator(prev, 'task', load_history(prev))
    assert allocator.allocate(['base']) == ['A4']
    assert allocator.allocate(['A1']) == ['B1']
    assert set(allocator.to_dict()['nodes']) == {'base', 'A1', 'A2', 'A3', 'A4', 'B1'}
    del payload['nodes']['base']
    (prev / 'lineage.json').write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='base'):
        restore_allocator(prev, 'task', load_history(prev))
