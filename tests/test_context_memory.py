import ast
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent_framework.pilots.context_memory import (
    ContextMemoryManager, LongTermMemoryStore, RollingSummary, build_sliding_window,
    hardware_family,
)


def row(i, status='REJECT', **extra):
    return dict(round=i, wave=i, node_id='A%s' % i, parent_id='base', layer='L1',
                status=status, files=['pkg/ops.py'], name='kernel', speedup=1.2,
                reasons=['correctness'], **extra)


def test_window_priority_compaction_and_budget():
    history = [row(i) for i in range(1, 9)]
    history[1]['layer'] = 'L3'
    history[-1].update(diagnostic='x' * 900, traceback_excerpt='y' * 900,
                       director_sha256='bad', stage1_screen={'status': 'PASS', 'batches': [1] * 1000})
    result = build_sliding_window(history, 4, 12000, layer='L3')
    assert [r['round'] for r in result] == [2, 6, 7, 8]
    assert len(result[-1]['diagnostic']) == 400
    assert len(result[-1]['traceback_excerpt']) == 500
    assert 'director_sha256' not in result[-1] and 'batches' not in result[-1]['stage1_screen']
    tiny = build_sliding_window(history, 6, 80)
    assert len(tiny) == 1 and len(json.dumps(tiny, ensure_ascii=False, separators=(',', ':'))) <= 80


def test_summary_and_permissions(tmp_path):
    history = [row(i, 'PASS' if i % 4 == 0 else 'REJECT') for i in range(1, 31)]
    manager = ContextMemoryManager(work=tmp_path, adapter='generic', task_id='task', hardware='RTX 4090')
    manager.hydrate(history)
    summary = json.loads((tmp_path / 'memory_summary.json').read_text())
    assert (tmp_path / 'memory_summary.json').stat().st_mode & 0o777 == 0o600
    assert len(summary['milestones']) == 7
    assert summary['covered_rounds']['summarized_rounds'] == 24
    assert summary['layer_digest']['L1']['tried'] == 24
    assert summary['dead_ends'][0]['count'] == 18
    assert len(summary['wave_journal']) == 12 and summary['older_waves_archived'] == 12
    window, context = manager.context()
    assert len(window) == 6
    assert len(json.dumps(context['tier2_summary'], ensure_ascii=False, separators=(',', ':'))) <= 6000


def test_store_ingestion_retrieval_contradictions_and_threads(tmp_path):
    store = LongTermMemoryStore(tmp_path / 'store.json')
    args = dict(adapter='generic', hardware_family='RTX 4090', task_id='first')
    store.ingest(row(1, 'PASS', correctness_ok=True), **args)
    store.ingest(row(2, reasons_override=True), **args)
    store.ingest(dict(row(3), reasons=['time_budget']), **args)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda _: store.ingest(row(2), **args), range(12)))
    found = store.retrieve(adapter='generic', hardware_family='RTX 4090', target_files=['pkg/ops.py'], active_layer='L1')
    assert [x['kind'] for x in found] == ['verified_win', 'pitfall']
    assert found[0]['confidence'] < .5 and found[0]['contradictions'] >= 1
    assert found[1]['evidence_count'] == 13
    assert len(store.retrieve(adapter='generic', hardware_family='RTX 4090', exclude_current_nodes=[('first', 'A1')])) == 1
    assert store.retrieve(adapter='other', hardware_family='RTX 4090') == []
    assert store.path.stat().st_mode & 0o777 == 0o600
    assert hardware_family('NVIDIA GeForce RTX 4070 Ti SUPER') == 'RTX 4070 Ti SUPER'


def test_symlink_fails_closed_and_redaction(tmp_path):
    target = tmp_path / 'target'
    target.mkdir()
    link = tmp_path / 'link'
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError):
        ContextMemoryManager(work=tmp_path, adapter='x', task_id='x', hardware='cpu', memory_dir=link)
    store = LongTermMemoryStore(target / 'data.json')
    store.ingest(dict(row(1, 'PASS', correctness_ok=True), files=['/private/a', '../secret', 'pkg/ops.py'],
                      rationale='source /private/secret'), adapter='x', hardware_family='cpu')
    raw = store.path.read_text()
    assert '/private/' not in raw and '../secret' not in raw


def test_studio_python38_syntax():
    from agent_framework import studio_fleet
    source = __import__('pathlib').Path('agent_framework/studio_data.py').read_text()
    ast.parse(source, feature_version=(3, 8))
    node = studio_fleet.FleetNode.parse({'id': 'box', 'kind': 'local', 'runs_dir': '/tmp'})
    ast.parse(studio_fleet.ssh_script(node), feature_version=(3, 8))


def test_studio_projection_and_shipped_script(tmp_path):
    import ast
    import subprocess
    import sys
    from types import SimpleNamespace
    from agent_framework import studio_data, studio_fleet
    work = tmp_path / 'task'
    work.mkdir()
    (work / 'monitor.json').write_text(json.dumps({'memory_stats': {
        'window_size': 6, 'summarized_rounds': 21, 'milestones': 4,
        'long_term_hits': 3, 'private_key': 'not-for-projection'}}))
    task = studio_data.detail('session::task', work, 'session', [])['task']
    assert task['memory_stats']['summarized_rounds'] == 21
    assert 'private_key' not in task['memory_stats']
    script = studio_fleet.ssh_script(SimpleNamespace(runs_dir=str(tmp_path), nvidia_smi='/usr/bin/false'))
    ast.parse(script, feature_version=(3, 8))
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=True)
    assert isinstance(json.loads(result.stdout), dict)


def test_end_to_end_resume_and_cross_run_memory(tmp_path):
    from unittest.mock import patch
    from agent_framework.pilots import unified_loop
    from agent_framework.task_registry import GenericWorkloadSpec
    repo = tmp_path / 'repo'
    (repo / 'pkg').mkdir(parents=True)
    (repo / 'pkg/__init__.py').write_text('x = 1\n')
    spec = GenericWorkloadSpec(repo, 'pkg')
    prior = tmp_path / 'prior'
    prior.mkdir()
    historical = row(1, 'PASS', correctness_ok=True)
    historical.update(task_id='task', parent_ids=['base'], promoted=False)
    (prior / 'journal.jsonl').write_text(json.dumps(historical) + '\n')
    (prior / 'monitor.json').write_text(json.dumps({'task_id': 'task'}))
    directory = tmp_path / 'memory'
    other = tmp_path / 'other'
    other.mkdir()
    manager = ContextMemoryManager(work=other, adapter='generic', task_id='previous', hardware='cpu', memory_dir=directory)
    manager.record(dict(row(8, 'PASS', correctness_ok=True), node_id='A8'))
    seen = []
    def complete(config, prompt, path, *args, **kwargs):
        body = json.loads(prompt.splitlines()[-1])
        seen.append(body)
        if path.name.startswith('director_'):
            return json.dumps(dict(action='branch', parent_id='base', reason='next', branches=[
                dict(focus='source', hypothesis='test', instructions='test')]))
        return json.dumps(dict(action='skip', reason='no edit'))
    with patch.object(unified_loop, 'complete_with_retry', complete):
        unified_loop.run_unified_loop(spec, tmp_path / 'new', tmp_path, task_id='task', resume_from=prior,
               max_rounds=1, branches_per_wave=1, snapshot_fn=lambda *args, **kwargs: {}, memory_dir=directory)
    assert all('history' in body and 'context_memory' in body for body in seen)
    assert seen[0]['prior_conversation_summary']['resumed_rounds'] == 1
    assert seen[0]['context_memory']['tier3_long_term']
    assert json.loads((tmp_path / 'new/monitor.json').read_text())['memory_stats']['total_rounds'] == 2


def test_milestone_ledger_survives_large_history_and_prompt_budget(tmp_path):
    work = tmp_path / 'large'
    work.mkdir()
    manager = ContextMemoryManager(work=work, adapter='generic', task_id='task', hardware='RTX 4070 Ti SUPER')
    rows = [row(i, 'PASS', rationale='x' * 160, correctness_ok=True) for i in range(1, 121)]
    manager.hydrate(rows)
    persisted = json.loads((work / 'memory_summary.json').read_text())
    assert len(persisted['milestones']) == 120
    assert manager.hardware == 'RTX 4070 Ti SUPER'
    for mode, budget in [('wave_plan', 6000), ('propose', 3000)]:
        _, context = manager.context(mode, layer='L1', files=['pkg/ops.py'])
        assert len(json.dumps(context['tier2_summary'], ensure_ascii=False)) <= budget


def test_wins_require_explicit_correctness(tmp_path):
    store = LongTermMemoryStore(tmp_path / 'memory.json')
    for receipt in (row(1, 'PASS'), row(2, 'PASS', correctness_ok=False),
                    row(3, 'PASS', correctness_ok=True)):
        store.ingest(receipt, adapter='generic', hardware_family='cpu')
    found = store.retrieve(adapter='generic', hardware_family='cpu')
    assert len(found) == 1 and found[0]['source_node_id'] == 'A3'
