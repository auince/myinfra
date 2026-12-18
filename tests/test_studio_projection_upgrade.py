import ast
import json
from pathlib import Path

from agent_framework import studio_data as data, studio_fleet as fleet


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_projection_diagnostics_and_redaction(tmp_path):
    run = tmp_path / 'job'
    write(run / 'monitor.json', dict(status='failed', termination='provider_failed', stop_kind='blocked',
        stop_reason='password=topsecret /private/hidden', evidence_ids=['ok-1', '../bad'],
        active_skills={'director': ['plan', '../bad'], 'optimizer': ['edit']}))
    write(run / 'api-traces/director_1/api-trace/summary.json', dict(status='failed', error_kind='provider_failed',
        http_status=503, error='Bearer topsecret /private/hidden'))
    write(run / 'lineage.json', {'nodes': {'A1': {'status': 'SCREEN_ONLY', 'fast_rejected': True,
        'promoted': True, 'execution_mode': 'isolated', 'relative_speedup': 1.2}}})
    result = data.detail('s::job', run, 's', [])
    task = result['task']
    assert task['termination'] == 'provider_failed' and task['stop_kind'] == 'blocked'
    assert task['evidence_ids'] == ['ok-1']
    assert task['active_skills'] == {'director': ['plan'], 'optimizer': ['edit']}
    node = next(n for n in result['tree']['nodes'] if n['id'] == 'A1')
    assert node['promoted'] and not node['fast_rejected'] and node['execution_mode'] == 'isolated'
    assert node['relative_speedup'] == 1.2
    trace = next(t for t in result['conversations'] if t['role'] == 'director')
    assert trace['details']['error_kind'] == 'provider_failed' and trace['details']['http_status'] == 503
    assert 'provider_failed' in trace['summary']
    assert 'topsecret' not in json.dumps(result) and '/private/hidden' not in json.dumps(result)


def test_skills_from_recent_plan_and_public_counts(tmp_path):
    run = tmp_path / 'job'
    write(run / 'monitor.json', {'status': 'running'})
    write(run / 'api-traces/director_1/proposal.json', {'text': json.dumps({'action': 'branch', 'director_skills': ['diagnose'], 'optimizer_skills': ['tune']})})
    task = data.detail('s::job', run, 's', [], summary_only=True)
    assert task['active_skills'] == {'director': ['diagnose'], 'optimizer': ['tune']}
    node = fleet.FleetNode.parse({'id': 'box', 'kind': 'local', 'runs_dir': str(tmp_path)})
    counts = fleet.public_node(node, {'tasks': [{'status': 'failed'}, {'status': 'completed'}]}, status='online')['task_counts']
    assert counts['total'] == 2 and counts['failed'] == 1 and counts['completed'] == 1
    ast.parse(fleet.ssh_script(node), feature_version=(3, 8))


def test_failed_trace_without_kind_uses_recorded_http(tmp_path):
    run = tmp_path / "job"
    write(run / "api-traces/director_1/api-trace/summary.json", {"status": "failed", "http_status": 503})
    trace = next(data.traces(run, []))
    assert trace["details"]["error_kind"] == "http_503"
    assert "http_503" in trace["summary"]
