import ast
import contextlib
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent_framework import api_quota_freeze as freeze, studio_data, studio_fleet
from agent_framework.drivers.api import load_target, outage_probe_settings
from agent_framework.pilots import proposal_api
from agent_framework.pilots.qwen3_loop import transport
from agent_framework.time_budget import TimeBudgetController


@pytest.fixture
def dirs(tmp_path):
    config = tmp_path / 'config'
    config.mkdir()
    (config / 'config.toml').write_text('outage_probe_initial_s=1\noutage_probe_max_s=3\n')
    traces = tmp_path / 'run' / 'api-traces'
    traces.mkdir(parents=True)
    return config, traces


@pytest.mark.parametrize('reason', ['http_503', 'incomplete_stream', 'unknown_transport_or_protocol'])
def test_retry_and_backoff(dirs, reason):
    config, traces = dirs
    delays = []
    budget = TimeBudgetController(60, clock=lambda: sum(delays))
    real_wait = freeze.wait_for_outage_recovery

    def sleep(delay):
        state = json.loads((traces.parent / 'quota_freeze.json').read_text())
        assert state['freeze_kind'] == 'outage' and state['reason'] == reason
        assert json.loads((traces.parent / 'monitor.json').read_text())['status'] == 'frozen'
        assert studio_data.detail('x', traces.parent, '', [])['task']['quota_freeze']['freeze_kind'] == 'outage'
        delays.append(delay)

    def wait(*args, **kwargs):
        return real_wait(*args, **kwargs, sleep_fn=sleep, clock_fn=lambda: sum(delays))

    with patch.object(proposal_api, 'wait_for_outage_recovery', side_effect=wait), \
         patch.object(transport, 'probe_balance', side_effect=AssertionError('balance called')), \
         patch.object(transport, 'probe_availability', side_effect=[(False, reason)] * 3 + [(True, 'recovered')]) as probe, \
         patch.object(transport, 'complete', side_effect=[transport.TransportError(reason)] * 2 + ['ok']) as send:
        assert proposal_api.complete_with_retry(config, 'p', traces / 'turn', budget, 1) == 'ok'
    assert delays == [1, 2, 3, 3]
    assert budget.snapshot_dict()['paused_s'] == sum(delays)
    assert [c.args[2].name for c in send.call_args_list] == ['turn', 'turn_retry_1', 'turn_resume_1']
    assert probe.call_args.args[1].parent.name == 'outage_probes'
    assert json.loads((traces.parent / 'monitor.json').read_text())['status'] == 'running'


def test_bounded_and_retry_paths(dirs):
    config, traces = dirs
    (config / 'config.toml').write_text('outage_max_resumes=2\n')
    for reason in ['http_503', 'provider_failed_refusal', 'http_401']:
        with patch.object(transport, 'complete', side_effect=transport.TransportError(reason)) as send, \
             patch.object(proposal_api, 'wait_for_outage_recovery') as wait:
            with pytest.raises(transport.TransportError):
                proposal_api.complete_with_retry(config, 'p', traces / reason, None, 1)
        assert wait.call_count == (2 if reason == 'http_503' else 0)
        assert send.call_count == (6 if reason == 'http_503' else 1)


def test_disabled_and_missing(dirs):
    config, traces = dirs
    for content in [None, 'outage_freeze=false\n']:
        path = config / 'config.toml'
        if content is None:
            path.unlink()
        else:
            path.write_text(content)
        with patch.object(transport, 'complete', side_effect=transport.TransportError('http_503')), \
             patch.object(proposal_api, 'wait_for_outage_recovery') as wait:
            with pytest.raises(transport.TransportError):
                proposal_api.complete_with_retry(config, 'p', traces / ('missing' if content is None else 'disabled'), None, 0)
            wait.assert_not_called()


def test_permanent_probe(dirs):
    config, traces = dirs
    with patch.object(transport, 'probe_availability', side_effect=transport.TransportError('http_401')):
        with pytest.raises(transport.TransportError, match='http_401'):
            freeze.wait_for_outage_recovery(config, 'http_503', run_dir=traces.parent, sleep_fn=lambda _: None)
    assert json.loads((traces.parent / 'monitor.json').read_text())['status'] == 'failed'


def test_settings_validation(tmp_path):
    for key, value in [('outage_freeze', 1), ('outage_max_resumes', True), ('outage_max_resumes', -1),
                       ('outage_probe_initial_s', 0), ('outage_probe_max_s', 1), ('outage_probe_multiplier', 0)]:
        with pytest.raises(ValueError):
            outage_probe_settings({key: value}, {})
        config = tmp_path / 'config.toml'
        val = str(value).lower()
        config.write_text(f'{key}={val}\nmodel="a"\nmodel_provider="p"\n[model_providers.p]\nbase_url="https://example.invalid"\nwire_api="responses"\n')
        with pytest.raises(ValueError):
            load_target(None, config)


def test_ssh_script_python38(tmp_path):
    node = studio_fleet.FleetNode('local', 'Local', 'local', runs_dir=str(tmp_path))
    script = studio_fleet.ssh_script(node)
    tree = ast.parse(script, feature_version=(3, 8))
    namespace = {}
    with contextlib.redirect_stdout(StringIO()):
        exec(compile(tree, '<ssh>', 'exec'), namespace)
    for reason in ('http_503', 'provider_failed_overloaded', 'incomplete_stream'):
        assert namespace['safe_result'](reason) == reason
    ast.parse(Path(studio_data.__file__).read_text(), feature_version=(3, 8))


def test_availability_probe_receipt_is_private(dirs):
    config, traces = dirs
    target = SimpleNamespace(model="test", endpoint="https://example.invalid/responses")
    with patch.object(transport, '_provider_config', return_value=(target, 'test')), \
         patch.object(transport, 'build_opener'), \
         patch.object(transport, '_read', return_value={'status': 'completed'}):
        freeze.wait_for_outage_recovery(config, 'http_503', run_dir=traces.parent,
                                        trace_root=traces, sleep_fn=lambda _: None)
    receipt = traces / 'outage_probes' / 'probe_0001' / 'probe.json'
    assert receipt.stat().st_mode & 0o777 == 0o600
    assert json.loads(receipt.read_text()) == {'ok': True, 'reason': 'recovered'}


def test_outage_classification_sanitizes():
    for reason in transport.TRANSIENT_OUTAGE_ERRORS | {'http_503'}:
        assert transport.is_transient_outage_error(reason)
        assert freeze.safe_result(reason) == reason
    for reason in ('http_401', 'http_402', 'provider_failed_refusal'):
        assert not transport.is_transient_outage_error(reason)
    assert freeze.safe_result('http_503 sensitive detail') == 'probe_failed'
