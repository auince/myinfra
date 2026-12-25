"""Sanitized, advisory memory derived from completed trial receipts."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import stat
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from agent_framework.director_chat import clean_text, public_data


def _files(files):
    if not isinstance(files, (tuple, list)):
        return []
    return sorted({clean_text(x) for x in files if isinstance(x, str) and x and
                   not Path(x).is_absolute() and not x.startswith('~') and
                   '..' not in Path(x).parts and clean_text(x) == x})[:32]


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _size(value):
    return len(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False))


def _atomic(path, payload):
    if path.is_symlink():
        raise ValueError('memory file is a symlink')
    fd, name = tempfile.mkstemp(prefix='.memory-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as out:
            os.fchmod(out.fileno(), 0o600)
            out.write(_json(public_data(payload)))
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


_FIELDS = ('task_id', 'round', 'wave', 'node_id', 'parent_id', 'parent_ids', 'layer', 'status',
           'promoted', 'speedup', 'speedup_vs_parent', 'reasons', 'files', 'modified_files',
           'name', 'diagnosis', 'rationale', 'director_reason', 'gpu_attempted')
_STAGE = ('status', 'reasons', 'speedup', 'speedup_vs_parent', 'correctness_ok',
          'latency', 'throughput', 'baseline', 'candidate', 'rollback', 'primary_metric', 'baseline_metric', 'candidate_metric', 'rollback_metric', 'telemetry', 'metrics', 'gpu_telemetry')


def _compact(row):
    result = {k: row[k] for k in _FIELDS if k in row}
    for k in ('files', 'modified_files'):
        if k in result:
            result[k] = _files(result[k])
    for k, limit in (('diagnostic', 400), ('traceback_excerpt', 500)):
        if isinstance(row.get(k), str):
            result[k] = clean_text(row[k])[:limit]
    for k in ('stage1_screen', 'stage2_realistic'):
        stage = row.get(k)
        if isinstance(stage, dict):
            result[k] = {name: stage[name] for name in _STAGE if name in stage and
                         not isinstance(stage[name], (list, dict))}
            if isinstance(stage.get('reasons'), list):
                result[k]['reasons'] = stage['reasons'][:8]
            if isinstance(stage.get('diagnostic'), str):
                result[k]['diagnostic'] = clean_text(stage['diagnostic'])[:400]
            for name in ('metrics', 'telemetry', 'gpu_telemetry', 'baseline', 'candidate', 'rollback'):
                if isinstance(stage.get(name), dict):
                    result[k][name] = {a: b for a, b in stage[name].items()
                                       if isinstance(b, (int, float, bool, str))}
    return public_data(result)


def build_sliding_window(history, window_size=6, max_window_chars=12000, *,
                         parent_id=None, layer=None, files=()):
    """Choose relevant recent receipts, returning them in chronological order."""
    indexed = list(enumerate(history))
    if parent_id or layer or files:
        targets = set(_files(files))
        relevant = [(i, r) for i, r in indexed if (parent_id and
                    (r.get('node_id') == parent_id or r.get('parent_id') == parent_id)) or
                    (layer and r.get('layer') == layer) or
                    targets.intersection(_files(r.get('files') or r.get('modified_files')))]
        selected = relevant[-window_size:]
        chosen = {i for i, _ in selected}
        for item in reversed(indexed):
            if len(selected) >= window_size:
                break
            if item[0] not in chosen:
                selected.append(item)
        selected.sort(key=lambda item: item[0])
    else:
        selected = indexed[-window_size:] if window_size else []
    result = [_compact(row) for _, row in selected]
    while len(result) > 1 and _size(result) > max_window_chars:
        result.pop(0)
    if result and _size(result) > max_window_chars:
        row = result[0]
        for key in list(row):
            if _size(result) <= max_window_chars:
                break
            row.pop(key)
    return result


_GPU_FAMILY_RE = re.compile(
    r'\b(?:'
    r'RTX\s*(?:PRO\s*)?\d{4}(?:\s*Ada)?(?:\s*Ti)?(?:\s*SUPER)?'
    r'|GTX\s*\d{3,4}(?:\s*Ti)?'
    r'|TITAN\s*(?:Xp|RTX|V)'
    r'|GB200|B200|B100|H200|H100|H20|L40S|L40|L4|A100|A800|A40|A30|A10G|A10|V100S|V100|T4|P100|P40'
    r'|MI\d{3}[A-Z]?'
    r')\b',
    re.I,
)


def hardware_family(hardware):
    text = _json(public_data(hardware)) if not isinstance(hardware, str) else clean_text(hardware)
    match = _GPU_FAMILY_RE.search(text)
    if not match:
        return 'cpu'
    label = re.sub(r'\s+', ' ', match.group(0)).upper()
    label = re.sub(r'\bTI\b', 'Ti', label)
    label = re.sub(r'\bADA\b', 'Ada', label)
    return label.replace(' XP', ' Xp')


class LongTermMemoryStore:
    """Separate lock inode serializes readers and atomic replacements across processes."""
    def __init__(self, path, max_entries=200):
        path = Path(path).expanduser()
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError('memory store target is a symlink')
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = path.parent.resolve() / path.name
        self.lock_path = self.path.with_name(self.path.name + '.lock')
        self.max_entries = min(200, max_entries)
        self._thread_lock = threading.RLock()

    @contextmanager
    def _locked(self):
        with self._thread_lock:
            fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError('invalid memory lock')
                os.fchmod(fd, 0o600)
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                os.close(fd)

    def _read(self):
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return []
        with os.fdopen(fd, encoding='utf-8') as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError('invalid memory file')
            data = json.load(stream)
        if not isinstance(data, list) or any(not isinstance(x, dict) for x in data):
            raise ValueError('invalid memory store')
        return data

    def ingest(self, row, *, adapter, hardware_family, min_speedup=1.0, task_id=None):
        stage = row.get('stage2_realistic') or row.get('stage1_screen') or {}
        stage = stage if isinstance(stage, dict) else {}
        status = row.get('status')
        correctness = stage.get('correctness_ok', row.get('correctness_ok'))
        speed = stage.get('speedup', row.get('speedup'))
        reasons = row.get('reasons') or stage.get('reasons') or []
        reasons = [reasons] if isinstance(reasons, str) else reasons
        if not isinstance(reasons, list):
            reasons = []
        if any(x in str(reasons).lower() for x in ('provider_failed', 'gpu_busy_external', 'time_budget')):
            return
        if (status == 'PASS' or row.get('promoted') is True) and correctness is True:
            kind = 'verified_win'
        elif status == 'REJECT' and correctness is False and isinstance(speed, (int, float)) and speed >= min_speedup:
            kind = 'near_miss'
        elif status in ('REJECT', 'INVALID', 'BUILD_REJECT') and reasons:
            kind = 'pitfall'
        else:
            return
        files = _files(row.get('files') or row.get('modified_files'))
        title = clean_text(str(row.get('name') or row.get('focus') or row.get('rationale') or reasons[0] if reasons else row.get('name') or row.get('rationale') or 'trial'))[:160]
        signature = re.sub(r'\s+', ' ', title.casefold()).strip()
        key = [clean_text(str(adapter)), clean_text(str(hardware_family)), row.get('layer'), files, signature]
        memory_id = hashlib.sha256(_json(key + [kind]).encode()).hexdigest()
        now = time.time()
        with self._locked():
            entries = self._read()
            match = next ( (e for e in entries if e.get('memory_id') == memory_id), None)
            for entry in entries:
                if (entry.get('_signature') == signature and entry.get('adapter') == key[0] and
                    entry.get('hardware_family') == key[1] and entry.get('layer') == key[2] and
                    entry.get('files') == files and entry.get('kind') != kind and
                    (entry.get('kind') == 'verified_win' or kind == 'verified_win')):
                    entry['contradictions'] = entry.get('contradictions', 0) + 1
                    entry['confidence'] = max(0.0, entry.get('confidence', .5) - .15)
            count = 1 + (match.get('evidence_count', 0) if match else 0)
            entry = public_data(dict(memory_id=memory_id, adapter=key[0], hardware_family=key[1],
                        layer=key[2], files=files, kind=kind, title=title,
                        mechanism=str(row.get('rationale') or row.get('diagnosis') or '')[:200],
                        speedup=speed, reasons=reasons[:8], evidence_count=count,
                        contradictions=match.get('contradictions', 0) if match else 0,
                        confidence=min(1.0, (match.get('confidence', .4) if match else .4) + .1),
                        updated_at=now, source_task_id=task_id or row.get('task_id'),
                        source_node_id=row.get('node_id'), _signature=signature))
            if match:
                entries.remove(match)
            entries.append(entry)
            entries.sort(key=lambda e: (e.get('confidence', 0), e.get('updated_at', 0)), reverse=True)
            counts = Counter()
            kept = []
            for item in entries:
                key = item.get('adapter')
                if counts[key] < self.max_entries:
                    kept.append(item)
                    counts[key] += 1
            _atomic(self.path, kept)

    def retrieve(self, *, adapter, hardware_family, target_files=(), active_layer=None,
                 limit=6, exclude_current_nodes=()):
        with self._locked():
            entries = self._read()
        targets = set(_files(target_files))
        eligible = [e for e in entries if e.get('adapter') == adapter and
                    (e.get('source_task_id'), e.get('source_node_id')) not in exclude_current_nodes and e.get('source_node_id') not in exclude_current_nodes]
        eligible.sort(key=lambda e: (e.get('hardware_family') == hardware_family,
                      len(targets.intersection(e.get('files', []))),
                      bool(active_layer and e.get('layer') == active_layer),
                      {'verified_win': 3, 'near_miss': 2, 'pitfall': 1}.get(e.get('kind'), 0),
                      e.get('confidence', 0), e.get('updated_at', 0)), reverse=True)
        return [{k: v for k, v in e.items() if k != '_signature'} for e in eligible[:limit]]


class RollingSummary:
    """Rebuild from the journal so resumes cannot drift from completed receipts."""
    def __init__(self, history=(), window_size=6, resumed_from=None, window=None):
        self.history = list(history)
        self.window = window
        self.window_size = window_size
        self.resumed_from = public_data(resumed_from)

    def build(self):
        if self.window is None:
            old = self.history[:-self.window_size] if self.window_size else self.history
            active_waves = {r.get('wave') for r in self.history[len(old):]}
        else:
            identities = {(r.get('round'), r.get('node_id')) for r in self.window}
            old = [r for r in self.history if (r.get('round'), r.get('node_id')) not in identities]
            active_waves = {r.get('wave') for r in self.window}
        milestones = []
        digest = {f'L{i}': dict(tried=0, passed=0, near_miss=0, best_speedup=None,
                               top_reasons=[], recent_focuses=[]) for i in range(1, 7)}
        reasons = {k: Counter() for k in digest}
        dead, waves = {}, {}
        for row in self.history:
            if row.get('status') == 'PASS' or row.get('promoted'):
                milestones.append(public_data({k: (_files(row[k]) if k == 'files' else str(row[k])[:160] if k in ('name', 'rationale') else row[k])
                                   for k in ('node_id', 'parent_id', 'layer', 'speedup', 'files', 'name', 'rationale') if k in row}))
        for row in old:
            layer = row.get('layer')
            status = row.get('status')
            rr = row.get('reasons') or []
            rr = [rr] if isinstance(rr, str) else rr if isinstance(rr, list) else []
            if layer in digest:
                item = digest[layer]
                item['tried'] += 1
                item['passed'] += int(status == 'PASS' or bool(row.get('promoted')))
                stage = row.get('stage2_realistic') or row.get('stage1_screen') or {}
                if isinstance(stage, dict) and stage.get('correctness_ok') is False and status == 'REJECT':
                    item['near_miss'] += 1
                speed = row.get('speedup')
                if isinstance(speed, (int, float)) and math.isfinite(speed):
                    item['best_speedup'] = max(item['best_speedup'] or 0, speed)
                reasons[layer].update(str(x) for x in rr)
                focus = clean_text(str(row.get('focus') or row.get('name') or ''))[:100]
                if focus:
                    item['recent_focuses'].append(focus)
                    item['recent_focuses'] = item['recent_focuses'][-3:]
            if status in ('REJECT', 'INVALID', 'BUILD_REJECT') and rr:
                files = _files(row.get('files') or row.get('modified_files'))
                focus = clean_text(str(row.get('focus') or row.get('name') or ''))[:100]
                reason = clean_text(str(rr[0]))[:100]
                if reason not in ('provider_failed', 'gpu_busy_external', 'time_budget'):
                    key = (layer, tuple(files), focus, reason)
                    item = dead.setdefault(key, dict(layer=layer, files=files, focus_or_name=focus,
                                                      primary_reason=reason, count=0))
                    item.update(count=item['count'] + 1, last_node_id=row.get('node_id'),
                                sample_diagnostic=clean_text(str(row.get('diagnostic') or ''))[:140])
            wave = row.get('wave')
            if wave is not None and wave not in active_waves:
                item = waves.setdefault(wave, dict(wave=wave, layer=layer, parent_id=row.get('parent_id'),
                                        director_reason=clean_text(str(row.get('director_reason') or ''))[:160],
                                        pass_count=0, reject_count=0, invalid_count=0, best_speedup=None))
                key = {'PASS': 'pass_count', 'REJECT': 'reject_count', 'INVALID': 'invalid_count',
                       'BUILD_REJECT': 'invalid_count'}.get(status)
                if key:
                    item[key] += 1
                speed = row.get('speedup')
                if isinstance(speed, (int, float)) and math.isfinite(speed):
                    item['best_speedup'] = max(item['best_speedup'] or 0, speed)
        for layer in digest:
            digest[layer]['top_reasons'] = [reason for reason, _ in reasons[layer].most_common(3)]
        return public_data(dict(covered_rounds=dict(from_round=old[0].get('round') if old else None,
                 to_round=old[-1].get('round') if old else None, total_rounds=len(self.history),
                 summarized_rounds=len(old), window_size=self.window_size), milestones=milestones,
                 layer_digest=digest, dead_ends=list(dead.values())[-16:],
                 wave_journal=list(waves.values())[-12:], older_waves_archived=max(0, len(waves)-12),
                 resumed_from=self.resumed_from))


class ContextMemoryManager:
    def __init__(self, *, work, adapter, task_id, hardware, target_files=(), memory_dir=None):
        self.work = Path(work)
        self.adapter, self.task_id = adapter, task_id
        self.hardware = hardware_family(hardware)
        self.target_files = _files(target_files)
        directory = Path(memory_dir or self.work.parent / '.myinfra_memory')
        if directory.is_symlink():
            raise ValueError('memory directory is a symlink')
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory.chmod(0o700)
        name = hashlib.sha256(str(adapter).encode()).hexdigest() + '.json'
        self.store = LongTermMemoryStore(directory / name)
        self.history = []
        self.resumed_from = None
        self.hits = 0
        self.lock = threading.RLock()

    def hydrate(self, history, resumed_from=None):
        with self.lock:
            self.history = list(history)
            prior = self.work / 'memory_summary.json'
            if resumed_from and prior.is_file() and not prior.is_symlink():
                try:
                    previous = json.loads(prior.read_text(encoding='utf-8')).get('resumed_from')
                    if previous:
                        resumed_from = dict(resumed_from, prior_session=public_data(previous))
                except (ValueError, OSError, AttributeError):
                    pass
            self.resumed_from = resumed_from
            self._save()

    def _save(self):
        _atomic(self.work / 'memory_summary.json', RollingSummary(self.history, resumed_from=self.resumed_from).build())

    def record(self, row, min_speedup=1.0):
        with self.lock:
            self.history.append(row)
            self._save()
            self.store.ingest(row, adapter=self.adapter, hardware_family=self.hardware,
                              min_speedup=min_speedup, task_id=self.task_id)

    def context(self, mode='wave_plan', *, history=None, parent_id=None, layer=None, files=()):
        with self.lock:
            rows = self.history if history is None else history
            opt = mode == 'propose'
            size = 4 if opt or mode == 'live_observe' else 6
            window = build_sliding_window(rows, size, 6000 if opt else 12000,
                       parent_id=parent_id if opt else None, layer=layer if opt else None,
                       files=files if opt else ())
            summary = RollingSummary(rows, size, self.resumed_from, window=window).build()
            if opt:
                summary['layer_digest'] = {k: v for k, v in summary['layer_digest'].items() if k == layer}
                summary['dead_ends'] = [x for x in summary['dead_ends'] if x.get('layer') == layer or
                                        set(files).intersection(x.get('files', []))]
                summary['wave_journal'] = []
            limit = 3000 if opt else 6000
            # The on-disk ledger retains every milestone; the prompt view is bounded.
            while _size(summary) > limit:
                if summary['wave_journal']:
                    summary['wave_journal'].pop(0)
                elif summary['dead_ends']:
                    # Drop the lowest-frequency dead end first (ties oldest-first) so repeated pitfalls survive.
                    drop_idx = min(
                        range(len(summary['dead_ends'])),
                        key=lambda i: (summary['dead_ends'][i].get('count', 1), i),
                    )
                    summary['dead_ends'].pop(drop_idx)
                elif summary['milestones']:
                    summary['milestones'].pop(0)
                elif summary['layer_digest']:
                    summary['layer_digest'].pop(next(iter(summary['layer_digest'])))
                elif summary.get('resumed_from'):
                    summary['resumed_from'] = None
                else:
                    break
            hits = self.store.retrieve(adapter=self.adapter, hardware_family=self.hardware,
                    target_files=files if opt else self.target_files, active_layer=layer,
                    limit=4 if opt else 3 if mode == 'live_observe' else 6,
                    exclude_current_nodes=[(self.task_id, r.get('node_id')) for r in window if r.get('node_id')])
            self.hits += len(hits)
            return window, dict(budget=dict(window_chars=6000 if opt else 12000, summary_chars=limit),
                    tier1_window_meta=dict(window_size=size, selected=len(window), total_rounds=len(rows)),
                    tier2_summary=summary, tier3_long_term=hits)

    def stats(self):
        with self.lock:
            summary = RollingSummary(self.history, resumed_from=self.resumed_from).build()
            with self.store._locked():
                count = len(self.store._read())
            return dict(window_size=min(6, len(self.history)), total_rounds=len(self.history),
                        summarized_rounds=summary['covered_rounds']['summarized_rounds'],
                        milestones=len(summary['milestones']), dead_ends=len(summary['dead_ends']),
                        long_term_entries=count, long_term_hits=self.hits)
