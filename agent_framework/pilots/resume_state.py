"""Validation and read-only import of a previous optimization run."""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from agent_framework.node_naming import NodeIdAllocator, parse_node_id, generation_label


def regular(path):
    return not path.is_symlink() and path.is_file()


def read_json(path):
    if not regular(path):
        return {}
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('invalid resume metadata')
    return value


def validate_resume(source, work, checkout, task_id):
    prev = Path(source)
    if prev.is_symlink() or not prev.is_dir():
        raise ValueError('invalid resume directory')
    prev = prev.resolve(strict=True)
    for other in (Path(work).resolve(), Path(checkout).resolve()):
        if other.is_relative_to(prev) or prev.is_relative_to(other):
            raise ValueError('resume directory overlaps run or checkout')
    if not any(regular(prev / name) for name in ('lineage.json', 'journal.jsonl', 'summary.json')):
        raise ValueError('resume directory has no run history')
    for name in ('lineage.json', 'monitor.json'):
        recorded = read_json(prev / name).get('task_id')
        if recorded and recorded != task_id:
            raise ValueError('resume task_id mismatch')
    return prev


def copy_file(src, dst):
    if regular(src):
        dst.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with src.open('rb') as inp, os.fdopen(os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as out:
            shutil.copyfileobj(inp, out)


def copy_tree(src, dst):
    if src.is_symlink() or not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True, mode=0o700)
    for p in src.iterdir():
        if p.is_symlink():
            continue
        if p.is_dir():
            copy_tree(p, dst / p.name)
        elif p.is_file():
            copy_file(p, dst / p.name)


def load_history(prev):
    journal = prev / 'journal.jsonl'
    if regular(journal):
        lines = journal.read_bytes().splitlines()
        rows = []
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if index == len(lines) - 1:
                    break
                raise ValueError('corrupt resume journal') from None
            if not isinstance(row, dict):
                raise ValueError('invalid resume journal row')
            rows.append(row)
        return rows
    rows = read_json(prev / 'summary.json').get('history', [])
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise ValueError('invalid resume history')
    return rows


def restore_allocator(prev, task_id, history):
    payload = read_json(prev / 'lineage.json')
    if payload:
        if not isinstance(payload.get('nodes'), dict) or 'base' not in payload['nodes']:
            raise ValueError('missing base in lineage')
        try:
            allocator = NodeIdAllocator.from_dict(payload)
        except (ValueError, KeyError, TypeError):
            allocator = NodeIdAllocator(task_id)
            allocator._nodes = payload['nodes'].copy()
            if allocator._nodes['base'] != NodeIdAllocator(task_id).lineage('base'):
                raise ValueError('invalid base in lineage')
            allocator._last = {}
            for name, node in allocator._nodes.items():
                depth, index = parse_node_id(name)
                if not isinstance(node, dict) or node.get('task_id') != task_id or node.get('node_id') != name:
                    raise ValueError('invalid lineage node')
                if name != 'base':
                    parents = node.get('parent_ids')
                    if (not isinstance(parents, list) or not parents or len(set(parents)) != len(parents)
                            or any(p not in allocator._nodes or parse_node_id(p)[0] >= depth for p in parents)
                            or max(parse_node_id(p)[0] for p in parents) + 1 != depth):
                        raise ValueError('invalid lineage parents')
                    if node.get('depth') != depth or node.get('branch_index') != index:
                        raise ValueError('invalid lineage depth')
                allocator._last[depth] = max(index, allocator._last.get(depth, 0))
    else:
        allocator = NodeIdAllocator(task_id)
    rows_with_nodes = [r for r in history if r.get('node_id') and r.get('node_id') != 'base']
    for row in sorted(rows_with_nodes, key=lambda r: parse_node_id(r['node_id'])):
        name = row.get('node_id')
        if not name or name in allocator._nodes:
            continue
        depth, index = parse_node_id(name)
        parents = row.get('parent_ids') or [row.get('parent_id') or 'base']
        if (not isinstance(parents, list) or not parents or any(p not in allocator._nodes for p in parents)
                or len(set(parents)) != len(parents)
                or max(parse_node_id(p)[0] for p in parents) + 1 != depth):
            raise ValueError('invalid history parents')
        allocator._nodes[name] = dict(task_id=task_id, node_id=name, parent_ids=parents, depth=depth,
                                      generation=generation_label(depth), branch_index=index, metadata={})
        allocator._last[depth] = max(index, allocator._last.get(depth, 0))
    return allocator


def import_artifacts(prev, work, history):
    parents = {}
    for row in history:
        node = row.get('node_id')
        folder = row.get('artifact_root') or node
        if not node or not isinstance(folder, str) or not folder or Path(folder).name != folder:
            continue
        src, dst = prev / folder, work / folder
        if src.is_symlink() or not src.is_dir():
            continue
        overlay = src / 'overlay'
        if (row.get('status') == 'PASS' or row.get('promoted') is True) and not overlay.is_symlink() and overlay.is_dir():
            copy_tree(src, dst)
            parents[node] = dst / 'overlay'
        else:
            for name in ('verdict.json', 'proposal.json', 'raw_verdict.json', 'stage1_screen/verdict.json', 'stage2_realistic/verdict.json'):
                path = src / name
                if any(p.is_symlink() for p in (path, path.parent)):
                    continue
                if not (dst / name).exists():
                    copy_file(path, dst / name)
    return parents
