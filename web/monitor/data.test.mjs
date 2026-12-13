import assert from 'node:assert/strict';
import test from 'node:test';
import { createClient, createLedger, groupKey, nextTree, simulatedFreshness } from './data.mjs';
import { axisLabels, chartSegments, chartSeries } from './charts.mjs';
import { phaseName, statDetails, statScope } from './view.mjs';
import { fixtureReply } from './fixtures.mjs';
import { layout } from './explorer.mjs';
import { gainText, hierarchy } from './tree.mjs';

const response = (body, status = 200) => new Response(JSON.stringify(body), { status });
const mock = (options) => async (path) => {
  const result = fixtureReply(path, options);
  return response(result.body, result.status);
};

test('branch layout follows explicit parent IDs, including later parents, without joining detached nodes', () => {
  const nodes = [
    { id: 'leaf', parentId: 'parent', sourceId: 'other' },
    { id: 'parent', parentId: 'root' },
    { id: 'other', parentId: 'root' },
    { id: 'root', parentId: null },
    { id: 'detached', parentId: 'missing' },
    { id: 'cycle', parentId: 'cycle' },
    { id: 'duplicate', parentId: 'root' },
    { id: 'duplicate', parentId: 'parent' },
    { id: 'child', parentId: 'duplicate' },
  ];
  const { ordered, detached } = hierarchy({ rootId: 'root', nodes });
  assert.deepEqual(ordered.map(({ node, depth }) => [node.id, depth]),
    [['root', 0], ['parent', 1], ['leaf', 2], ['other', 1]]);
  assert.deepEqual(detached, nodes.slice(4));
  assert.equal(hierarchy({ rootId: 'absent', nodes }).ordered.length, 0);
  assert.equal(hierarchy({ rootId: 'parent', nodes }).ordered.length, 0);
});

test('branch gains are signed proportions, with unknown separate from zero', () => {
  assert.deepEqual([null, undefined, NaN, 0, -0.015, 0.08].map(gainText),
    ['未知', '未知', '未知', '0%', '-1.5%', '+8%']);
});

test('the v0 client isolates source by client and projects only known public fields', async () => {
  let kind = 'simulated';
  const client = createClient((path) => mock({ kind, privateFields: true })(path));
  const list = await client.list({});
  assert.equal(list.rows.length, 8);
  assert.equal(list.kind, 'simulated');
  assert.equal(list.acceptanceEligible, false);
  assert.doesNotMatch(JSON.stringify(list), /PRIVATE_FIELD_SENTINEL/);
  kind = 'replay';
  await assert.rejects(client.detail('R7', null), /来源不一致/);
  const replay = await createClient(mock({ kind })).detail('R7', 'A1');
  assert.equal(replay.selected.status, 'failed');
  assert.equal(replay.current.attemptId, 'A2');
});

test('final judgment preserves its own code and reason and rejects a foreign reference', async () => {
  const reply = structuredClone(fixtureReply('/api/v1/runs/R6').body);
  reply.summary.failure_reason = '判定不满足';
  reply.summary.optimization_result = 'failed';
  reply.selected = { attempt_id: 'B1', last_seq: 3 };
  const read = (body) => createClient(async () => response(body)).detail('R6', null);
  const result = await read(reply);
  assert.equal(result.selected.status, 'succeeded');
  assert.equal(result.selected.outcome.reason, '判定不满足');
  assert.equal(result.selected.failureReason, null);
  reply.final_result.attempt_id = 'foreign';
  await assert.rejects(read(reply), /另一运行或尝试/);
});

test('raw verdict reads both formats and reports a disagreement without changing the authoritative status', async () => {
  const body = structuredClone(fixtureReply('/api/v1/runs/R6').body);
  const get = () => createClient(async () => response(body)).detail('R6', null);
  body.final_result = { optimization_result: 'failed', verdict: 'REJECT' };
  assert.equal((await get()).final.code, 'REJECT');
  body.final_result.raw_verdict = 'REJECT';
  assert.equal((await get()).final.code, 'REJECT');
  assert.equal((await get()).final.verdictConflict, null);
  body.final_result.raw_verdict = 'PASS';
  const { final } = await get();
  assert.equal(final.code, null);
  assert.equal(final.status, 'failed');
  assert.deepEqual(final.verdictConflict, { primary: 'PASS', legacy: 'REJECT' });
});

test('sort and cursor send the request unchanged, with no silent source fallback', async () => {
  const paths = [];
  const client = createClient(async (path) => {
    paths.push(path);
    return mock()(path);
  });
  const first = await client.list({ sort: 'updated_at' });
  assert.equal(first.rows[0].runId, 'R10');
  const second = await client.list({ sort: 'updated_at', cursor: first.next });
  assert.equal(second.rows.length, 2);
  assert.equal(second.next, null);
  assert.match(paths[1], /sort=updated_at&cursor=fixture-runs-8&limit=50/);
  await assert.rejects(createClient(async () => { throw new TypeError('network'); }).list({}), /无法连接/);
});

test('sealed tail uses contiguous seq, preserves distinct samples at one step and never fills null with zero', async () => {
  const client = createClient(mock({ kind: 'replay' }));
  const ledger = createLedger();
  const seen = [];
  let done = false;
  while (!done) {
    seen.push(ledger.after);
    const page = await client.events('R7', 'A2', ledger.after);
    ({ done } = ledger.append(page));
    assert.ok(seen.length <= 6);
    if (seen.length === 1) assert.deepEqual(ledger.events.map((event) => event.seq), [1]);
  }
  assert.deepEqual(seen, [0, 1, 9, 17]);
  assert.equal(ledger.events.length, 20);
  assert.equal(ledger.events[1].value, 0.62);
  assert.equal(ledger.events[2].value, 0.71);
  assert.equal(ledger.events[3].value, null);
  assert.equal(ledger.events[10].value, 0);
  const sets = chartSeries(ledger.events);
  assert.deepEqual(chartSegments(sets[0].rows).map((group) => group.map((row) => row.step)),
    [[42], [44, 46, 46], [52, 55, 58]]);
  assert.deepEqual(chartSegments(sets[1].rows).map((group) => group.map((row) => row.step)), [[42, 48], [58]]);
  assert.ok(!sets.flatMap((set) => set.rows).some((event) => event.seq === 20));
});

test('training throughput keeps the reported basis and separates incompatible series', async () => {
  const body = structuredClone(fixtureReply('/api/v1/runs/R7/attempts/A2/events?after_seq=0').body);
  const sample = { ...body.events[0], kind: 'metric', global_step: 7, phase: 'train', value: 12,
    metric: 'training_throughput', unit: 'token/s', stat: 'step', timing_scope: 'end_to_end',
    stat_object: 'loss_completion_tokens', denominator: 'second' };
  body.events = [{}, { metric: 'throughput' }, { stat_object: 'tokens' }, { denominator: 'minute' },
    { stat_object: null, denominator: null, timing_scope: null, stat: null }]
    .map((fields, i) => ({ ...sample, ...fields, seq: i + 1 }));
  const { events } = await createClient(async () => response(body)).events('R7', 'A2', 0);
  const groups = chartSeries(events).filter((chart) => chart.rows.length);
  assert.deepEqual(groups.map((chart) => chart.rows.map((row) => row.seq)), [[1], [2], [3], [4], [5]]);
  assert.equal(statScope(groups[0]), '按步 / 端到端');
  assert.equal(statDetails(events[0]), '计入损失的有效 completion token / 秒');
  assert.equal(statScope(groups.at(-1)), '');
  assert.equal(statDetails(events.at(-1)), '');
});

test('chart ticks distinguish nearby readings and phase labels preserve unrecognized codes', () => {
  const ticks = [0, 3.32e-6, 3.33e-6, 3.34e-6];
  assert.deepEqual(axisLabels(ticks).map(Number), ticks);
  assert.equal(phaseName('warmup_8'), '预热 / 输入档 8');
  assert.equal(phaseName('measured_16'), '计时 / 输入档 16');
  assert.equal(phaseName('measured_custom'), 'measured_custom');
});

test('event conflicts are atomic, and a 410 can restart at the retained lower bound', async () => {
  const client = createClient(mock());
  const ledger = createLedger();
  ledger.append(await client.events('R8', 'X1', 0));
  const next = await client.events('R8', 'X1', 1);
  assert.throws(() => ledger.append(next), /同键冲突/);
  assert.deepEqual(ledger.events.map((event) => event.seq), [1]);
  let bounds;
  await assert.rejects(client.events('R9', 'G1', 0), (error) => {
    bounds = { retainedFrom: error.firstAvailable, lastSeq: error.lastSeq };
    return error.status === 410 && bounds.retainedFrom === 4 && bounds.lastSeq === 5;
  });
  const replay = createLedger(bounds);
  assert.equal(replay.append(await client.events('R9', 'G1', replay.after)).done, false);
  assert.equal(replay.after, 4);
  assert.equal(replay.append(await client.events('R9', 'G1', replay.after)).done, true);
  assert.equal(replay.gap, 3);
  assert.deepEqual(replay.events.map((event) => event.seq), [4, 5]);
});

test('group queries choose the most recent matching round and retain all rounds under a separate cursor', async () => {
  const client = createClient(mock());
  const found = await client.list({ groupBy: 'task', q: 'R1', sort: 'updated_at' });
  const vision = found.rows.find((row) => row.taskId === 'vision-fixture');
  assert.equal(vision.runId, 'R1');
  assert.equal(vision.runCount, 2);
  const first = await client.list({ taskId: 'vision-fixture' });
  assert.equal(first.rows[0].runId, 'R4');
  const second = await client.list({ taskId: 'vision-fixture', cursor: first.next });
  assert.equal(second.rows[0].runId, 'R1');
  assert.equal(second.next, null);
  await assert.rejects(client.list({ groupBy: 'task', cursor: first.next }), { status: 410 });
  const train = await client.list({ groupBy: 'task', type: 'training' });
  assert.equal(new Set(train.rows.map(groupKey)).size, 3);
  assert.equal(train.rows.filter((row) => row.taskName === 'GRPO 训练').length, 2);
  assert.notEqual(groupKey({ runId: 'same' }), groupKey({ runId: 'same', taskId: 'same' }));
});

test('a sealed page with an internal gap stays open until the hole is resolved', () => {
  const ledger = createLedger();
  assert.equal(ledger.append({ first: 1, last: 3, sealed: true, more: false, events: [{ seq: 1 }, { seq: 3 }] }).done, false);
  assert.equal(ledger.pending, true);
  assert.equal(ledger.after, 1);
  assert.equal(ledger.append({ first: 1, last: 3, sealed: true, more: false, events: [{ seq: 2 }] }).done, true);
  assert.equal(ledger.after, 3);
});

test('an aborted transport result cannot pin a client to an obsolete source', async () => {
  const controller = new AbortController();
  let kind = 'simulated';
  const client = createClient(async (path) => {
    if (kind === 'simulated') controller.abort();
    return mock({ kind })(path);
  });
  await assert.rejects(client.list({}, controller.signal), { name: 'AbortError' });
  kind = 'replay';
  assert.equal((await client.list({})).kind, 'replay');
});

test('simulated heartbeat thresholds preserve boundaries and unknowns', () => {
  const sample = '2026-06-18T09:41:00Z';
  const time = Date.parse(sample);
  assert.equal(simulatedFreshness(sample, time + 30_000), 'fresh');
  assert.equal(simulatedFreshness(sample, time + 30_001), 'stale');
  assert.equal(simulatedFreshness(sample, time + 60_000), 'stale');
  assert.equal(simulatedFreshness(sample, time + 60_001), 'disconnected');
  assert.equal(simulatedFreshness(null, time), 'unknown');
});

test('tree snapshots use the complete public key, seconds and only verified pairs', async () => {
  const task = '~space:t%7';
  const node = { node_id: 'leaf', parent_node_id: 'base', source_node_id: 'peer', created_at: 0.125,
    gain_unit: 'ratio', gain_vs_root: 0, run_id: 'round', private_field: 'PRIVATE_FIELD_SENTINEL' };
  const body = { schema_version: 'v0', data_kind: 'replay', task_id: task, has_tree: true,
    tree: { version: 'optimization-tree-v1', tree_id: 'tree', snapshot_cursor: 0, nodes: [node] } };
  const client = createClient(async path => {
    assert.equal(path, '/api/v1/tasks/~space%3At%257/optimization-tree');
    return response(body);
  });
  const { tree, acceptanceEligible } = await client.tree(task);
  assert.equal(acceptanceEligible, false);
  const [first] = tree.nodes;
  assert.equal(first.created, '1970-01-01T00:00:00.125Z');
  assert.equal(first.vsRoot, 0);
  assert.equal(first.vsParent, null);
  assert.equal(first.rollback, null);
  assert.equal(first.parentId, 'base');
  assert.deepEqual(first.runs, []);
  assert.doesNotMatch(JSON.stringify(tree), /PRIVATE_FIELD_SENTINEL/);
  node.attempt_id = 'attempt';
  const bound = nextTree(tree, (await client.tree(task)).tree);
  assert.deepEqual(bound.nodes[0].runs, [{ runId: 'round', attemptId: 'attempt', linked: true }]);
  assert.equal(nextTree(bound, (await client.tree(task)).tree), bound);
  body.task_id = 'other';
  await assert.rejects(client.tree(task), /所选任务不匹配/);
  body.data_kind = 'live';
  await assert.rejects(client.tree(task), /来源不一致/);
});

test('snapshot mode uses the fixed read-only path without caching or following redirects', async t => {
  const fetch = t.mock.method(globalThis, 'fetch', async (path, init) => {
    assert.equal(path, '/monitor-snapshot.js');
    assert.equal(init.method, 'GET');
    assert.equal(init.cache, 'no-store');
    assert.equal(init.redirect, 'error');
    assert.equal(init.credentials, 'same-origin');
    return response({}, 404);
  });
  const client = createClient(undefined, 'live');
  assert.equal(await client.snapshotMode('task', { id: 'branches', snapshot: 1 }), null);
  assert.equal(fetch.mock.callCount(), 1);
});

test('snapshot modes require a single exact record for this live task, tree and cursor', async () => {
  const tree = { key: 'key', id: 'branches', snapshot: 0 };
  const mode = { version: 'monitor-snapshot-v1', task_id: 'task/one', tree_id: tree.id, snapshot_cursor: 0,
    trial_only: true, mode: 'last_snapshot', revision: 1,
    event_at: '2025-06-30T23:00:00.000Z', confirmed_at: '2025-07-01T00:00:00.000Z' };
  let reply;
  const client = createClient(async path => {
    assert.equal(path, '/monitor-snapshot.js');
    return reply;
  }, 'live');
  const read = () => client.snapshotMode(mode.task_id, tree);
  const valid = { mode: mode.mode, trial: true, eventAt: mode.event_at, revision: 1 };
  reply = response([mode]);
  assert.deepEqual(await read(), valid);
  for (const change of [{ version: 'future' }, { task_id: 'one' }, { tree_id: 'other' }, { snapshot_cursor: '0' },
    { snapshot_cursor: 1 }, { trial_only: 1 }, { revision: 0 }, { revision: 1.1 }, { revision: 2 ** 53 },
    { mode: 'running' }, { event_at: '2025-02-29T23:00:00.000Z' }, { confirmed_at: '2025-07-01T00:00:00Z' },
    { confirmed_at: undefined }, { extra: true }]) {
    reply = response([{ ...mode, ...change }]);
    assert.equal(await read(), null);
  }
  for (const body of [[], [mode, mode], mode, [null], 'not an array']) {
    reply = response(body);
    assert.equal(await read(), null);
  }
  reply = Object.defineProperty(response([mode]), 'redirected', { value: true });
  assert.equal(await read(), null);
  for (const status of [401, 403]) {
    reply = response({}, status);
    await assert.rejects(read, { status });
  }
  for (const kind of ['simulated', 'replay']) {
    const other = createClient(() => assert.fail('unexpected mode request'), kind);
    assert.equal(await other.snapshotMode(mode.task_id, tree), null);
  }
});

test('snapshot mode revision advances separately from details and survives frame changes', async () => {
  const tree = { key: 'one', id: 'tree', snapshot: 3 };
  const value = { version: 'monitor-snapshot-v1', task_id: 'task', tree_id: tree.id, snapshot_cursor: 3,
    mode: 'last_snapshot', trial_only: false, revision: 4,
    event_at: '2025-02-02T01:00:00.007Z', confirmed_at: '2025-02-02T01:10:00.000Z' };
  const client = createClient(async () => response([value]), 'live');
  const read = () => client.snapshotMode('task', tree);
  assert.equal((await read()).trial, false);
  value.mode = 'refreshing';
  assert.equal(await read(), null);
  value.revision++;
  assert.equal((await read()).mode, 'refreshing');
  tree.detailRevision = 2;
  assert.equal((await read()).mode, 'refreshing');
  tree.snapshot++;
  assert.equal(await read(), null);
  value.snapshot_cursor++;
  value.revision--;
  assert.equal(await read(), undefined);
  value.revision += 2;
  value.mode = 'unknown';
  assert.equal((await read()).mode, 'unknown');
});

test('snapshot mode rejects a stale first read and a superseded request cannot advance its floor', async () => {
  const tree = { key: 'one', id: 'tree', snapshot: 1 };
  const value = { version: 'monitor-snapshot-v1', task_id: 'task', tree_id: tree.id, snapshot_cursor: 1,
    mode: 'refreshing', trial_only: true, revision: 1,
    event_at: '2025-01-10T00:00:00.000Z', confirmed_at: '2025-01-10T00:10:00.000Z' };
  let deliver;
  const delayed = new Promise(resolve => { deliver = resolve; });
  const client = createClient(async (_, signal) => signal ? delayed : response([value]), 'live');
  const read = signal => client.snapshotMode('task', tree, signal, 2);
  assert.equal(await read(), undefined);
  const request = new AbortController();
  const old = read(request.signal);
  request.abort();
  value.revision = 2;
  assert.equal((await read()).mode, 'refreshing');
  deliver(response([{ ...value, revision: 4, mode: 'last_snapshot' }]));
  await assert.rejects(old, { name: 'AbortError' });
  value.revision++;
  assert.equal((await read()).revision, 3);
});

test('only the snapshot boundary advances a whole tree, independent of the event page', async () => {
  const tree = { version: 'optimization-tree-v1', tree_id: 'tree', cursor: 2, nodes: [{ node_id: 'before' }] };
  const client = createClient(async () => response({
    schema_version: 'v0', data_kind: 'simulated', task_id: 'subject', has_tree: true, tree,
  }));
  const read = async () => (await client.tree('subject')).tree;
  await assert.rejects(read(), /快照版本/);
  tree.snapshot_cursor = 4;
  const older = await read();
  tree.snapshot_cursor++;
  tree.nodes = [{ node_id: 'after' }];
  const current = nextTree(older, await read());
  assert.deepEqual(current.nodes.map(node => node.id), ['after']);
  assert.equal(nextTree(current, older), current);
  tree.cursor++;
  assert.equal(nextTree(current, await read()), current);
  tree.tree_id = 'another';
  const foreign = await read();
  assert.throws(() => nextTree(current, foreign), /绑定已变化/);
});

test('tree detail withdrawals survive lower revisions, navigation and same-version relinking', async () => {
  const node = { node_id: 'item', score: 0 };
  const tree = { version: 'optimization-tree-v1', tree_id: 'tree', snapshot_cursor: 3, nodes: [node] };
  const client = createClient(async () => response({
    schema_version: 'v0', data_kind: 'simulated', task_id: 'task', has_tree: true, tree,
  }));
  const read = async () => (await client.tree('task')).tree;
  const versions = new Map();
  const original = await read();
  assert.equal(original.detailRevision, 0);
  for (const invalid of [null, -1, 0.5, '2', false]) {
    tree.detail_revision = invalid;
    await assert.rejects(read(), /明细版本无效/);
  }
  tree.detail_revision = 1;
  node.detail = { score: { value: 0, unit: 'ms' } };
  const late = nextTree(original, await read(), versions);
  assert.equal(late.nodes[0].detail.score.value, 0);
  tree.detail_revision++;
  node.detail = null;
  const removed = nextTree(late, await read(), versions);
  assert.equal(removed.nodes[0].detail, null);
  assert.equal(removed.nodes[0].score, 0);
  assert.equal(nextTree(removed, late), removed);
  assert.throws(() => nextTree(null, late, versions), /过期/);
  assert.deepEqual(versions.get(removed.key), { snapshot: 3, detailRevision: 2 });
  Object.assign(node, { run_id: 'run', attempt_id: 'attempt' });
  const linked = nextTree(removed, await read(), versions);
  assert.equal(linked.nodes[0].runs.length, 1);
  assert.equal(linked.nodes[0].detail, null);
  tree.detail_revision++;
  const advanced = nextTree(linked, await read(), versions);
  assert.equal(advanced.detailRevision, 3);
  assert.equal(nextTree(advanced, linked), advanced);
  tree.snapshot_cursor++;
  tree.detail_revision = 0;
  const updated = nextTree(advanced, await read(), versions);
  assert.equal(updated.snapshot, 4);
  assert.equal(nextTree(updated, advanced), updated);
  assert.equal(nextTree(null, original, new Map()), original);
  // A new detail revision replaces the complete projection, even when the
  // tree itself has not advanced. Never carry a missing field across.
  node.detail = { measurement: { value: 0, unit: 'ms' }, conclusion: 'unevaluated' };
  tree.detail_revision = 1;
  const measured = nextTree(updated, await read(), versions);
  tree.detail_revision = 2;
  node.detail = { measurement: { value: 1, unit: 'ms' } };
  const replaced = nextTree(measured, await read(), versions);
  assert.equal(replaced.nodes[0].detail.measurement.value, 1);
  assert.equal(replaced.nodes[0].detail.conclusion, null);
  assert.equal(nextTree(replaced, measured, versions), replaced);
});

test('continuous tree separates branch stop, pending counts and budget without free text', async () => {
  const loop = { version: 'continuous-v1', phase: 'reconcile', reason: 'unknown', round: 1,
    unresolved_runs: 0, unresolved_model_calls: 2, private: 'UNLISTED' };
  const node = { node_id: 'point', analysis: { decision: 'stop', findings: 'UNLISTED', next_steps: 'UNLISTED' },
    hypothesis: 'UNLISTED', change_summary: 'UNLISTED', failure_reason: 'UNLISTED' };
  const tree = { version: 'optimization-tree-v1', tree_id: 'tree', snapshot_cursor: 2, state: 'stopped',
    loop, nodes: [node], budget: { nodes: 0, wall_seconds: 3.5, extra: 'UNLISTED' } };
  const client = createClient(async () => response({
    schema_version: 'v0', data_kind: 'simulated', task_id: 'subject', has_tree: true, tree,
  }));
  const read = async () => (await client.tree('subject')).tree;
  const first = await read();
  assert.doesNotMatch(JSON.stringify(first), /UNLISTED/);
  assert.equal(first.nodes[0].stopped, true);
  assert.equal(first.loop.unresolvedRuns, 0);
  assert.equal(first.loop.unresolvedCalls, 2);
  assert.equal(first.loop.budget.nodes, 0);
  assert.equal(first.loop.budget.model_calls, null);
  Object.assign(loop, { unresolved_runs: -1, unresolved_model_calls: null, phase: 'UNLISTED', reason: 'UNLISTED' });
  const unknown = await read();
  assert.equal(unknown.loop.unresolvedRuns, null);
  assert.equal(unknown.loop.unresolvedCalls, null);
  assert.equal(unknown.loop.phase, 'unknown');
  assert.equal(unknown.loop.reason, 'unknown');
  loop.version = 'unsupported';
  await assert.rejects(read(), /持续状态版本/);
});

test('continuous snapshots retain the first wall observation on relink and reject stale state', async () => {
  const node = { node_id: 'point' };
  const tree = { version: 'optimization-tree-v1', tree_id: 'tree', snapshot_cursor: 1, state: 'running',
    loop: { version: 'continuous-v1', phase: 'working' }, nodes: [node], budget: { wall_seconds: 10 } };
  const client = createClient(async () => response({
    schema_version: 'v0', data_kind: 'simulated', task_id: 'subject', has_tree: true, tree,
  }));
  const read = async () => (await client.tree('subject')).tree;
  const older = await read();
  tree.snapshot_cursor++;
  tree.state = 'stopped';
  Object.assign(tree.loop, { phase: 'reconcile', unresolved_runs: 1 });
  const stopped = nextTree(older, await read());
  assert.equal(nextTree(stopped, older), stopped);
  tree.budget.wall_seconds = 0;
  assert.equal(nextTree(stopped, await read()), stopped);
  Object.assign(node, { run_id: 'run', attempt_id: 'attempt' });
  const bound = nextTree(stopped, await read());
  assert.equal(bound.nodes[0].runs.length, 1);
  assert.equal(bound.loop, stopped.loop);
  assert.equal(bound.loop.budget.wall_seconds, 10);
  assert.equal(nextTree(bound, stopped), bound);
  node.attempt_id = 'other';
  const changedPair = await read();
  assert.throws(() => nextTree(bound, changedPair), /运行绑定不一致/);
  node.attempt_id = 'attempt';
  tree.budget.model_calls = 0;
  const conflict = await read();
  assert.throws(() => nextTree(stopped, conflict), /同一快照/);
  delete tree.budget.model_calls;
  tree.loop.unresolved_runs = 0;
  const changed = await read();
  assert.throws(() => nextTree(bound, changed), /同一快照/);
  tree.snapshot_cursor++;
  tree.loop.phase = 'stopped';
  const cleared = nextTree(bound, await read());
  assert.equal(cleared.state, 'stopped');
  assert.equal(cleared.loop.unresolvedRuns, 0);
  tree.snapshot_cursor++;
  tree.state = 'running';
  tree.loop.phase = 'working';
  assert.equal(nextTree(cleared, await read()).state, 'running');
});

test('no tree and unsupported API preserve rounds, unknown tasks fail, late responses abort', async () => {
  const header = { schema_version: 'v0', data_kind: 'simulated' };
  const read = (payload, status) => createClient(async () => response({ ...header, ...payload }, status),
    header.data_kind).tree('subject');
  assert.equal((await read({ has_tree: false, task_id: 'subject', tree: null }, 200)).tree, null);
  assert.equal((await read({ error: { code: 'route_not_found' } }, 404)).unsupported, true);
  await assert.rejects(read({ error: { code: 'task_not_found' } }, 404), { status: 404 });
  const controller = new AbortController();
  let deliver;
  const client = createClient(() => new Promise(resolve => { deliver = resolve; }));
  const pending = client.tree('subject', controller.signal);
  controller.abort();
  deliver(response({ ...header, has_tree: false, task_id: 'subject', tree: null }));
  await assert.rejects(pending, { name: 'AbortError' });
});

test('the task collection retains zero rounds, service order, match, total and task time', async () => {
  const updated_at = '2026-01-01T00:00:12.345678Z';
  const zero = { task_id: 't:0', task_name: null, data_kind: 'replay', updated_at: null,
    has_tree: true, run_count: 0, latest_run: null };
  const task = { ...zero, task_id: 't:1', has_tree: false, task_name: 'Batch', updated_at, run_count: 3,
    latest_run: { run_id: 'matched', attempt_id: 'attempt', task_id: 't:1', updated_at: null } };
  const body = { schema_version: 'v0', data_kind: 'replay', items: [zero, task], next_cursor: 'next' };
  const query = { discover: true, groupBy: 'task', q: 't:', cursor: 'page', taskCursor: true };
  const client = createClient(async path => {
    const url = new URL(path, 'http://127.0.0.1');
    assert.equal(url.pathname, '/api/v1/tasks');
    assert.equal(url.searchParams.has('group_by'), false);
    assert.equal(url.searchParams.get('q'), query.q);
    assert.equal(url.searchParams.get('cursor'), query.cursor);
    return response(body);
  });
  const { rows, next } = await client.list(query);
  assert.equal(next, 'next');
  assert.deepEqual(rows.map(t => [t.taskId, t.runCount, t.hasTree, t.runId, t.updatedAt]),
    [['t:0', 0, true, undefined, null], ['t:1', 3, false, 'matched', updated_at]]);
  task.latest_run.task_id = zero.task_id;
  await assert.rejects(client.list(query), /匹配轮/);
  body.items = [zero, zero];
  await assert.rejects(client.list(query), /重复标识/);
  zero.data_kind = 'live';
  await assert.rejects(client.list(query), /来源/);
});

test('only an explicit unsupported task route permits grouped fallback, never a task cursor', async () => {
  const header = { schema_version: 'v0', data_kind: 'simulated' };
  const query = { groupBy: 'task', discover: true };
  const paths = [];
  let answer;
  const read = (options = {}) => createClient(async path => {
    paths.push(path);
    if (path.startsWith('/api/v1/runs?')) return mock()(path);
    if (!answer) throw new Error('offline');
    return answer;
  }).list({ ...query, ...options });
  await assert.rejects(read(), /无法连接/);
  for (answer of [response({}, 404), response(header, 503), response({ ...header, items: null })]) {
    await assert.rejects(read());
  }
  answer = response({ ...header, items: [], next_cursor: null });
  assert.deepEqual((await read()).rows, []);
  const unsupported = () => response({ ...header, error: { code: 'route_not_found' } }, 404);
  answer = unsupported();
  await assert.rejects(read({ taskCursor: true, cursor: 'collection' }), { status: 410 });
  assert.ok(paths.every(path => path.startsWith('/api/v1/tasks?')));
  answer = unsupported();
  assert.ok((await read()).rows.length);
  assert.match(paths.at(-1), /runs\?.*group_by=task/);
});

test('direct task lookup uses the full public key independently of display and list filters', async () => {
  const id = '~public:%2F / 实验';
  const item = { task_id: id, task_name: '同名', data_kind: 'simulated', run_count: 0, has_tree: true, latest_run: null };
  const body = { schema_version: 'v0', data_kind: 'simulated', items: [item], next_cursor: null };
  const client = createClient(async path => {
    assert.equal(path, '/api/v1/tasks?' + new URLSearchParams({ task_id: id }));
    return response(body);
  });
  assert.equal((await client.task(id)).row.taskId, id);
  body.items = [];
  assert.equal((await client.task(id)).row, undefined);
  body.items = [{ ...item, task_id: 'different' }];
  await assert.rejects(client.task(id), /地址不一致/);
  const old = createClient(mock());
  assert.equal((await old.task('vision-fixture')).row.taskId, 'vision-fixture');
  assert.equal((await old.task('同名')).row, undefined);
});

test('bounded tree levels allow paging, folding and keeping the selected path visible', () => {
  const root = { id: 'base' };
  const peers = Array.from({ length: 25 }, (_, i) => ({ id: String(i) }));
  const children = new Map([[root.id, peers], ['17', [{ id: 'last' }]]]);
  const path = new Set([root.id, '17', 'last']);
  for (let slots = 1; slots <= 6; slots++) {
    const visible = layout(root, children, slots, new Set(), new Map(), path);
    assert.equal(visible[2][0].node.id, 'last');
    for (const row of visible) {
      assert.ok(row.length <= slots);
      assert.ok(row.every(({ left, span }) => left >= 0 && span >= 1 && left + span <= slots));
    }
    const found = new Set();
    for (let i = 0; i < peers.length; i += slots) {
      const pages = new Map([[root.id, peers[i].id]]);
      layout(root, children, slots, new Set(), pages, new Set())[1].forEach(item => found.add(item.node));
    }
    assert.equal(found.size, peers.length);
  }
  assert.equal(layout(root, children, 3, new Set([root.id]), new Map(), path).length, 1);
});

test('reviewed node detail may arrive later but cannot migrate between snapshots', async () => {
  const node = { node_id: 'item', score: 2, execution_state: 'succeeded' };
  const tree = { version: 'optimization-tree-v1', tree_id: 'tree', snapshot_cursor: 7, nodes: [node] };
  const client = createClient(async () => response({
    schema_version: 'v0', data_kind: 'simulated', task_id: 'task', has_tree: true, tree,
  }));
  const read = async () => (await client.tree('task')).tree;
  const base = await read();
  node.detail = { optimization_point: '公开字段', change_summary: 'Withheld', conclusion: 'unevaluated',
    score: { value: 3, unit: 'ms' }, measurement: { value: 0, unit: 'ms' },
    change_vs_parent: { value: 1 }, failure_reason: 'PRIVATE_FIELD_SENTINEL', private: 'PRIVATE_FIELD_SENTINEL' };
  const late = nextTree(base, await read());
  const detail = late.nodes[0].detail;
  assert.equal(detail.point, '公开字段');
  assert.equal(detail.change, null);
  assert.equal(detail.score, null);
  assert.deepEqual(detail.measurement, { value: 0, unit: 'ms' });
  assert.equal(detail.parent, null);
  assert.doesNotMatch(JSON.stringify(late), /PRIVATE_FIELD_SENTINEL/);
  node.detail.optimization_point = '不同明细';
  const conflict = await read();
  assert.throws(() => nextTree(late, conflict), /节点明细不一致/);
  node.detail = null;
  assert.equal(nextTree(late, await read()).nodes[0].detail, null);
  node.execution_state = 'failed';
  node.parent_node_id = 'base';
  node.detail = {
    plan: { phase: 'planned', stage: '结果汇总', change: '拆分操作', purpose: '降低延迟' },
    measurement: { value: 1, unit: 'PRIVATE_FIELD_SENTINEL' }, failure_reason: 'below_speedup_threshold',
  };
  const planned = await read();
  assert.equal(planned.nodes[0].detail.failure, null);
  assert.doesNotMatch(JSON.stringify(planned), /PRIVATE_FIELD_SENTINEL/);
  const plan = node.detail.plan;
  const score = { value: 2, unit: '1' };
  node.detail = { score };
  const scored = await read();
  node.detail = { plan, score };
  const both = await read();
  for (const first of [planned, scored]) {
    const current = nextTree(first, both).nodes[0].detail;
    assert.deepEqual(current.score, score);
    assert.equal(current.plan.purpose, plan.purpose);
  }
  for (const invalid of [{ stage: null }, { phase: 'applied' }, { purpose: [plan.purpose] },
    { stage: plan.stage + ' ' }, { change: plan.stage }, { extra: true }]) {
    node.detail.plan = { ...plan, ...invalid };
    const rejected = (await read()).nodes[0].detail;
    assert.equal(rejected.plan, null);
    assert.deepEqual(rejected.score, score);
  }
  node.detail.plan = plan;
  node.parent_node_id = null;
  assert.equal((await read()).nodes[0].detail.plan, null);
  tree.snapshot_cursor++;
  delete node.detail;
  const current = nextTree(late, await read());
  assert.equal(current.nodes[0].detail, null);
  assert.equal(nextTree(current, late), current);
});
