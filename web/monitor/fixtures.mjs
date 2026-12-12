import { simulatedFreshness } from './data.mjs';

const snapshot = '2026-06-18T09:41:30Z';
const stamp = (minutes, seconds = 0) => `2026-06-18T09:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}Z`;
const window = (start, end) => ({ start, end });
const progress = (current, total, unit) => ({ current, total, unit });

function row(run, attempt, fields) {
  const item = {
    run_id: run, attempt_id: attempt, type: 'inference', model: 'Qwen3-4B', modality: 'text',
    mode: 'trial_batch', status: 'succeeded', phase: 'completed', gpu_ids: [0],
    started_at: stamp(20), updated_at: stamp(39), finished_at: stamp(39),
    progress: progress(null, null, null), last_sample_at: null,
    optimization_result: 'unevaluated', failure_reason: null, ...fields,
  };
  item.freshness ??= item.finished_at ? 'ended' : item.last_sample_at
    ? simulatedFreshness(item.last_sample_at, Date.parse(snapshot)) : 'no_telemetry';
  return item;
}

function evt(run, attempt, seq, timestamp, kind, fields = {}) {
  return { run_id: run, attempt_id: attempt, seq, timestamp_utc: timestamp, source: 'fixture', kind, ...fields };
}

function train(attempt, seq, step, metric, value, options = {}) {
  return evt('R7', attempt, seq, stamp(attempt === 'A1' ? 30 : 40, seq), 'metric', {
    global_step: step, metric, value, unit: '1', phase: 'train', ...options,
  });
}

const a2 = row('R7', 'A2', {
  type: 'training', model: 'Qwen3-4B / GRPO', mode: 'training',
  task_id: 'train-grpo', task_name: 'GRPO 训练',
  status: 'running', phase: 'train', gpu_ids: [0, 1], started_at: stamp(39, 44),
  updated_at: stamp(41, 27), finished_at: null, last_sample_at: stamp(40, 50),
  progress: progress(58, null, '步'), resumed_from: { attempt_id: 'A1', global_step: 40 },
});

const a1 = row('R7', 'A1', {
  ...a2, attempt_id: 'A1', started_at: stamp(18), updated_at: stamp(31), finished_at: stamp(31),
  status: 'failed', freshness: 'ended', last_sample_at: stamp(30, 8), phase: 'train',
  progress: progress(40, null, '步'), resumed_from: null,
  failure_reason: { reason: '模拟：写入检查点后进程退出。', raw_status: 'worker_exited', retryable: true },
});

const current = [
  a2,
  row('R6', 'B1', { updated_at: stamp(41, 8), finished_at: stamp(41, 8), last_sample_at: stamp(41, 6),
    progress: progress(64, 64, '请求'), optimization_result: { status: 'failed', raw_code: 'JUDGE_FAIL', reason: '模拟：判定引用记录未通过。' } }),
  row('R5', 'C1', { mode: 'formal_serving', status: 'running', phase: 'serving', gpu_ids: [2],
    updated_at: stamp(41, 2), finished_at: null, last_sample_at: stamp(41, 1), progress: progress(120, null, '请求') }),
  row('R4', 'V1', { model: 'YOLO26n', modality: 'vision', task_id: 'vision-fixture', task_name: '视觉吞吐试验',
    gpu_ids: [3], updated_at: stamp(40, 56), finished_at: stamp(40, 56), last_sample_at: stamp(40, 55),
    upstream_meta: { speedup: 1.18, timing_scope: 'gpu_forward' }, progress: progress(96, 96, '图像') }),
  row('R3', 'T2', { status: 'queued', phase: 'queued', gpu_ids: [], started_at: null,
    updated_at: stamp(40, 49), finished_at: null, progress: progress(0, null, '请求') }),
  row('R2', 'D1', { status: 'running', phase: 'inference', gpu_ids: [1], updated_at: stamp(40, 36),
    finished_at: null, last_sample_at: stamp(40, 29), progress: progress(12, 50, '请求') }),
  row('R9', 'G1', { type: 'training', model: 'Qwen3-4B / GRPO', mode: 'training',
    task_id: 'train-grpo', task_name: 'GRPO 训练',
    updated_at: stamp(40, 14), finished_at: stamp(40, 14), last_sample_at: stamp(40, 12),
    progress: progress(14, null, '步') }),
  row('R8', 'X1', { type: 'training', model: 'Qwen3-4B / GRPO', mode: 'training', status: 'failed',
    phase: 'train', updated_at: stamp(39, 45), finished_at: stamp(39, 45), last_sample_at: stamp(39, 38),
    failure_reason: { code: 'collector_conflict', reason: '模拟：采集端出现重复序号。', retryable: false },
    progress: progress(2, null, '步') }),
  row('R1', 'H1', { model: 'YOLO26n', modality: 'vision', task_id: 'vision-fixture', task_name: '视觉吞吐试验',
    status: 'cancelled', phase: 'cancelled',
    updated_at: stamp(38, 40), finished_at: stamp(38, 40) }),
  row('R10', 'K1', { type: 'training', model: 'Qwen3-4B / GRPO', mode: 'training', phase: 'completed',
    task_id: 'train-grpo-other', task_name: 'GRPO 训练',
    updated_at: stamp(37, 25), finished_at: stamp(37, 25), progress: progress(0, null, '步') }),
];

const t1 = row('R3', 'T1', {
  status: 'failed', phase: 'inference', updated_at: stamp(39, 10), finished_at: stamp(39, 10),
  last_sample_at: stamp(39, 8), failure_reason: { reason: '模拟：输入批次读取失败。', status: 'input_read_error', retryable: true },
});

const runs = new Map(current.map((item) => [item.run_id, { item, attempts: [item] }]));
runs.get('R7').attempts.push(a1);
runs.get('R3').attempts.push(t1);
const metric = (run, attempt, seq, timestamp, metric, value, unit, extras) =>
  evt(run, attempt, seq, timestamp, 'metric', { metric, value, unit, ...extras });

const batchWindow = window(stamp(40, 52), stamp(41, 6));
const onlineWindow = window(stamp(39, 1), stamp(41, 1));
const forwardWindow = window(stamp(40, 45), stamp(40, 55));
const batch = { timing_scope: 'offline_batch', window: batchWindow };
const online = { timing_scope: 'online_request', window: onlineWindow };
const forward = { timing_scope: 'gpu_forward', window: forwardWindow };

const events = new Map([
  ['A2', [
    evt('R7', 'A2', 1, stamp(39, 44), 'resume', { global_step: 40, resumed_from: { attempt_id: 'A1' } }),
    train('A2', 2, 42, 'loss', 0.62),
    train('A2', 3, 42, 'loss', 0.71, { phase: 'eval' }),
    train('A2', 4, 43, 'loss', null, { missing_reason: '该步未收到训练损失。' }),
    train('A2', 5, 44, 'loss', 0.58),
    train('A2', 6, 46, 'loss', 0.55),
    train('A2', 7, 46, 'loss', 0.54),
    train('A2', 8, 42, 'learning_rate', 0.000012),
    train('A2', 9, 48, 'learning_rate', 0.00001),
    train('A2', 10, 42, 'throughput', 384, { unit: 'samples/s', stat: 'mean' }),
    train('A2', 11, 46, 'throughput', 0, { unit: 'samples/s', stat: 'mean' }),
    train('A2', 12, 48, 'loss', 0.69, { phase: 'eval' }),
    evt('R7', 'A2', 13, stamp(40, 13), 'gap', { global_step: 50, reason: '模拟：采集器错过该区间。' }),
    train('A2', 14, 52, 'loss', 0.49),
    train('A2', 15, 55, 'loss', 0.46),
    train('A2', 16, 58, 'loss', 0.43),
    train('A2', 17, 58, 'loss', 0.61, { phase: 'eval' }),
    train('A2', 18, 58, 'learning_rate', 0.000008),
    train('A2', 19, 58, 'throughput', 412, { unit: 'samples/s', stat: 'mean' }),
    train('A2', 20, null, 'loss', 0.42),
  ]],
  ['A1', [
    train('A1', 1, 30, 'loss', 0.89),
    train('A1', 2, 35, 'loss', 0.81),
    train('A1', 3, 40, 'loss', 0.76),
    evt('R7', 'A1', 4, stamp(31), 'status', { status: 'failed' }),
  ]],
  ['B1', [
    metric('R6', 'B1', 1, stamp(41, 6), 'batch_latency_ms', 12_840, 'ms', { ...batch, stat: 'median', sample_count: 8 }),
    metric('R6', 'B1', 2, stamp(41, 6), 'output_tok_s', 292.4, 'token/s', { ...batch, stat: 'mean', sample_count: 8 }),
    metric('R6', 'B1', 3, stamp(41, 6), 'ttft_ms', null, 'ms', { ...batch, missing_reason: '离线批处理未记录首 token 时间。' }),
  ]],
  ['C1', [
    metric('R5', 'C1', 1, stamp(41, 1), 'request_latency_ms', 1278, 'ms', { ...online, stat: 'p95', sample_count: 120 }),
    metric('R5', 'C1', 2, stamp(41, 1), 'ttft_ms', 152, 'ms', { ...online, stat: 'p95', sample_count: 120 }),
    metric('R5', 'C1', 3, stamp(41, 1), 'output_tok_s', 88.3, 'token/s', { ...online, stat: 'mean', sample_count: 120 }),
    metric('R5', 'C1', 4, stamp(41, 1), 'failed_requests', 0, 'requests', { ...online, stat: 'count', sample_count: 120 }),
    metric('R5', 'C1', 5, stamp(41, 1), 'timed_out_requests', 0, 'requests', { ...online, stat: 'count', sample_count: 120 }),
    metric('R5', 'C1', 6, stamp(41, 1), 'output_tok_s', 77.6, 'token/s',
      { timing_scope: 'end_to_end', stat: 'mean', sample_count: 40, window: window(stamp(40, 22), stamp(41, 1)) }),
  ]],
  ['V1', [
    metric('R4', 'V1', 1, stamp(40, 55), 'image_count', 96, 'images', { ...forward, stat: 'count', sample_count: 6 }),
    metric('R4', 'V1', 2, stamp(40, 55), 'batch_size', 16, 'images', { ...forward, stat: 'max', sample_count: 6 }),
    metric('R4', 'V1', 3, stamp(40, 55), 'batch_latency_ms', 36.7, 'ms', { ...forward, stat: 'median', sample_count: 6 }),
    metric('R4', 'V1', 4, stamp(40, 55), 'images_s', 436.3, 'images/s', { ...forward, stat: 'mean', sample_count: 6 }),
  ]],
  ['T1', [
    metric('R3', 'T1', 1, stamp(39, 8), 'failed_requests', 1, 'requests', { stat: 'count', sample_count: 1 }),
    evt('R3', 'T1', 2, stamp(39, 10), 'status', { status: 'failed' }),
  ]],
  ['D1', [
    evt('R2', 'D1', 1, stamp(40, 30), 'heartbeat'),
    metric('R2', 'D1', 2, stamp(40, 30), 'output_tok_s', 72.1, 'token/s', { timing_scope: 'offline_batch', stat: 'mean' }),
  ]],
  ['G1', [
    metric('R9', 'G1', 4, stamp(40, 10), 'loss', 0.8, '1', { phase: 'train', global_step: 12 }),
    metric('R9', 'G1', 5, stamp(40, 12), 'loss', 0.75, '1', { phase: 'train', global_step: 14 }),
  ]],
  ['X1', [
    metric('R8', 'X1', 1, stamp(39, 37), 'loss', 0.93, '1', { phase: 'train', global_step: 1 }),
    metric('R8', 'X1', 2, stamp(39, 38), 'loss', 0.88, '1', { phase: 'train', global_step: 2 }),
    metric('R8', 'X1', 2, stamp(39, 38), 'loss', 0.91, '1', { phase: 'train', global_step: 2 }),
  ]],
]);

const lastSeq = (attempt) => (events.get(attempt) ?? []).at(-1)?.seq ?? 0;
const terminal = (item) => Boolean(item.finished_at);
const compare = (left, right) => left < right ? -1 : left > right ? 1 : 0;

export function fixtureReply(path, { kind = 'simulated', empty = false, privateFields = false } = {}) {
  const url = new URL(path, 'http://127.0.0.1');
  const query = url.searchParams;
  const route = url.pathname.split('/').slice(1).map(decodeURIComponent);
  const ok = (body) => ({ status: 200, body: { schema_version: 'v0', data_kind: kind, ...body } });
  const error = (status, body = {}) => ({ status, body });
  if (url.pathname === '/api/v1/tasks') {
    return error(404, { schema_version: 'v0', data_kind: kind, error: { code: 'route_not_found' } });
  }
  if (route.length === 5 && route.slice(0, 3).join('/') === 'api/v1/tasks' && route[4] === 'optimization-tree') {
    return !empty && current.some(item => item.task_id === route[3])
      ? ok({ task_id: route[3], has_tree: false, tree: null }) : error(404);
  }
  if (route.slice(0, 3).join('/') !== 'api/v1/runs') return error(404);

  if (route.length === 3) {
    const search = query.get('q')?.toLowerCase() || '';
    const taskId = query.get('task_id');
    const group = query.get('group_by') === 'task';
    if (taskId && group) return error(400);
    const matched = (empty ? [] : current).filter((item) => {
      return [item.run_id, item.model].some((value) => value.toLowerCase().includes(search))
        && (!taskId || item.task_id === taskId)
        && ['type', 'status', 'freshness'].every((key) => !query.get(key) || item[key] === query.get(key));
    });
    const direction = query.get('sort') === 'updated_at' ? 1 : -1;
    const byRecent = (left, right) => compare(right.updated_at, left.updated_at) || compare(right.run_id, left.run_id);
    let rows = matched;
    if (group) {
      const tasks = Map.groupBy(matched, (item) => JSON.stringify(item.task_id ? ['task', item.task_id] : ['run', item.run_id]));
      rows = [...tasks.values()].map((matches) => {
        const latest = matches.sort(byRecent)[0];
        return { ...latest, run_count: latest.task_id ? current.filter((item) => item.task_id === latest.task_id).length : 1 };
      });
    }
    rows.sort((left, right) => -direction * byRecent(left, right));
    const token = query.get('cursor');
    const scope = group ? 'tasks' : taskId ? `rounds-${encodeURIComponent(taskId)}` : 'runs';
    const prefix = `fixture-${scope}-`;
    const offset = token?.startsWith(prefix) ? Number(token.slice(prefix.length)) : 0;
    if (token && (!token.startsWith(prefix) || !Number.isSafeInteger(offset) || offset < 1 || offset >= rows.length)) return error(410);
    const end = Math.min(offset + (group ? 6 : taskId ? 1 : 8), rows.length);
    return ok({ items: rows.slice(offset, end).map((item) =>
      privateFields ? { ...item, internal_test_marker: 'PRIVATE_FIELD_SENTINEL' } : item),
    next_cursor: end < rows.length ? `${prefix}${end}` : null });
  }

  const run = empty ? null : runs.get(route[3]);
  if (!run) return error(404);
  const publicAttempt = (item) => ({ ...item, last_seq: lastSeq(item.attempt_id) });
  if (route.length === 4) {
    const selected = run.attempts.find((item) => item.attempt_id === (query.get('attempt_id') ?? run.item.attempt_id));
    if (!selected) return error(404);
    return ok({
      summary: run.item, attempts: run.attempts.map(publicAttempt),
      selected_attempt_id: selected.attempt_id, selected: publicAttempt(selected),
      final_result: selected.attempt_id === 'B1' ? { attempt_id: 'B1', reference: 'fixture-judge-R6-B1', code: 'JUDGE_FAIL' } : null,
    });
  }

  if (route.length !== 7 || route[4] !== 'attempts' || route[6] !== 'events') return error(404);
  const item = run.attempts.find((candidate) => candidate.attempt_id === route[5]);
  if (!item) return error(404);
  const after = Number(query.get('after_seq') ?? 0);
  if (!Number.isSafeInteger(after) || after < 0) return error(400);
  const all = events.get(item.attempt_id) ?? [];
  if (item.attempt_id === 'G1' && after < 3) return error(410, { first_available_seq: 4, last_seq: 5 });
  const available = all.filter((event) => event.seq > after);
  let page = available.slice(0, item.attempt_id === 'G1' ? 1 : 8);
  if (item.attempt_id === 'A2' && after === 0) page = [all[2], all[0], all[2]];
  if (item.attempt_id === 'X1' && after === 0) page = [all[0]];
  const next = Math.max(after, ...page.map((event) => event.seq));
  return ok({ events: page, first_available_seq: all[0]?.seq ?? null, last_seq: lastSeq(item.attempt_id),
    next_after_seq: next, has_more: available.length > page.length, sealed: kind === 'replay' || terminal(item) });
}

export function fixtureTransport(options) {
  return async (path, signal) => {
    await new Promise((resolve, reject) => {
      signal?.throwIfAborted();
      const cancel = () => {
        clearTimeout(timer);
        reject(signal.reason);
      };
      const timer = setTimeout(() => {
        signal?.removeEventListener('abort', cancel);
        resolve();
      }, 85);
      signal?.addEventListener('abort', cancel, { once: true });
    });
    const { status, body } = fixtureReply(path, options);
    return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
  };
}
