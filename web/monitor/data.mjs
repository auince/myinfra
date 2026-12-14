const kinds = new Set(['simulated', 'replay', 'live']);
const jobStates = new Set(['queued', 'running', 'succeeded', 'failed', 'cancelled', 'blocked', 'invalid', 'unknown']);
const sampleStates = new Set(['fresh', 'stale', 'disconnected', 'no_telemetry', 'unknown', 'ended']);
const outcomes = new Set(['unevaluated', 'passed', 'failed', 'inconclusive']);
const eventKinds = new Set(['status', 'heartbeat', 'progress', 'metric', 'gap', 'resume']);
const types = new Set(['inference', 'training']);
const modalities = new Set(['text', 'vision']);
const modes = new Set(['trial_batch', 'formal_serving', 'training', 'final_judge']);

export class MonitorError extends Error {
  constructor(message, { status, firstAvailable, lastSeq, protocol = false, mismatch = false } = {}) {
    super(message);
    this.status = status;
    this.firstAvailable = firstAvailable;
    this.lastSeq = lastSeq;
    this.protocol = protocol;
    this.mismatch = mismatch;
  }
}

const obj = (item) => item && typeof item === 'object' && !Array.isArray(item) ? item : {};
const str = (item) => typeof item === 'string' ? item : null;
const code = (item) => str(item) || (Number.isSafeInteger(item) ? String(item) : null);
const num = (item) => Number.isFinite(item) ? item : null;
const uint = (item) => Number.isSafeInteger(item) && item >= 0 ? item : null;
const seq = (item) => uint(item) || null;
const bool = (item) => typeof item === 'boolean' ? item : null;
const utc = (item) => typeof item === 'string' && /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$/.test(item)
  && Number.isFinite(Date.parse(item)) ? item : null;
const allowed = (set, item, fallback = 'unknown') => set.has(item) ? item : fallback;

function check(condition, message = '接口返回的数据格式不符合 v0 约定。', options) {
  if (!condition) throw new MonitorError(message, { protocol: true, ...options });
}

function outcome(value, row) {
  const detail = obj(value);
  const original = str(value) || str(detail.status) || str(detail.result) || str(detail.verdict);
  return {
    status: allowed(outcomes, original, original ? 'unknown' : 'unevaluated'),
    code: code(detail.raw_code) || code(detail.code) || code(row.optimization_result_code)
      || str(obj(row.upstream_meta).raw_verdict) || (original && !outcomes.has(original) ? original : null),
    reason: str(detail.reason) || str(row.optimization_reason),
  };
}

function summary(raw) {
  const row = obj(raw);
  const failure = obj(row.failure_reason);
  const progress = obj(row.progress);
  const resumed = obj(row.resumed_from);
  const upstream = obj(row.upstream_meta);
  const status = str(row.status);
  const judgment = outcome(row.optimization_result, row);
  let failureReason = str(row.failure_reason) || str(failure.reason) || str(failure.message);
  if (status === 'succeeded' && judgment.status === 'failed') {
    judgment.reason ??= failureReason;
    failureReason = null;
  }
  check(str(row.run_id) && str(row.attempt_id), '运行或尝试缺少标识。');
  const gpuIds = Array.isArray(row.gpu_ids)
    ? row.gpu_ids.filter((id) => typeof id === 'string' || Number.isSafeInteger(id)) : [];
  return {
    runId: row.run_id, attemptId: row.attempt_id,
    taskId: str(row.task_id) || null, taskName: str(row.task_name) || null, runCount: seq(row.run_count),
    type: allowed(types, row.type), model: str(row.model),
    modality: allowed(modalities, row.modality),
    mode: allowed(modes, row.mode),
    status: allowed(jobStates, status), rawStatus: code(row.raw_status) || code(failure.raw_status)
      || code(failure.status) || code(failure.code) || (status && !jobStates.has(status) ? status : null),
    phase: str(row.phase), gpuIds,
    startedAt: utc(row.started_at), updatedAt: utc(row.updated_at), finishedAt: utc(row.finished_at),
    progress: { current: num(progress.current), total: num(progress.total), unit: str(progress.unit),
      reason: str(progress.missing_reason) || str(progress.reason) },
    freshness: allowed(sampleStates, row.freshness), lastSampleAt: utc(row.last_sample_at),
    outcome: judgment, failureReason,
    retryable: bool(row.retryable) ?? bool(failure.retryable),
    lastSeq: uint(row.last_seq), engine: str(row.engine) || str(obj(row.identity).engine),
    speedup: num(row.speedup ?? upstream.speedup),
    speedupScope: str(row.timing_scope) || str(upstream.timing_scope),
    resumedFrom: str(resumed.attempt_id) ? { attemptId: resumed.attempt_id, step: uint(resumed.global_step) } : null,
  };
}

function attempt(raw, runId, defaults = {}) {
  const record = obj(raw);
  const fields = { ...obj(record.summary), ...record };
  check(!fields.run_id || fields.run_id === runId, '尝试的运行标识与请求不一致。');
  return summary({ ...defaults, ...fields, run_id: runId });
}

function finalResult(raw, runId, attemptId) {
  if (raw == null) return null;
  if (typeof raw === 'string') return { reference: raw, code: null, reason: null, status: null, verdictConflict: null };
  const detail = obj(raw);
  check((detail.attempt_id == null || detail.attempt_id === attemptId)
    && (detail.run_id == null || detail.run_id === runId), '判定引用属于另一运行或尝试。');
  const primary = str(detail.raw_verdict)?.trim() ? detail.raw_verdict : null;
  const legacy = str(detail.verdict)?.trim() ? detail.verdict : null;
  const verdictConflict = primary && legacy && primary !== legacy ? { primary, legacy } : null;
  return {
    reference: str(detail.reference) || str(detail.ref) || str(detail.result_id) || str(detail.judgment_id)
      || str(detail.judgement_id) || str(detail.decision_id),
    code: verdictConflict ? null : primary ?? legacy ?? code(detail.raw_code) ?? code(detail.code),
    verdictConflict,
    reason: str(detail.reason) || str(detail.note),
    status: allowed(outcomes, detail.optimization_result ?? detail.status ?? detail.result, null),
    speedup: num(detail.speedup),
    requiredSpeedup: num(detail.required_speedup),
  };
}

function event(raw, runId, attemptId) {
  const row = obj(raw);
  check(row.run_id === runId && row.attempt_id === attemptId, '事件属于另一运行或尝试。');
  check(seq(row.seq) && utc(row.timestamp_utc) && str(row.source) && eventKinds.has(row.kind),
    '事件缺少有效的序号、UTC 时间、来源或类型。');
  const window = obj(row.window);
  const resumed = obj(row.resumed_from);
  return {
    runId, attemptId, seq: row.seq, timestamp: row.timestamp_utc, source: row.source, kind: row.kind,
    metric: str(row.metric), value: num(row.value), unit: str(row.unit), phase: str(row.phase),
    step: uint(row.global_step), scope: str(row.timing_scope), stat: str(row.stat),
    statObject: str(row.stat_object), denominator: str(row.denominator),
    windowStart: utc(window.start), windowEnd: utc(window.end), sampleCount: uint(row.sample_count),
    reason: str(row.missing_reason) || str(row.reason), status: str(row.status),
    resumedFrom: str(resumed.attempt_id) || str(row.from_attempt_id),
  };
}

export function groupKey(row) {
  return JSON.stringify(row.taskId ? ['task', row.taskId] : ['run', row.runId]);
}

function listData(raw, { groupBy, taskId }) {
  check(Array.isArray(raw.items) && (raw.next_cursor === null || Boolean(str(raw.next_cursor))));
  const rows = raw.items.map(summary);
  check(new Set(rows.map((row) => row.runId)).size === rows.length, '任务表包含重复的运行标识。');
  if (groupBy === 'task') {
    check(new Set(rows.map(groupKey)).size === rows.length
      && rows.every((row) => row.taskId ? row.runCount !== null : row.runCount === null || row.runCount === 1),
    '任务分组缺少有效的轮数，或包含重复任务。');
  }
  if (taskId) check(rows.every((row) => row.taskId === null || row.taskId === taskId), '响应包含另一任务的运行。');
  return { rows, next: raw.next_cursor };
}

function taskData(raw) {
  check(Array.isArray(raw.items) && (raw.next_cursor === null || Boolean(str(raw.next_cursor))));
  const rows = raw.items.map(item => {
    const task = obj(item);
    check(str(task.task_id) && task.data_kind === raw.data_kind && bool(task.has_tree) !== null
      && uint(task.run_count) !== null, '任务的来源、标识、树状态或轮数无效。');
    const latest = task.latest_run === null ? null : summary(task.latest_run);
    check(task.run_count === 0 ? !latest : latest && (!latest.taskId || latest.taskId === task.task_id),
      '最近匹配轮与任务不一致。');
    return { ...latest, taskId: task.task_id, taskName: str(task.task_name) || null,
      hasTree: task.has_tree, runCount: task.run_count, updatedAt: utc(task.updated_at) };
  });
  check(new Set(rows.map(groupKey)).size === rows.length, '任务列表包含重复标识。');
  return { rows, next: raw.next_cursor, collection: true };
}

function detailData(raw, { runId, attemptId }) {
  const current = summary(raw.summary);
  check(current.runId === runId && Array.isArray(raw.attempts) && str(raw.selected_attempt_id));
  const defaults = (id) => id === current.attemptId ? raw.summary
    : { type: raw.summary.type, modality: raw.summary.modality };
  const attempts = raw.attempts.map((item) => attempt(item, runId, defaults(obj(item).attempt_id)));
  const ids = new Set(attempts.map((item) => item.attemptId));
  const id = raw.selected_attempt_id;
  const record = raw.attempts.find((item) => obj(item).attempt_id === id);
  const selected = attempt(raw.selected, runId, { ...obj(obj(record).summary), ...obj(record), ...defaults(id) });
  check(ids.size === attempts.length && ids.has(current.attemptId) && ids.has(id)
    && selected.attemptId === id && id === (attemptId ?? current.attemptId),
    '所选尝试与请求或尝试列表不一致。');
  return { current, selected, attempts, final: finalResult(raw.final_result, runId, selected.attemptId) };
}

function eventsData(raw, { runId, attemptId }) {
  const first = seq(raw.first_available_seq);
  const last = uint(raw.last_seq);
  const next = uint(raw.next_after_seq);
  check((first !== null || raw.first_available_seq === null || raw.first_available_seq === 0)
    && last !== null && (next !== null || raw.next_after_seq === null)
    && bool(raw.has_more) !== null && bool(raw.sealed) !== null && Array.isArray(raw.events)
    && (first === null || first <= last));
  const events = raw.events.map((row) => event(row, runId, attemptId));
  check(events.every((row) => row.seq <= last && (first === null || row.seq >= first)),
    '事件序号超出接口声明的保留范围。');
  return { events, first, last, next, more: raw.has_more, sealed: raw.sealed };
}

const errorMessages = {
  400: '接口拒绝了请求参数，请检查筛选条件或回到运行列表。',
  401: '需登录后查看此内容。',
  403: '无访问权限。',
  404: '接口没有找到匹配的资源，请核对服务或运行标识。',
  410: '游标已过期。',
};

export function sameOrigin(path, signal) {
  return fetch(path, {
    signal: AbortSignal.any([signal, AbortSignal.timeout(12_000)].filter(Boolean)),
    method: 'GET', credentials: 'same-origin', cache: 'no-store',
    redirect: 'error', headers: { Accept: 'application/json' },
  });
}

function segment(id) {
  check(id !== '.' && id !== '..', '标识无法用作接口路径。');
  return encodeURIComponent(id);
}

function unixTime(seconds) {
  const date = new Date(num(seconds) === null ? NaN : seconds * 1000);
  return Number.isFinite(date.getTime()) ? date.toISOString() : null;
}

const loopPhases = new Set(['planning_pending', 'planning_claimed', 'backoff', 'working', 'reconcile',
  'stopped', 'completed', 'exhausted']);
const loopReasons = new Set(['initial', 'drained', 'empty', 'invalid', 'temporary', 'rejected', 'duplicate',
  'unknown', 'stopped', 'target', 'node_limit', 'model_limit', 'gpu_limit', 'wall_limit', 'baseline_failed']);

function loopData(tree) {
  if (tree.loop == null) return null;
  const loop = obj(tree.loop);
  check(loop.version === 'continuous-v1', '持续状态版本无效。');
  const budget = obj(tree.budget);
  const seconds = n => Number.isFinite(n) && n >= 0 ? n : null;
  return {
    phase: allowed(loopPhases, loop.phase), reason: loop.reason == null ? null : allowed(loopReasons, loop.reason),
    round: seq(loop.round), retryAt: unixTime(loop.retry_at),
    unresolvedRuns: uint(loop.unresolved_runs), unresolvedCalls: uint(loop.unresolved_model_calls),
    budget: {
      nodes: uint(budget.nodes), depth: uint(budget.depth), parallel: uint(budget.parallel),
      analyses: uint(budget.analyses), model_calls: uint(budget.model_calls),
      gpu_seconds: seconds(budget.gpu_seconds), wall_seconds: seconds(budget.wall_seconds),
    },
  };
}

const publicReasons = new Set(['进程退出', 'process_exit', 'timeout', 'out_of_memory', 'preempted', 'node_failure', 'invalid_input']);
const detailUnits = new Set(['%', '1', 'MiB', 'W', 'bytes', 'examples/s', 'images', 'images/s', 'ms', 'ratio',
  'requests', 's', 'samples', 'samples/s', 'steps/s', 'token/s', '°C']);
const planTerms = {
  stage: new Set(['输入整理', '输出整理', '数据加载', '批次构建', '任务调度', '内存管理', '设备传输', '采样',
    '前向计算', '反向计算', '梯度同步', '参数更新', '结果汇总']),
  change: new Set(['调整顺序', '调整粒度', '调整布局', '调整批次', '合并操作', '拆分操作', '复用缓冲区',
    '减少复制', '调整并发', '调整同步', '调整计算方式']),
  purpose: new Set(['减少等待', '减少重复工作', '降低内存占用', '减少数据传输', '降低调度开销', '降低延迟', '提高吞吐']),
};

function nodeDetail(row) {
  if (!row.detail) return null;
  const detail = obj(row.detail);
  const line = value => str(value)?.trim() && !/^withheld$/i.test(value.trim()) && !/[\n\r]/.test(value) ? value : null;
  const reading = field => {
    const { value, unit } = obj(field);
    return num(value) !== null && detailUnits.has(unit) ? { value, unit } : null;
  };
  const score = reading(detail.score);
  const plan = obj(detail.plan);
  // The service attests the combination. Accept only the intact public
  // projection on this node, never complete a partial plan across reads.
  const planned = str(row.parent_node_id) && plan.phase === 'planned' && Object.keys(plan).length === 4
    && Object.entries(planTerms).every(([field, terms]) => terms.has(plan[field]));
  return {
    plan: planned ? { stage: plan.stage, change: plan.change, purpose: plan.purpose } : null,
    point: line(detail.optimization_point), change: line(detail.change_summary),
    conclusion: outcomes.has(detail.conclusion) ? detail.conclusion : null,
    failure: row.execution_state === 'failed' && publicReasons.has(detail.failure_reason) ? detail.failure_reason : null,
    score: score?.value === row.score ? score : null, measurement: reading(detail.measurement),
    parent: reading(detail.change_vs_parent), root: reading(detail.change_vs_root),
  };
}

function branchNode(raw, continuous) {
  const row = obj(raw);
  const analysis = obj(row.analysis);
  const rollback = obj(row.rollback);
  const runId = str(row.run_id);
  const attemptId = str(row.attempt_id);
  const ratio = row.gain_unit === 'ratio';
  return {
    id: str(row.node_id), parentId: row.parent_node_id === null ? null : str(row.parent_node_id) || undefined,
    revision: str(row.revision_id), parentRevision: str(row.parent_revision_id), sourceId: str(row.source_node_id),
    execution: str(row.execution_state), analysis: str(row.analysis_state), adoption: str(row.adoption),
    // Continuous snapshots expose a branch stop signal, never proposal or analysis text.
    ...(continuous ? { stopped: analysis.decision === 'stop' } : {
      hypothesis: str(row.hypothesis), change: str(row.change_summary), failure: str(row.failure_reason),
      decision: str(analysis.decision), findings: str(analysis.findings), next: str(analysis.next_steps),
    }),
    rollback: str(rollback.node_id) && str(rollback.revision_id)
      ? { id: rollback.node_id, revision: rollback.revision_id } : null,
    vsRoot: ratio ? num(row.gain_vs_root) : null, vsParent: ratio ? num(row.gain_vs_parent) : null,
    score: num(row.score), detail: nodeDetail(row), created: unixTime(row.created_at), updated: unixTime(row.updated_at),
    // Only the monitoring projection can attest a binding. Never join to the latest round.
    runs: runId && attemptId ? [{ runId, attemptId, linked: true }] : [],
  };
}

function treeData(raw, { taskId }) {
  check(raw.task_id === taskId, '优化树与所选任务不匹配。', { mismatch: true });
  if (raw.has_tree === false && raw.tree === null) return { tree: null };
  const tree = obj(raw.tree);
  check(raw.has_tree === true && tree.version === 'optimization-tree-v1' && str(tree.tree_id)
    && Array.isArray(tree.nodes), '优化树版本或内容无效。');
  check(uint(tree.snapshot_cursor) !== null, '缺少有效的整树快照版本。');
  const detailRevision = tree.detail_revision === undefined ? 0 : uint(tree.detail_revision);
  check(detailRevision !== null, '明细版本无效。', { mismatch: true });
  const loop = loopData(tree);
  return { tree: {
    key: JSON.stringify([raw.data_kind, taskId, tree.version, tree.tree_id]),
    id: tree.tree_id, rootId: str(tree.root_node_id), bestId: str(tree.best_node_id),
    snapshot: tree.snapshot_cursor, detailRevision, state: str(tree.state), loop,
    nodes: tree.nodes.map(row => branchNode(row, !!loop)),
  } };
}

export function olderTree(incoming, prior) {
  return incoming.snapshot < prior.snapshot || (incoming.snapshot === prior.snapshot &&
    (incoming.detailRevision ?? 0) < (prior.detailRevision ?? 0));
}

export function nextTree(previous, incoming, versions) {
  if (!incoming) return incoming;
  if (previous) check(previous.key === incoming.key, '优化树绑定已变化，请重新展开任务。', { mismatch: true });
  const { key, snapshot, detailRevision = 0 } = incoming;
  const prior = previous ?? versions?.get(key);
  if (prior && olderTree(incoming, prior)) {
    check(previous, '收到过期的优化树，请重新读取。');
    return previous;
  }
  const next = previous?.snapshot === snapshot ? refreshBindings(previous, incoming) : incoming;
  // On history navigation remember only version boundaries, never the content.
  versions?.set(key, { snapshot, detailRevision });
  return next;
}

function refreshBindings(previous, incoming) {
  // The service verifies bindings at read time. Keep the first wall-clock
  // observation and require all other snapshot facts to agree before relinking.
  const facts = tree => JSON.stringify(tree, (key, value) =>
    key === 'runs' || key === 'wall_seconds' || key === 'detail' || key === 'detailRevision' ? undefined : value);
  check(facts(previous) === facts(incoming), '同一快照版本的数据不一致。');
  // A delayed pre-registration response cannot revoke a verified pair.
  let changed = previous.detailRevision !== incoming.detailRevision;
  const nodes = previous.nodes.map((node, i) => {
    const fresh = incoming.nodes[i];
    const updated = JSON.stringify(node.detail) !== JSON.stringify(fresh.detail);
    // Plans and measured details can be published independently in either
    // order. A current, complete GET with no detail clears the old content.
    if (updated && previous.detailRevision === incoming.detailRevision && node.detail && fresh.detail) {
      for (const key of Object.keys(node.detail)) {
        const old = node.detail[key], next = fresh.detail[key];
        check(old == null || next == null || JSON.stringify(old) === JSON.stringify(next), '同一快照的节点明细不一致。');
      }
    }
    const prior = node.runs[0];
    const binding = fresh.runs[0];
    if (prior && binding) {
      check(prior.runId === binding.runId && prior.attemptId === binding.attemptId, '同一快照的运行绑定不一致。');
    }
    if (!updated && (!binding || prior)) return node;
    changed = true;
    return binding ? fresh : { ...fresh, runs: node.runs };
  });
  return changed ? { ...previous, detailRevision: incoming.detailRevision, nodes } : previous;
}

const modeFields = ['version', 'task_id', 'tree_id', 'snapshot_cursor', 'trial_only', 'mode',
  'event_at', 'confirmed_at', 'revision'];
const instant = value => utc(value) && new Date(value).toISOString() === value;

function snapshotMode(raw, taskId, tree, versions, floor) {
  const row = Array.isArray(raw) && raw.length === 1 && obj(raw[0]);
  if (!row || Object.keys(row).length !== modeFields.length || !modeFields.every(key => Object.hasOwn(row, key))
      || row.version !== 'monitor-snapshot-v1' || row.task_id !== taskId || row.tree_id !== tree.id
      || uint(row.snapshot_cursor) === null || row.snapshot_cursor !== tree.snapshot
      || bool(row.trial_only) === null || !seq(row.revision)
      || !['last_snapshot', 'refreshing', 'unknown'].includes(row.mode)
      || !instant(row.event_at) || !instant(row.confirmed_at)) return null;

  // The publisher's revision spans snapshots and is independent of detail bindings.
  const prior = versions.get(tree.key);
  if (row.revision < Math.max(floor, prior?.revision ?? 0)) return undefined;
  if (row.revision === prior?.revision && modeFields.some(key => row[key] !== prior[key])) return null;
  versions.set(tree.key, row);
  return { mode: row.mode, trial: row.trial_only, eventAt: row.event_at, revision: row.revision };
}

export function createClient(transport = sameOrigin, initialKind = null) {
  const modeVersions = new Map();
  let kind = initialKind;
  let groupedOnly = false;
  async function get(path, params, decode, target, signal) {
    const query = new URLSearchParams(params);
    let response;
    try {
      response = await transport(`/api/v1${path}${params ? '?' + query : ''}`, signal);
      signal?.throwIfAborted();
    } catch (error) {
      if (signal?.aborted || error.name === 'AbortError') throw error;
      throw new MonitorError('无法连接数据接口，请检查浏览器网络与同源服务。');
    }
    if (!response.ok) {
      if ((decode === treeData || decode === taskData) && response.status === 404) {
        const error = obj(await response.json().catch(() => null));
        signal?.throwIfAborted();
        if (error.schema_version === 'v0' && kinds.has(error.data_kind) && error.error?.code === 'route_not_found') {
          check(kind === null || kind === error.data_kind, '接口返回的数据来源不一致。请重载页面重新确认来源。', { mismatch: true });
          kind = error.data_kind;
          return { kind, tree: null, unsupported: true };
        }
      }
      let firstAvailable;
      let lastSeq;
      if (response.status === 410) {
        const expired = obj(await response.json().catch(() => null));
        signal?.throwIfAborted();
        firstAvailable = seq(expired.first_available_seq);
        lastSeq = uint(expired.last_seq);
      }
      throw new MonitorError(errorMessages[response.status] || `数据接口暂时不可用（HTTP ${response.status}）。`,
        { status: response.status, firstAvailable, lastSeq });
    }
    const raw = obj(await response.json().catch(() => null));
    signal?.throwIfAborted();
    check(raw.schema_version === 'v0' && kinds.has(raw.data_kind), '接口版本或数据来源无效。');
    check(kind === null || kind === raw.data_kind, '接口返回的数据来源不一致。请重载页面重新确认来源。', { mismatch: true });
    const value = decode(raw, target);
    kind = raw.data_kind;
    return { kind, acceptanceEligible: kind === 'live' && raw.acceptance_eligible !== false, ...value };
  }

  return {
    async task(taskId, signal) {
      if (!groupedOnly) {
        const packet = await get('/tasks', { task_id: taskId }, taskData, null, signal);
        if (!packet.unsupported) {
          check(!packet.next && packet.rows.length <= 1 && packet.rows.every(row => row.taskId === taskId),
            '任务响应与地址不一致。', { mismatch: true });
          return { ...packet, row: packet.rows[0] };
        }
        groupedOnly = true;
      }
      // Legacy grouped pages have no exact lookup. Match only the complete key.
      let cursor = '';
      const seen = new Set();
      while (!seen.has(cursor) && seen.size < 200) {
        seen.add(cursor);
        const packet = await this.list({ groupBy: 'task', cursor }, signal);
        const row = packet.rows.find(item => item.taskId === taskId);
        if (row || !packet.next) return { ...packet, row };
        cursor = packet.next;
      }
      throw new MonitorError('旧版服务无法定位该任务，请返回列表。', { protocol: true });
    },
    async snapshotMode(taskId, tree, signal, floor = 0) {
      if (kind !== 'live' || !tree) return null;
      // This optional static file is JSON, never executable code.
      const response = await transport('/monitor-snapshot.js', signal);
      if (response.status === 401 || response.status === 403) {
        throw new MonitorError(errorMessages[response.status], { status: response.status });
      }
      if (!response.ok || response.redirected) return null;
      const raw = await response.json();
      signal?.throwIfAborted();
      return snapshotMode(raw, taskId, tree, modeVersions, floor);
    },
    tree: (taskId, signal) =>
      get(`/tasks/${segment(taskId)}/optimization-tree`, null, treeData, { taskId }, signal),
    list: async ({ q = '', type = '', status = '', freshness = '', sort = '-updated_at', cursor = '',
      groupBy, taskId, discover, taskCursor }, signal) => {
      check(!groupBy || !taskId, '任务分组游标与轮次游标必须分开使用。');
      const params = { q, type, status, freshness, sort, cursor, limit: '50' };
      if (discover && !groupedOnly) {
        const packet = await get('/tasks', params, taskData, null, signal);
        if (!packet.unsupported) return packet;
        groupedOnly = true;
      }
      if (taskCursor && cursor) throw new MonitorError(errorMessages[410], { status: 410 });
      const grouping = groupBy ? { group_by: groupBy } : taskId ? { task_id: taskId } : {};
      return get('/runs', { ...params, ...grouping }, listData, { groupBy, taskId }, signal);
    },
    detail: (runId, attemptId, signal) =>
      get(`/runs/${segment(runId)}`, attemptId === null ? {} : { attempt_id: attemptId }, detailData, { runId, attemptId }, signal),
    events: (runId, attemptId, after, signal) =>
      get(`/runs/${segment(runId)}/attempts/${segment(attemptId)}/events`, { after_seq: after, limit: '200' },
        eventsData, { runId, attemptId }, signal),
  };
}

// A ledger belongs to one source and one attempt. Only the contiguous prefix is readable.
export function createLedger({ retainedFrom = null, lastSeq = 0 } = {}) {
  const rows = new Map();
  let after = 0;
  let prefixGap = 0;
  let furthest = lastSeq;
  let pending = false;

  function retainFrom(first) {
    if (after === 0 && first > 1) {
      prefixGap = first - 1;
      after = prefixGap;
    }
  }
  retainFrom(retainedFrom);

  return {
    get after() { return after; },
    get gap() { return prefixGap; },
    get pending() { return pending; },
    get events() {
      return [...rows.values()].filter((row) => row.seq <= after).sort((left, right) => left.seq - right.seq);
    },
    append(page) {
      const previous = after;
      const incoming = new Map();
      for (const row of page.events) {
        const existing = incoming.get(row.seq) ?? rows.get(row.seq);
        if (existing && JSON.stringify(existing) !== JSON.stringify(row)) {
          throw new MonitorError(`事件序号 ${row.seq} 存在同键冲突，已保留最后可信记录。`, { protocol: true });
        }
        if (!existing) incoming.set(row.seq, row);
      }
      retainFrom(page.first);
      for (const [key, row] of incoming) rows.set(key, row);
      furthest = Math.max(furthest, page.last);
      while (rows.has(after + 1)) after += 1;
      pending = after < furthest && (!page.more || after === previous);
      return { advanced: after > previous, done: page.sealed && !page.more && after >= furthest };
    },
  };
}

export function simulatedFreshness(lastSample, now) {
  const timestamp = Date.parse(lastSample);
  if (!Number.isFinite(timestamp) || !Number.isFinite(now) || timestamp > now) return 'unknown';
  const age = now - timestamp;
  if (age > 60_000) return 'disconnected';
  if (age > 30_000) return 'stale';
  return 'fresh';
}
