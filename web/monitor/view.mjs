import { groupKey } from './data.mjs';

export const JOB = {
  queued: '排队中', running: '执行中', succeeded: '执行成功', failed: '执行失败',
  cancelled: '已取消', blocked: '已阻塞', invalid: '无效', unknown: '未知',
};
export const FRESH = {
  fresh: '采集正常', stale: '采集过期', disconnected: '采集中断', no_telemetry: '未采集', unknown: '未知', ended: '采集结束',
};
export const RESULT = {
  unevaluated: '未评估', passed: '优化通过', failed: '优化未通过', inconclusive: '结论未定', unknown: '未知',
};
export const TYPE = { inference: '推理', training: '训练', unknown: '未知类型' };
const MODALITY = { text: '文本', vision: '视觉', unknown: '未知模态' };
const MODE = { trial_batch: '批处理试跑', formal_serving: '在线请求', training: '训练', final_judge: '最终判定', unknown: '未知模式' };
const PHASE = {
  precompiled_trial: '预编译试跑',
  queued: '排队', inference: '推理', train: '训练', eval: '评估', serving: '服务', completed: '完成', cancelled: '取消',
  plan: '计划', holdout_verified: '留出集已核对', holdout_candidate: '留出集候选',
  verdict_pass: '判定通过', bcb_completed: 'B-C-B 已完成', bcb_rejected: 'B-C-B 未通过',
  bcb_b1_baseline: 'B1 基线', bcb_b2_baseline: 'B2 基线', bcb_c_graph: 'C 计算图', bcb_c_channels_last: 'C channels-last',
};
const SCOPE = { offline_batch: '离线批处理', online_request: '在线请求', gpu_forward: 'GPU 前向', end_to_end: '端到端' };
const STAT = { step: '按步', mean: '均值', median: '中位数', count: '计数', max: '最大值', min: '最小值', sum: '合计',
  p50: 'P50', p95: 'P95', p99: 'P99', derived_from_median: '由中位数导出' };
export const METRIC = {
  batch_latency_ms: '批耗时', output_tok_s: '输出吞吐', request_latency_ms: '请求延迟', ttft_ms: '首 token 延迟',
  failed_requests: '失败请求数', timed_out_requests: '超时请求数', image_count: '图像数', batch_size: '批大小',
  images_s: '图像吞吐', loss: '损失', learning_rate: '学习率', throughput: '训练吞吐',
  training_throughput: '训练吞吐', gpu_memory_used: '显存占用',
};
const EVENT = { status: '状态', metric: '指标', progress: '进度', heartbeat: '心跳', gap: '缺口', resume: '续训' };
const UNITS = { steps: '步', step: '步', batches: '批', requests: '请求', images: '图像', samples: '样本',
  'samples/s': '样本/秒', 'examples/s': '样例/秒', 'steps/s': '步/秒' };
const JOB_TONE = { running: 'active', succeeded: 'strong', failed: 'warning', blocked: 'warning', invalid: 'warning' };
const FRESH_TONE = { stale: 'warning', disconnected: 'warning' };
const RESULT_TONE = { failed: 'warning', passed: 'strong' };

export const printed = (value, fallback = '—') => value ?? fallback;
const named = (dictionary, value, fallback = '未提供') => Object.hasOwn(dictionary, value) ? dictionary[value] : printed(value, fallback);
export function phaseName(value) {
  const input = /^(warmup|measured)_(\d+)$/.exec(value);
  return input ? `${input[1] === 'warmup' ? '预热' : '计时'} / 输入档 ${input[2]}` : named(PHASE, value);
}
export const statScope = (row) => [row.stat && statName(row.stat), row.scope && named(SCOPE, row.scope)]
  .filter(Boolean).join(' / ');
export function statDetails({ statObject, denominator }) {
  const subject = statObject === 'loss_completion_tokens' ? '计入损失的有效 completion token' : statObject;
  return [subject, denominator === 'second' ? '秒' : denominator].filter(Boolean).join(' / ');
}
export const metricName = (value) => named(METRIC, value, '未知指标');
export const unitName = (value) => named(UNITS, value);
export const statName = (value) => named(STAT, value);
export const rawValue = (value) => value === null ? '未采集' : String(value);

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (value === false || value == null) continue;
    node.setAttribute(name, value === true ? '' : value);
  }
  node.append(...children.flat(Infinity).filter((child) => child !== null && child !== undefined && child !== false));
  return node;
}

export function button(label, options = {}) {
  return el('button', { type: 'button', class: 'control', ...options }, label);
}

export function link(label, href, options = {}) {
  return el('a', { href, 'data-route': '', ...options }, label);
}

export function select(id, label, choices, value) {
  const input = el('select', { name: id, id, autocomplete: 'off' },
    choices.map(([key, text]) => el('option', { value: key }, text)));
  input.value = value;
  return el('div', { class: 'field' }, el('label', { for: id }, label), input);
}

function badge(value, dictionary, tones) {
  return el('span', { class: `state ${tones[value] ?? 'neutral'}` }, dictionary[value]);
}

export function time(value, compact = false) {
  return value === null ? '—' : el('time', { datetime: value, title: value },
    compact ? [el('span', { class: 'time-part' }, value.slice(5, 10)), ' ',
      el('span', { class: 'time-part' }, value.slice(11, 19))] : value);
}

function progressValue(progress) {
  const unit = progress.unit ? ` ${unitName(progress.unit)}` : '';
  if (progress.current === null) return printed(progress.reason, '未上报');
  if (progress.total === null) return [`${progress.current}${unit}`, el('small', {}, '总量未知')];
  return `${progress.current} / ${progress.total}${unit}`;
}

export function panelMessage(title, message, ...actions) {
  return el('div', { class: 'panel-message' },
    el('p', { class: 'message-title' }, title), el('p', { class: 'muted' }, message),
    actions.length ? el('div', { class: 'actions' }, actions) : null);
}

export function skeleton(type = 'list') {
  const count = type === 'list' ? 6 : 3;
  return el('div', { class: `skeleton skeleton-${type}`, role: 'status' },
    el('span', { class: 'sr-only' }, '正在加载…'),
    Array.from({ length: count }, () => el('div', { class: 'skeleton-row', 'aria-hidden': 'true' },
      el('span'), el('span'), el('span'), el('span'))));
}

function table(labels, rows, className, caption, expanded) {
  const headers = labels.map((label) => typeof label === 'string' ? { title: label } : label);
  return el('table', { class: `records ${className}`, role: 'table' },
    el('caption', { class: 'sr-only' }, caption),
    el('thead', { role: 'rowgroup' }, el('tr', { role: 'row' }, headers.map((head) =>
      el('th', { scope: 'col', role: 'columnheader', class: head.className, 'aria-sort': head.sort }, head.content ?? head.title)))),
    el('tbody', { role: 'rowgroup' }, rows.map((row, rowIndex) => [el('tr', { role: 'row' }, row.map((value, index) => {
      const identifier = index === 0;
      return el(identifier ? 'th' : 'td', {
        role: identifier ? 'rowheader' : 'cell', scope: identifier ? 'row' : null, class: headers[index].className,
      }, el('span', { class: 'cell-label', 'aria-hidden': 'true' }, headers[index].title),
      el('div', { class: 'cell-value' }, value));
    })), expanded?.index === rowIndex ? el('tr', { role: 'row', class: 'expand-row' },
      el('td', { role: 'cell', colspan: headers.length }, expanded.node)) : null])));
}

export function filterForm(route) {
  const search = el('input', { id: 'q', name: 'q', type: 'search', autocomplete: 'off', value: route.q });
  return el('form', { class: 'filters', 'aria-label': '筛选运行' },
    el('div', { class: 'field search-field' }, el('label', { for: 'q' }, '运行 ID 或模型'), search),
    select('type', '任务类型', [['', '全部类型'], ...Object.entries(TYPE).slice(0, 2)], route.type),
    select('status', '执行状态', [['', '全部状态'], ...Object.entries(JOB)], route.status),
    select('freshness', '采集状态', [['', '全部采集状态'], ...Object.entries(FRESH)], route.freshness),
    el('div', { class: 'actions filter-actions' },
      button('筛选', { class: 'control primary', type: 'submit' }), button('清除', { 'data-clear': '' })));
}

function reportedSpeedup(row) {
  if (row.speedup === null || row.speedup <= 0) return '—';
  const label = row.mode === 'trial_batch' ? row.speedup > 1 ? '试跑提速' : '试跑未提速' : '已报倍率';
  return [el('strong', { class: 'measured' }, `${row.speedup}×`), el('small', {}, label, ' / ', scopeTitle(row.speedupScope))];
}

function copyIdentifier(label, value, text) {
  const copy = button('复制', { class: 'control copy-id', 'aria-label': `复制${label}`, 'aria-description': value });
  const status = el('small', { role: 'status' });
  copy.addEventListener('click', async () => {
    copy.closest('.rounds').querySelectorAll('.identifier [role="status"]').forEach((note) => { note.textContent = ''; });
    window.getSelection()?.selectAllChildren(text);
    try {
      await navigator.clipboard.writeText(value);
      status.textContent = `已复制${label}`;
    } catch {
      status.textContent = '请手动复制所选编号';
    }
  });
  return el('div', { class: 'identifier' }, text, copy, status);
}

export function taskIdentifier(taskId) {
  return el('div', { class: 'task-identifier' }, el('strong', {}, '任务 ID'),
    copyIdentifier('任务 ID', taskId, el('span', { class: 'measured' }, taskId)));
}

function runIdentifier(row, { detailHref, grouped, rounds }) {
  const label = grouped ? el('span', { class: 'compact-id' }, row.runId) : row.runId;
  const run = link(label, detailHref(row), { class: 'run-link measured', 'data-run-id': row.runId });
  const attempt = el('small', { class: 'measured attempt-label' }, row.attemptId);
  return rounds ? [copyIdentifier('运行 ID', row.runId, run), copyIdentifier('尝试 ID', row.attemptId, attempt)]
    : [run, attempt];
}

export function runTable(rows, { sort, detailHref, taskHref, sortHref, grouped, expandedKey, toggleTask, rounds }) {
  const timeHeader = {
    title: '最近更新', className: 'time-cell', sort: sort === 'updated_at' ? 'ascending' : 'descending',
    content: sortHref ? link(['最近更新', el('span', { 'aria-hidden': 'true', class: 'sort-arrow' }, sort === 'updated_at' ? '↑' : '↓')],
      sortHref, { class: 'sort-link', 'aria-label': sort === 'updated_at' ? '最近更新，改为从新到旧' : '最近更新，改为从旧到新' })
      : '最近更新',
  };
  const groupHeader = grouped ? [{ title: '任务与轮数', className: 'task-cell' }] : [];
  const speedHeader = rounds ? ['已报倍率'] : [];
  const expandedIndex = grouped && expandedKey ? rows.findIndex((row) => groupKey(row) === expandedKey) : -1;
  const expand = expandedIndex >= 0 ? {
    index: expandedIndex, node: el('section', { id: 'task-rounds', class: 'rounds', 'aria-label': '任务全部轮次', 'data-round-list': '' }),
  } : null;

  return table([
    ...groupHeader,
    { title: grouped ? '最近匹配轮' : '运行 ID', className: 'id-cell' },
    { title: '类型与模型', className: 'model-cell' }, '执行状态', '采集状态', '优化结论', ...speedHeader, '阶段',
    { title: '进度', className: 'number-cell' }, { title: 'GPU', className: 'gpu-cell' },
    { title: '开始时间', className: 'time-cell' }, timeHeader,
  ], rows.map((row) => [
    ...(grouped ? [(() => {
      const key = groupKey(row);
      const task = row.taskName ?? row.taskId ?? row.runId;
      const isExpanded = key === expandedKey;
      const toggle = button([
        el('span', { 'aria-hidden': 'true', class: 'toggle-symbol' }, isExpanded ? '−' : '+'),
        el('span', { class: 'sr-only' }, '轮次与分支 · ', task),
      ], { class: 'task-toggle', 'data-task-key': key, 'aria-expanded': String(isExpanded),
        'aria-description': row.taskId && row.taskId !== task ? `任务 ID ${row.taskId}` : null,
        'aria-controls': isExpanded ? 'task-rounds' : null });
      toggle.addEventListener('click', () => toggleTask(key));
      const title = row.taskId && taskHref
        ? link(task, taskHref(row), { class: 'task-link' + (row.taskName ? '' : ' compact-id'),
          'data-task-id': row.taskId, 'aria-description': row.taskId !== task ? row.taskId : null })
        : el('span', { class: 'compact-id' }, task);
      return el('div', { class: 'task-entry' }, toggle, title, el('small', { class: 'task-count' }, `${row.runCount ?? 1} 轮`));
    })()] : []),
    ...(grouped && row.runCount === 0 ? [
      el('span', { class: 'no-runs muted' }, '暂无运行'), ...Array(8).fill('—'),
    ] : [
      runIdentifier(row, { detailHref, grouped, rounds }),
      [el('strong', {}, printed(row.model, '未提供模型')), el('small', {}, TYPE[row.type])],
      [badge(row.status, JOB, JOB_TONE), row.rawStatus && el('small', {}, row.rawStatus),
        row.status !== 'succeeded' && row.failureReason && el('small', {}, row.failureReason)],
      badge(row.freshness, FRESH, FRESH_TONE),
      [badge(row.outcome.status, RESULT, RESULT_TONE), row.outcome.reason && el('small', {}, row.outcome.reason)],
      ...(rounds ? [reportedSpeedup(row)] : []),
      phaseName(row.phase), progressValue(row.progress),
      row.gpuIds.length ? row.gpuIds.join(', ') : '—',
      time(row.startedAt, true),
    ]),
    time(row.updatedAt, true),
  ].map((cell) => Array.isArray(cell) ? cell.filter(Boolean) : cell)),
  `run-table ${grouped ? 'group-table' : rounds ? 'round-table' : ''}`,
  grouped ? '按任务分组的运行列表' : rounds ? '任务的全部轮次' : '运行列表', expand);
}

const field = (label, value) => el('div', {}, el('dt', {}, label), el('dd', {}, value));

export function detailHeader({ selected: run, current, attempts, final }) {
  const optimization = final?.status ?? run.outcome.status;
  const optimizationReason = run.outcome.reason ?? final?.reason
    ?? (run.status === 'succeeded' && optimization === 'failed' ? run.failureReason : null);
  const execReason = run.status === 'succeeded' ? null : run.failureReason;
  const verdict = final?.verdictConflict;
  const options = attempts.map((item) => [
    item.attemptId, `${item.attemptId}  /  ${JOB[item.status]}${item.attemptId === current.attemptId ? '（当前）' : ''}`,
  ]);
  const tags = [...new Set([run.model, TYPE[run.type], MODALITY[run.modality], MODE[run.mode]].filter(Boolean))];
  return el('section', { class: 'detail-header', 'aria-labelledby': 'view-title' },
    el('div', { class: 'page-heading' },
      el('div', {}, el('h1', { id: 'view-title', tabindex: '-1' }, run.runId),
        el('p', { class: 'subtitle' }, tags.join(' / '))),
      select('attempt-select', '查看尝试', options, run.attemptId)),
    el('dl', { class: 'state-line' },
      field('执行状态', [badge(run.status, JOB, JOB_TONE), execReason && el('small', {}, execReason),
        run.rawStatus && el('small', {}, run.rawStatus), run.retryable !== null && el('small', {}, run.retryable ? '可重试' : '不可重试')].filter(Boolean)),
      field('采集状态', [badge(run.freshness, FRESH, FRESH_TONE), run.lastSampleAt && el('small', {}, '末次采样 ', time(run.lastSampleAt))].filter(Boolean)),
      field('优化结论', [badge(optimization, RESULT, RESULT_TONE),
        verdict ? el('small', { class: 'outcome-reason' }, '来源判定冲突（raw_verdict：', verdict.primary,
          '；verdict：', verdict.legacy, '）')
          : (final?.code ?? run.outcome.code) && el('small', {}, final?.code ?? run.outcome.code),
        optimizationReason && el('small', { class: 'outcome-reason' }, optimizationReason),
        final?.speedup != null && el('small', {}, '已报倍率 ', el('span', { class: 'measured' }, `${final.speedup}×`)),
        final?.requiredSpeedup != null && el('small', {}, '判定门槛 ', el('span', { class: 'measured' }, `${final.requiredSpeedup}×`)),
        final?.reference && el('small', {}, '判定引用 ', final.reference)].filter(Boolean)),
      field('进度', el('span', { class: 'number' }, progressValue(run.progress)))),
    el('details', { class: 'run-meta' },
      el('summary', {}, '运行信息'),
      el('dl', { class: 'meta-grid' },
        run.taskId ? field('任务', run.taskName ?? run.taskId) : null,
        field('阶段', phaseName(run.phase)), field('GPU', run.gpuIds.length ? run.gpuIds.join(', ') : '—'),
        field('开始时间', time(run.startedAt)), field('最近更新', time(run.updatedAt)), field('结束时间', time(run.finishedAt)),
        run.type === 'inference' ? field('上报引擎', printed(run.engine, '未提供')) : null,
        run.speedup !== null ? field('已报倍率', reportedSpeedup(run)) : null)));
}

const inferenceSets = {
  vision: ['image_count', 'batch_size', 'batch_latency_ms', 'images_s'],
  online: ['request_latency_ms', 'ttft_ms', 'output_tok_s', 'failed_requests', 'timed_out_requests'],
  batch: ['batch_latency_ms', 'output_tok_s', 'ttft_ms'],
};
const scopeTitle = (value) => Object.hasOwn(SCOPE, value) ? SCOPE[value] : '口径未提供';
const windowValue = (event) => event.windowStart || event.windowEnd
  ? [time(event.windowStart), el('small', {}, '至 ', time(event.windowEnd))] : '未提供';

export function inference(run, events, ended) {
  const metrics = events.filter((event) => event.kind === 'metric');
  if (!metrics.length) return panelMessage(ended ? '本次运行未记录推理指标' : '等待首条推理记录',
    ended ? '可切换尝试查看其他采样。' : '收到采样后，指标将按测量范围显示。');
  const expectations = run.modality === 'vision' ? inferenceSets.vision : run.modality === 'text'
    ? run.mode === 'formal_serving' ? inferenceSets.online : run.mode === 'trial_batch' ? inferenceSets.batch : [] : [];
  const groups = Map.groupBy(metrics, (event) => event.scope);
  const missing = expectations.filter((key) => !metrics.some((event) => event.metric === key));
  return el('div', { class: 'inference' },
    el('div', { class: 'section-intro' },
      el('p', {}, el('strong', {}, MODE[run.mode]), ' / ', MODALITY[run.modality]),
      el('p', { class: 'muted' }, `测量范围：${[...groups.keys()].map(scopeTitle).join('、')}`)),
    [...groups].map(([scope, group], index) => el('section', { class: 'scope-section', 'aria-labelledby': `scope-${index}` },
      el('div', { class: 'section-heading' }, el('h3', { id: `scope-${index}` }, scopeTitle(scope)),
        el('span', { class: 'muted number' }, `${group.length} 条指标记录`)),
      table(['指标', { title: '原始值', className: 'number-cell' }, '单位', '阶段', '统计', '采样窗口（UTC）',
        { title: '样本', className: 'number-cell' }, '采样时间（UTC）'],
      group.map((event) => [
        [metricName(event.metric), el('small', { class: 'measured' }, `#${event.seq}`)],
        [rawValue(event.value), event.reason && el('small', { class: 'reading-reason' }, event.reason)].filter(Boolean),
        unitName(event.unit), phaseName(event.phase), statName(event.stat), windowValue(event),
        printed(event.sampleCount, '未提供'), time(event.timestamp),
      ]), 'metric-table', `${scopeTitle(scope)}推理指标`))),
    missing.length ? el('dl', { class: 'unreported' }, missing.map((key) => field(METRIC[key], '未采集'))) : null);
}

function eventNote(event) {
  if (event.reason) return event.reason;
  if (event.kind === 'resume' && event.resumedFrom) return `续训自 ${event.resumedFrom}`;
  if (event.statObject) return [statScope(event), statDetails(event)].filter(Boolean).join(' / ');
  return '—';
}

export function eventTable(events) {
  return table([
    { title: '序号', className: 'number-cell' }, '尝试', { title: '全局步', className: 'number-cell' },
    '原始时间（UTC）', '事件', '阶段', '指标 / 状态', { title: '原始值', className: 'number-cell' }, '单位', '说明',
  ], events.map((event) => [
    event.seq, event.attemptId, printed(event.step), time(event.timestamp), EVENT[event.kind],
    phaseName(event.phase),
    event.kind === 'metric' ? metricName(event.metric) : event.kind === 'status' ? named(JOB, event.status) : '—',
    event.kind === 'metric' ? rawValue(event.value) : '—', printed(event.unit),
    eventNote(event),
  ]), 'event-table', '本次尝试的原始事件');
}
