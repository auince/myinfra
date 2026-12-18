import { fleetStrip, machineGpuPanel, visibleNodes } from './nodes.mjs';
import { $, esc, icon, badge, speed, pct, color, clock, taskLink, empty, gain, delta, labels } from './api.mjs';
import { evolution, gantt, distribution, funnel, sparkline } from './charts.mjs';

// A live sample is scoped to the session. Never infer earlier task or queue counts
// from the present state. Historical verdicts can recover the last few aggregates.
const snapshots = new Map();
function kpis(d, session) {
  const k = d.kpis;
  const winner = d.tasks.find((t) => t.best_speedup === k.best_speedup);
  const points = d.speedup_series.find((s) => s.task_id === winner?.id)?.points ?? [];
  const recent = snapshots.get(session) ?? [];
  recent.push(k);
  if (recent.length > 48) recent.shift();
  snapshots.set(session, recent);
  let count = k.evaluations,
    passed = k.passes;
  const counts = [count],
    rates = [count ? passed / count : null];
  for (const e of d.events) {
    if (e.role !== 'verdict' || !['PASS', 'REJECT', 'INVALID'].includes(e.status)) continue;
    if (count <= 1 || (e.status === 'PASS' ? passed === 0 : passed === count)) break;
    if (e.status === 'PASS') passed--;
    counts.unshift(--count);
    rates.unshift(passed / count);
  }
  const trend = (key) => recent.map((s) => s[key]);
  const previous = recent.at(-2);
  const diff = (key) => (previous ? delta(k[key] - previous[key], '', 0, '较上次更新') : '');
  const values = [
    ['运行中任务', k.running, `共 ${k.total_tasks ?? k.tasks} 个任务`, trend('running'), diff('running'), '按更新采样'],
    [
      '最佳提速',
      speed(k.best_speedup),
      winner?.id ?? '等待结果',
      points.map((p) => p.speedup),
      gain(k.best_speedup),
      '最佳任务历轮提速',
    ],
    [
      '累计评测',
      k.evaluations,
      `复验 ${d.stages.stage2 ?? 0} 次`,
      counts,
      delta(counts.length - 1, '', 0, '近期事件中的评测次数'),
      '近期评测累计',
    ],
    [
      '通过率',
      pct(rates.at(-1)),
      `通过 ${k.passes} 次`,
      rates,
      rates.length > 1 ? delta(100 * (rates.at(-1) - rates[0]), ' pp', 1, '近期评测前后的百分点变化') : '',
      '近期评测通过率',
    ],
    [
      'API 调用',
      k.api_calls,
      `${d.api_telemetry.length} 个模型`,
      trend('api_calls'),
      diff('api_calls'),
      '按更新采样',
    ],
    ['待处理建议', k.queued, '总控队列', trend('queued'), diff('queued'), '按更新采样'],
  ];
  return `<section class="kpis" aria-label="关键指标">${values
    .map(
      ([title, value, note, samples, change, caption], i) =>
        `<div class="panel stat"><div>${title}${change}</div><strong>${esc(value)}</strong>
      <div><small>${esc(note)}</small>${sparkline(samples, 'stat' + i, title + '，' + caption + '（' + samples.length + '）')}</div></div>`,
    )
    .join('')}</section>`;
}

export function matrix(d) {
  return `<div class="scroll"><table><thead><tr><th>任务</th><th>机器</th><th>状态</th><th>层级</th><th>最优节点</th><th>提速</th><th>通过 / 拒绝 / 无效</th><th aria-label="查看"></th></tr></thead><tbody>
  ${d.tasks
    .map(
      (
        t,
        i,
      ) => `<tr data-href="${taskLink(t.id)}"><td><a class="id" href="${taskLink(t.id)}"><i style="--swatch:${color(i)}"></i>${esc(t.task_id)}</a></td><td>${esc(t.node_name)}</td>
    <td>${badge(t.status)} ${['failed', 'completed'].includes(t.status) && (t.stop_kind || t.stop_reason) ? `<span title="${esc(t.stop_reason || t.stop_kind)}">${badge(t.stop_kind || 'failed', labels[t.stop_kind] || t.stop_kind || '查看原因')}</span>` : ''}</td><td>${badge('layer', t.active_layer || '—')}</td><td>${esc(t.best_node)}</td><td><strong>${speed(t.best_speedup)}</strong></td>
    <td><span class="good">${esc(t.passes)}</span> / ${esc(t.rejects)} / ${esc(t.invalids)}</td><td>${icon('next')}</td></tr>`,
    )
    .join('')}
  </tbody></table></div>`;
}

function telemetry(api) {
  const ms = (n) => (Number.isFinite(n) ? Math.round(n) : '—');
  return api.length
    ? `<div class="scroll"><table class="models"><thead><tr><th>模型</th><th>TTFT</th><th>P50 / P95</th><th>JSON 有效</th></tr></thead>
    ${api
      .map(
        (
          a,
        ) => `<tbody><tr><th>${esc(a.model)}</th><td>${ms(a.ttft_ms)}</td><td>${ms(a.p50_ms)} / ${ms(a.p95_ms)}</td><td>${pct(a.json_validity)}</td></tr>
    <tr><td colspan="4"><div class="tokens">推理 ${esc(a.reasoning_tokens.toLocaleString())} <i style="--share:${(100 * a.reasoning_tokens) / Math.max(1, a.reasoning_tokens + a.output_tokens)}%"></i> 输出 ${esc(a.output_tokens.toLocaleString())} tokens</div></td></tr></tbody>`,
      )
      .join('')}</table></div>`
    : empty('等待 API 调用记录');
}

const eventPages = new Map();
function feed(events, session) {
  const size = 6;
  let offset = eventPages.get(session) || 0;
  function show(start) {
    offset = start >= events.length ? 0 : Math.max(0, start);
    eventPages.set(session, offset);
    const rows = events.slice(offset, offset + size);
    $('#range').textContent = events.length ? `${offset + 1}–${offset + rows.length} / ${events.length}` : '';
    $('#newer').disabled = offset === 0;
    $('#older').disabled = offset + size >= events.length;
    $('.events').innerHTML =
      rows
        .map(
          (e) =>
            `<a href="${taskLink(e.task_id)}" title="${esc(e.summary)}"><time>${clock(e.ts)}</time><b>${esc(e.task_id)}</b>${badge(e.role)}<span>${esc(e.summary)}</span></a>`,
        )
        .join('') || empty('暂无事件');
  }
  $('#newer').onclick = () => show(offset - size);
  $('#older').onclick = () => show(offset + size);
  show(offset);
}

export function dashboard(d, session, selectedNode) {
  const disk = d.disk[0];
  $('#page').innerHTML =
    `<div class="title"><h1>运行总览</h1><span class="snapshot">${icon('chip')}${esc(d.hardware.join(' / ') || '硬件未上报')}${disk ? icon('disk') + '可用 ' + (disk.free / 2 ** 30).toFixed(1) + ' GiB' : ''}</span></div>
  ${selectedNode ? machineGpuPanel(selectedNode) : ''}
  ${kpis(d, session)}
  ${selectedNode ? '' : fleetStrip(visibleNodes(d.nodes))}
  <div class="columns">
    <section class="panel"><div class="heading"><h2>多任务提速演进</h2><small>各轮最佳通过值</small></div>${evolution(d.speedup_series)}</section>
    <section class="panel"><div class="heading"><h2>GPU 串行租约</h2><small>按任务分配</small></div>${gantt(d.gpu_timeline, d.tasks)}</section>
    <section class="panel"><div class="heading"><h2>实时任务矩阵</h2><a class="link" href="#/tasks${session}">查看任务${icon('next')}</a></div>${matrix(d)}</section>
    <section class="panel"><div class="heading"><h2>实时事件</h2>
      <div class="pager"><small id="range"></small>
      <button type="button" id="newer" aria-label="较新事件">${icon('next')}</button>
      <button type="button" id="older" aria-label="较早事件">${icon('next')}</button></div></div>
      <div class="events"></div></section>
  </div>
  <div class="lower">
    <section class="panel"><div class="heading"><h2>优化层级分布</h2><small>候选数</small></div>${distribution(d.layers)}<small>初筛 ${esc(d.stages.stage1 || 0)} 次　复验 ${esc(d.stages.stage2 || 0)} 次</small></section>
    <section class="panel"><div class="heading"><h2>拒绝原因漏斗</h2><small>拒绝 ${esc(d.verdicts.rejects)} / 无效 ${esc(d.verdicts.invalids)}</small></div>${funnel(d.rejection_reasons)}</section>
    <section class="panel"><div class="heading"><h2>API 模型遥测</h2><small>延迟单位 ms</small></div>${telemetry(d.api_telemetry)}</section>
  </div>`;
  feed(d.events, session);
}
