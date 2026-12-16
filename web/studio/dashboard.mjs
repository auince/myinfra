import { esc, icon, badge, speed, pct, color, clock, taskLink, empty, labels } from './api.mjs';
import { evolution, gantt, distribution, funnel } from './charts.mjs';

function kpis(d) {
  const k = d.kpis;
  const winner = d.tasks.find((t) => t.best_speedup === k.best_speedup);
  const values = [
    ['运行中任务', k.running, `共 ${k.tasks} 个任务`, 'activity'],
    ['最佳提速', speed(k.best_speedup), winner?.id ?? '等待结果', 'chart'],
    ['累计评测', k.evaluations, `复验 ${d.stages.stage2 ?? 0} 次`, 'branch'],
    ['通过率', k.evaluations ? pct(k.passes / k.evaluations) : '—', `通过 ${k.passes ?? 0} 次`, 'check'],
    ['API 调用', k.api_calls, `${d.api_telemetry.length} 个模型`, 'api'],
    ['待处理建议', k.queued, '总控队列', 'chat'],
  ];
  return `<section class="kpis" aria-label="关键指标">${values.map(([title, note, sub, glyph]) => `<div class="panel stat"><div>${title}${icon(glyph)}</div><strong>${esc(note)}</strong><small>${esc(sub)}</small></div>`).join('')}</section>`;
}

function matrix(tasks) {
  return `<div class="scroll"><table><thead><tr><th>任务</th><th>状态</th><th>层级</th><th>最优节点</th><th>提速</th><th>通过 / 拒绝 / 无效</th></tr></thead><tbody>
  ${tasks
    .map(
      (
        t,
        i,
      ) => `<tr data-href="${taskLink(t.id)}"><td><a class="id" href="${taskLink(t.id)}"><i style="--swatch:${color(i)}"></i>${esc(t.id)}</a></td>
    <td>${badge(t.status)}</td><td>${esc(t.active_layer)}</td><td>${esc(t.best_node)}</td><td class="good">${speed(t.best_speedup)}</td><td>${t.passes} / ${t.rejects} / ${t.invalids}</td></tr>`,
    )
    .join('')}
  </tbody></table></div>`;
}

function telemetry(api) {
  const ms = (n) => (n == null ? '—' : Math.round(n));
  return api.length
    ? `<div class="scroll"><table class="models"><thead><tr><th>模型</th><th>TTFT</th><th>P50 / P95</th><th>JSON 有效</th></tr></thead>
  ${api
    .map(
      (
        a,
      ) => `<tbody><tr><th>${esc(a.model)}</th><td>${ms(a.ttft_ms)}</td><td>${ms(a.p50_ms)} / ${ms(a.p95_ms)}</td><td>${pct(a.json_validity)}</td></tr>
  <tr><td colspan="4">推理 ${a.reasoning_tokens.toLocaleString()} / 输出 ${a.output_tokens.toLocaleString()} tokens</td></tr></tbody>`,
    )
    .join('')}</table></div>`
    : empty('等待 API 调用记录');
}

export function dashboard(d) {
  const active = d.gpu_timeline.find((l) => l.active);
  const disk = d.disk[0];
  return `<div class="title"><h1>运行总览</h1><span class="snapshot">${icon('chip')}${esc(d.hardware.join(' / ') || '硬件未上报')} ${disk ? ' 可用空间 ' + (disk.free / 2 ** 30).toFixed(1) + ' GiB' : ''}</span></div>
  ${kpis(d)}
  <div class="columns">
    <section class="panel"><div class="heading"><h2>多任务提速演进</h2><small>各轮最佳通过值</small></div>${evolution(d.speedup_series)}</section>
    <section class="panel"><div class="heading"><h2>GPU 串行租约</h2>${badge(active ? 'running' : 'idle', active ? '占用中' : '空闲')}</div>
      <div class="legend">${active ? `当前租约 <a href="${taskLink(active.task_id)}">${esc(active.task_id)} / ${esc(active.node_id)}</a>` : '无活跃租约'}<small>${d.gpu_timeline.length} 次分配</small></div>${gantt(d.gpu_timeline, d.tasks)}</section>
    <section class="panel"><div class="heading"><h2>实时任务矩阵</h2><a class="link" href="#/tasks">查看任务${icon('next')}</a></div>${matrix(d.tasks)}</section>
    <section class="panel"><div class="heading"><h2>近期事件</h2><small>最近 ${Math.min(6, d.events.length)} 条</small></div>
      <div class="events">${
        d.events
          .slice(0, 6)
          .map(
            (e) =>
              `<a href="${taskLink(e.task_id)}"><time>${clock(e.ts)}</time><b>${esc(e.task_id)}</b><span>${esc(labels[e.role])} ${esc(e.summary)}</span></a>`,
          )
          .join('') || empty('暂无事件')
      }</div></section>
  </div>
  <div class="lower">
    <section class="panel"><div class="heading"><h2>优化层级分布</h2><small>候选数</small></div>${distribution(d.layers)}<small>初筛 ${d.stages.stage1 || 0} 次　复验 ${d.stages.stage2 || 0} 次</small></section>
    <section class="panel"><div class="heading"><h2>拒绝原因漏斗</h2><small>拒绝 ${d.verdicts.rejects} / 无效 ${d.verdicts.invalids}</small></div>${funnel(d.rejection_reasons)}</section>
    <section class="panel"><div class="heading"><h2>API 模型遥测</h2><small>延迟单位 ms</small></div>${telemetry(d.api_telemetry)}</section>
  </div>`;
}
