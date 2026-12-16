import { $, esc, speed, options, icon, layers, badge, taskLink, labels, empty, setFilter } from './api.mjs';
import { mountTree } from './tree.mjs';
import { agentHistory, mountChat } from './agent_panel.mjs';

function budget(t) {
  const percent = t.time_budget.progress_pct;
  if (percent == null) return '<small>暂无时间预算</small>';
  const label = (n) => (n == null ? '—' : Math.round(n / 60) + ' min');
  return `<div class="budget" title="${label(t.time_budget.elapsed_s)} / ${label(t.time_budget.target_s)}">
    <progress value="${percent}" max="100" aria-label="时间预算"></progress>${Math.round(percent)}%</div>`;
}

export function taskList(tasks, params) {
  function filter(name, title) {
    const values = [...new Set(tasks.map((t) => String(t[name])))];
    return `<select id="${name}" aria-label="${title}筛选">${options([['', '全部' + title], ...values.map((v) => [v, labels[v] || v])], params.get(name))}</select>`;
  }
  $('#page').innerHTML =
    `<div class="title"><h1>任务 <small>${tasks.length}</small></h1><div class="controls">${filter('status', '状态')}${filter('pilot', 'Pilot')}</div></div><div id="rows"></div>`;
  function draw() {
    const rows = tasks.filter((t) =>
      ['status', 'pilot'].every((k) => !$('#' + k).value || $('#' + k).value === String(t[k])),
    );
    $('#rows').innerHTML =
      rows
        .map(
          (t) => `<article class="panel task">
      <div><h2><a href="${taskLink(t.id)}">${esc(t.id)}</a> ${badge(t.status)}</h2><small>${esc(t.pilot)}　${esc(t.hardware || t.session)}</small></div>
      <div><small>当前技术路线</small><b>${badge('layer', t.active_layer || '—')} ${esc(t.route)}</b></div>
      <div><small>优化树</small><b>${t.generations} 代 / ${t.nodes} 节点</b></div>
      <div><small>最优 ${esc(t.best_node)}</small><strong class="good">${speed(t.best_speedup)}</strong></div>
      <div><small>时间预算</small>${budget(t)}</div>
      <a class="button" href="${taskLink(t.id)}">展开工作台${icon('next')}</a>
      </article>`,
        )
        .join('') || empty('没有匹配的任务，请调整筛选条件');
  }
  for (const k of ['status', 'pilot'])
    $('#' + k).onchange = (e) => {
      setFilter(k, e.target.value);
      draw();
    };
  draw();
}

export function workspace(d, params, refresh) {
  const { task: t, route_state: r } = d,
    g = r.gate;
  const active = layers.findIndex((_, i) => t.active_layer === 'L' + (i + 1));
  $('#page').innerHTML =
    `<div class="title"><div class="crumb"><a href="#/tasks">任务</a>${icon('next')}<h1>${esc(t.id)}</h1>${badge(t.status)}</div>
    <button class="primary" id="toggle" aria-haspopup="dialog">${icon('chat')}总控对话 ${t.queued_guidance || ''}</button></div>
    <section class="panel route"><div class="pipelines"><div><h2>当前技术路线 <small>${esc(t.route)}</small></h2>
      <div class="steps">${r.steps.map((s, i) => `<span class="${i === r.current_step ? 'current' : ''}">${esc(s)}</span>`).join(icon('next'))}</div></div>
      <div><h2>优化层级 <small>${esc(layers[active] || '未报告')}</small></h2>
      <div class="layers">${layers.map((l, i) => `<span data-tip="${l}" class="${i === active ? 'current' : i < active ? 'previous' : ''}">L${i + 1}</span>`).join('')}</div></div></div>
      <div class="metrics"><div><small>Stage-1 动态门槛</small><b>${speed(g.stage1)} ${g.stage1_status ? badge(g.stage1_status) : ''}</b></div>
      <div><small>Stage-2 复验</small><b>${speed(g.stage2)} ${g.stage2_status ? badge(g.stage2_status) : ''}</b></div>
      <div><small>Best Parent</small><b>${esc(r.best_parent)}　${speed(t.best_speedup)}</b></div>
      <div><small>时间预算</small>${budget(t)}</div>
      <div><small>GPU 租约</small><b>${r.active_lease ? esc('GPU ' + r.active_lease.devices.join(', ') + ' / ' + r.active_lease.node_id) : '无活跃租约'}</b></div></div></section>
    <section class="panel" id="tree"></section><section class="panel" id="history"></section>`;
  mountTree(d.tree, t.best_node, params);
  agentHistory(d.conversations, params);
  mountChat(t.id, d.chat, refresh);
}
