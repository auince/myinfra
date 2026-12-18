import {
  $,
  esc, clock, taskScope,
  speed,
  icon,
  layers,
  badge,
  taskLink,
  labels,
  empty,
  setFilter,
  chips,
  bindChips,
  generation,
  gain,
} from './api.mjs';
import { mountTree } from './tree.mjs';
import { agentHistory, mountChat } from './agent_panel.mjs';

function budget(t) {
  const { progress_pct: percent, elapsed_s, target_s } = t.time_budget;
  if (!Number.isFinite(percent)) return '<small>暂无时间预算</small>';
  const label = (n) => (n == null ? '—' : Math.round(n / 60) + ' min');
  const title = label(elapsed_s) + ' / ' + label(target_s);
  return `<div class="budget" data-tip="${title}"><progress value="${percent}" max="100" aria-label="时间预算 ${title}"></progress>${Math.round(percent)}%</div>`;
}

function generations(depth) {
  const cols = depth > 4 ? [0, 1, 2, null, depth] : Array.from({ length: depth + 1 }, (_, i) => i);
  return cols.map((i) => (i === null ? '…' : generation(i) + (i ? '*' : ''))).join(' → ');
}

export function taskList(tasks, params) {
  function filter(key, title) {
    const values = [...new Set(tasks.map((t) => String(t[key])))];
    return chips(
      key,
      title,
      [
        ['', title === 'Pilot' ? '全部 Pilot' : '全部' + title],
        ...values.map((v) => [v, key === 'status' ? (labels[v] ?? v) : v]),
      ],
      params.get(key) || '',
    );
  }
  $('#page').innerHTML = `<div class="title"><h1>任务 <small id="count" aria-live="polite"></small></h1>
    <label class="search">${icon('search')}<input type="search" id="search" name="q" autocomplete="off" aria-label="搜索任务" placeholder="搜索任务、路线或节点" value="${esc(params.get('q') || '')}"><kbd>/</kbd></label></div>
    <div class="filters">${filter('pilot', 'Pilot')}${filter('status', '状态')}</div><div id="rows"></div>`;
  const search = $('#search');
  function draw() {
    const query = search.value.trim().toLowerCase();
    const rows = tasks.filter(
      (t) =>
        ['status', 'pilot'].every((k) => !params.get(k) || params.get(k) === String(t[k])) &&
        [t.id, t.node_name, t.route, t.pilot, t.best_node, t.active_layer, t.session, t.hardware]
          .join(' ')
          .toLowerCase()
          .includes(query),
    );
    $('#count').textContent = `${rows.length} / ${tasks.length}`;
    $('#rows').innerHTML =
      rows
        .map(
          (t) => `<article class="panel task" data-href="${taskLink(t.id)}">
      <div><h2><a href="${taskLink(t.id)}">${esc(t.task_id)}</a> ${badge(t.status)}</h2>${badge("machine",t.node_name)} <small>${esc(t.session)}　${esc(t.pilot)}　${esc(t.hardware || t.session)}</small></div>
      <div><small>当前技术路线</small><b>${badge('layer', t.active_layer || '—')} ${esc(t.route)}</b></div>
      <div><small>优化树　${esc(t.generations)} 代 / ${esc(t.nodes)} 节点</small><code>${generations(t.generations)}</code></div>
      <div><small>最优节点 ${esc(t.best_node)}</small><div class="result"><strong>${speed(t.best_speedup)}</strong>${gain(t.best_speedup)}</div></div>
      <div><small>时间预算</small>${budget(t)}</div>
      <a class="button" href="${taskLink(t.id)}">展开任务子页${icon('next')}</a></article>`,
        )
        .join('') || empty('没有匹配的任务，请调整筛选条件');
  }
  search.oninput = () => {
    setFilter('q', search.value);
    draw();
  };
  search.onkeydown = (e) => {
    if (e.key === 'Enter' && !e.isComposing) $('#rows .button')?.click();
    if (e.key === 'Escape' && !search.value) search.blur();
  };
  bindChips($('.filters'), params, draw);
  draw();
}

function siblingTabs(tasks, current) {
  return `<div class="sibling-tasks" role="navigation" aria-label="同机任务切换">
    ${tasks.map(t => `<a class="sibling-tab" href="${taskLink(t.id)}" ${t.id === current.id ? 'aria-current="page"' : ''}>
      <b>${esc(t.task_id)}</b>${badge(t.status)}${badge('layer', t.active_layer || '—')}${speed(t.best_speedup)}</a>`).join('')}
  </div>`;
}

const devices = run => Array.isArray(run.devices) ? run.devices.join(', ') : run.devices;

function liveTelemetry(runs) {
  if (!runs?.length) return '';
  return `<div class="live-telemetry-strip" role="region" aria-label="在途实时遥测" tabindex="0">
    ${runs.map(run => {
      const m = run.telemetry ?? run;
      const value = n => Number.isFinite(n) ? Math.round(n * 10) / 10 : '—';
      return `<div><b>${esc(run.node_id)} · GPU ${esc(devices(run))}</b>
        <span>${esc(run.arm)}</span><span>GPU ${value(m.gpu_util_mean_pct)}%</span>
        <span>显存控制器 ${value(m.mem_util_mean_pct)}%</span>
        <span>功耗 ${value(m.power_draw_w_mean)} / ${value(m.power_limit_w)} W</span>
        <span>峰值显存 ${value(m.vram_used_mib_peak)} MiB</span>
        ${badge('idle', m.bottleneck_hint || '待诊断')}</div>`;
    }).join('')}</div>`;
}

export function outcomeBanner(t) {
  if (!['failed', 'completed', 'stopped'].includes(t.status) || !(t.termination || t.stop_kind || t.stop_reason || t.evidence_ids?.length)) return '';
  return `<aside class="outcome-banner" role="status"><strong>任务结果 ${badge(t.status)}</strong>
    ${t.termination ? badge(t.termination) : ''}${t.stop_kind ? badge(t.stop_kind) : ''}
    ${t.stop_reason ? `<p>${esc(t.stop_reason)}</p>` : ''}
    ${(t.evidence_ids || []).map(id => badge('evidence', id)).join('')}</aside>`;
}

export function skillsPanel(skills = {}) {
  const roles = ['director', 'optimizer'];
  if (!roles.some(role => skills[role]?.length)) return '';
  return `<div class="loaded-skills"><b>已加载 Skills</b> ${roles.map(role => skills[role]?.length ? `<span>${esc(labels[role])} ${skills[role].map(name => badge('skill', name)).join('')}</span>` : '').join('')}</div>`;
}

export function directorEvents(events = []) {
  if (!events.length) return '';
  return `<details class="director-events"><summary>总控实时观察事件（${events.length}）</summary><ul>${events.map(event => {
    const telemetry = event.telemetry || {};
    const hint = event.bottleneck_hint || telemetry.bottleneck_hint;
    const power = telemetry.power_draw_w_mean ?? event.power_draw_w_mean;
    const util = telemetry.gpu_util_mean_pct ?? event.gpu_util_mean_pct;
    return `<li><time>${clock(event.at || event.ts)}</time> <b>${esc(event.event || event.type || '事件')}</b> ${esc(event.node_id || '')} ${hint ? badge('idle', hint) : ''} ${Number.isFinite(power) ? esc(power) + ' W' : ''} ${Number.isFinite(util) ? 'GPU ' + esc(util) + '%' : ''}</li>`;
  }).join('')}</ul></details>`;
}

export function memoryMetric(m) {
  if (!m) return '';
  return `<div><small>三级记忆</small><b>滑窗 ${esc(m.window_size ?? 0)} · 摘要 ${esc(m.summarized_rounds ?? 0)} 轮 · 里程碑 ${esc(m.milestones ?? 0)} · 死胡同 ${esc(m.dead_ends ?? 0)} · 长期记忆 ${esc(m.long_term_entries ?? 0)} (命中 ${esc(m.long_term_hits ?? 0)})</b></div>`;
}

export function workspace(d, params, refresh, siblingTasks = []) {
  const { task: t, route_state: r } = d,
    g = r.gate;
  const leases = r.active_leases ?? (r.active_lease ? [r.active_lease] : []);
  const active = layers.findIndex((_, i) => t.active_layer === 'L' + (i + 1));

  const stage = (n, title) =>
    `<div><small>Stage-${n} ${title}</small><div class="result">${badge('threshold', speed(g['stage' + n]))} ${g['stage' + n + '_status'] ? badge(g['stage' + n + '_status']) : ''}</div></div>`;
  $('#page').innerHTML =
    `<div class="title"><div class="crumb"><a href="#/tasks${taskScope(t.id)}">任务</a>${badge("machine", t.node_name)}${icon('next')}<h1>${esc(t.task_id)}</h1>${badge(t.status)}<small>${esc(t.pilot)}</small></div>
    <button type="button" class="primary" id="toggle" aria-controls="drawer" aria-expanded="false">${icon('chat')}总控对话 ${t.queued_guidance ? esc(t.queued_guidance) : ''}</button></div>
    ${siblingTabs(siblingTasks.length ? siblingTasks : [t], t)}
    ${liveTelemetry(r.live_runs?.active)}
    ${outcomeBanner(t)}
    ${t.status === 'frozen' ? `<aside class="freeze-banner" role="status">${icon('snow')}<strong>${t.quota_freeze?.freeze_kind === 'outage' ? 'API 上游波动冷却探测中' : 'API 余额封存中'}</strong>
      <span>原因　${esc(t.quota_freeze?.reason || '等待额度恢复')}</span><span>已探测 ${esc(t.quota_freeze?.probe_count ?? 0)} 次</span>
      <span>退避 ${esc(t.quota_freeze?.backoff_s)} 秒</span><span>下次探测 ${clock(t.quota_freeze?.next_probe_at)}</span></aside>` : ''}
    <section class="panel route"><div class="pipelines"><div><h2>当前技术路线 <small>${esc(t.route)}</small></h2>
      <div class="steps">${r.steps.map((s, i) => `<span aria-current="${i === r.current_step ? 'step' : 'false'}" class="${i === r.current_step ? 'current' : i < r.current_step ? 'previous' : ''}">${esc(s)}</span>`).join(icon('next'))}</div></div>
      <div><h2>优化层级 <small>${esc(layers[active] || '未报告')}</small></h2>
      <div class="layers">${layers.map((l, i) => `<span aria-current="${i === active ? 'step' : 'false'}" data-tip="${l}" class="${i === active ? 'current' : i < active ? 'previous' : ''}">L${i + 1}<small>${l}</small></span>`).join('')}</div></div></div>
      ${skillsPanel(t.active_skills)}
      ${directorEvents(r.director_events)}
      <div class="metrics">${stage(1, '动态门槛')}${stage(2, '复验门槛')}
      <div><small>已晋升最优父节点</small><b><span class="pill promoted">${icon('star')}${esc(r.best_parent)}　${speed(t.best_speedup)}</span></b></div>
      <div><small>GPU 租约</small><b class="lease-badges">${leases.map(l => badge('running', 'GPU ' + devices(l) + ' · ' + l.node_id)).join('') || badge('idle', '无活跃租约')}</b></div>
      <div><small>时间预算</small>${budget(t)}</div>
      ${memoryMetric(t.memory_stats)}</div></section>
    <section class="panel" id="tree"></section><section class="panel" id="history"></section>`;
  const cleanup = mountTree(d.tree, t.best_node, params);
  agentHistory(d.conversations, params);
  mountChat(t.id, d.chat, refresh, t.node_kind);
  return cleanup;
}
