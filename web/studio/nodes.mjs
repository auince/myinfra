import { $, badge, clock, esc, icon, labels, request, scopeQuery, speed } from './api.mjs';

const taskURL = n => '#/tasks' + scopeQuery(n.id);
const state = n => `<span class="pill ${esc(n.status)}"><i></i>${badgeText(n.status)}</span>`;
const badgeText = value => esc(labels[value] || value);

export function fleetStrip(nodes) {
  return `<section class="panel fleet-summary"><div class="heading"><h2>纳管机器概览</h2>
    <a class="link" href="#/nodes">管理机器${icon('next')}</a></div>
    <div class="fleet-strip">${nodes.map(n => {
      const avg = key => {
        const values = n.gpus.map(g => g[key]).filter(Number.isFinite);
        return values.length ? Math.round(values.reduce((a,b) => a+b) / values.length) : '—';
      };
      return `<a href="#/${scopeQuery(n.id)}"><b>${esc(n.name)} ${state(n)}</b>
        <span>GPU 均值　${avg('util')}%　${avg('power')} W</span>
        <small>${n.task_counts.running} / ${n.task_counts.total} 运行中 ${n.task_counts.failed ? badge('failed', n.task_counts.failed + ' 失败') : ''}　最佳 ${speed(n.best_speedup)}</small></a>`;
    }).join('')}</div></section>`;
}

function metrics(nodes) {
  const sum = fn => nodes.reduce((v,n) => v + fn(n), 0);
  const best = Math.max(...nodes.map(n => n.best_speedup || 0));
  const values = [
    ['在线机器', sum(n => Number(n.status === 'online')) + ' / ' + nodes.length],
    ['纳管 GPU 总数', sum(n => n.gpus.length)],
    ['集群活跃任务', sum(n => n.status === 'online' ? n.task_counts.running : 0)],
    ['余额封存任务', sum(n => n.enabled ? n.task_counts.frozen : 0)],
    ['集群最佳提速', best > 0 ? speed(best) : '—'],
  ];
  return values.map(([label,value]) => `<div><small>${label}</small><strong>${value}</strong></div>`).join('');
}

function meter(label, value, max, tone = '') {
  return `<progress aria-label="${label}" class="${tone}" max="100" value="${max ? Math.min(100, 100*value/max) : 0}"></progress>`;
}
const gib = mib => Number.isFinite(mib) ? (mib/1024).toFixed(1) : '—';
function gpu(g) {
  return `<div class="gpu-bars">
    <div><b>GPU ${esc(g.index)}　${esc(g.name)}</b><span>${esc(g.temp)} °C</span></div>
    <div>利用率 <strong>${esc(g.util)}%</strong></div>${meter('利用率',g.util,100)}
    <div>功耗 <span>${esc(g.power)} / ${esc(g.limit)} W</span></div>${meter('功耗',g.power,g.limit,'power-bar')}
    <div>显存 <span>${gib(g.used)} / ${gib(g.total)} GiB</span></div>${meter('显存',g.used,g.total,'memory-bar')}
  </div>`;
}
function diskMeters(disks) {
  return disks.map((d,i) => `<div class="gpu-bars"><div>${i ? '系统磁盘' : '运行磁盘'} <span>可用 ${gib(d.free/2**20)} GiB</span></div>
      ${meter('磁盘占用',d.total-d.free,d.total,'disk-bar')}</div>`).join('');
}

export function machineGpuPanel(machine) {
  const age = Math.max(0, Math.floor(Date.now()/1000 - machine.last_sync_ts));
  const sync = !machine.last_sync_ts ? '暂无同步记录' :
    (age < 60 ? age + ' 秒' : Math.floor(age/60) + ' 分钟') + '前同步';
  return `<section class="panel">
    <div class="heading"><h2>${esc(machine.name)} ${state(machine)}</h2><small>${sync}</small></div>
    <div class="machine-gpu-grid">${machine.gpus.map(gpu).join('') || '<p>暂无 GPU 遥测</p>'}</div>
    <div class="machine-gpu-grid">${diskMeters(machine.disk)}</div></section>`;
}

function card(n) {
  const c = n.task_counts;
  const action = (key, label, symbol) => `<button id="${key}-${n.id}" data-action="${key}">${symbol ? icon(symbol) : ''}${label}</button>`;
  return `<article class="panel machine-card" data-machine="${n.id}">
    <div class="heading"><h2>${icon('server')} ${esc(n.name)}</h2>${state(n)}</div>
    <div class="machine-tags">${badge('machine',labels[n.kind])}${n.tags.map(t => badge('idle',t)).join('')}<small>${esc(n.host_label)}</small></div>
    <small>${esc(n.latency_ms)} ms　同步 ${clock(n.last_sync_ts)}　每 ${n.poll_interval_s} 秒</small>
    ${n.error_code ? '<p class="offline">连接失败，保留上次同步结果</p>' : ''}
    ${n.gpus.map(gpu).join('') || '<p>暂无 GPU 遥测</p>'}
    ${diskMeters(n.disk)}
    <div class="machine-counts">${c.total} 个任务　${c.running} 运行　${c.frozen} 封存 <b>最佳 ${speed(n.best_speedup)}</b></div>
    <div class="machine-actions"><a class="link" href="${taskURL(n)}">查看该机任务</a>
      ${n.enabled ? action('sync','立即同步','refresh') : ''}
      ${n.id === 'local' ? '' : action('toggle',n.enabled ? '停用' : '启用') + action('delete','移除','trash')}</div>
  </article>`;
}

function field(name, label, optional = false, value = '', type = 'text') {
  return `<label>${label}<input name="${name}" type="${type}" value="${value}" ${optional ? '' : 'required'}></label>`;
}
function connection(kind) {
  const runs = field('runs_dir','运行目录（绝对路径）');
  if (kind === 'local') return runs;
  if (kind === 'http') return field('url','Studio 地址',false,'','url') + field('token_env','令牌环境变量名（可选）',true);
  return field('host','主机名或 IP') + field('port','端口',false,22,'number') + field('user','用户名') + runs +
    field('key_path','密钥路径（可选）',true) + field('password_env','密码环境变量名（可选）',true) +
    field('nvidia_smi','nvidia-smi 路径（可选）',true);
}

function onboard(refresh) {
  const form = $('#onboard');
  form.innerHTML = `<div class="segmented" role="group" aria-label="接入方式">
    ${[['ssh','SSH 远程主机'],['http','HTTP Studio 节点'],['local','本地运行目录']].map(([kind,title]) =>
      `<button type="button" data-kind="${kind}" aria-pressed="${kind === 'ssh'}">${title}</button>`).join('')}</div>
    <div class="connection-fields">${field('id','机器 ID')}${field('name','显示名称')}${field('tags','标签（逗号分隔）',true)}
      ${field('poll_interval_s','同步间隔（秒）',false,15,'number')}</div>
    <div id="connection" class="connection-fields">${connection('ssh')}</div>
    <small>只填写服务端环境变量名称，请勿输入密码或令牌。</small>
    <div class="machine-actions"><button value="probe">${icon('plug')}测试连接</button>
      <button class="primary" value="save">确认纳管</button><output role="status"></output></div>`;
  let kind = 'ssh';
  const output = form.querySelector('output');
  form.oninput = () => { output.textContent = ''; };
  for (const button of form.querySelectorAll('[data-kind]')) button.onclick = () => {
    kind = button.dataset.kind;
    for (const b of button.parentElement.children) b.setAttribute('aria-pressed', b === button);
    $('#connection').innerHTML = connection(kind);
    output.textContent = '';
  };
  form.onsubmit = async event => {
    event.preventDefault();
    const probe = event.submitter?.value !== 'save';
    const payload = Object.fromEntries(new FormData(form));
    payload.tags = payload.tags.split(/[,，]/).map(t => t.trim()).filter(Boolean);
    payload.poll_interval_s = Number(payload.poll_interval_s);
    if (kind === 'ssh') payload.port = Number(payload.port);
    output.textContent = probe ? '正在测试连接…' : '正在保存…';
    for (const b of form.elements) b.disabled = true;
    try {
      const n = await request(probe ? 'nodes/probe' : 'nodes', {...payload, kind});
      if (probe) {
        output.className = n.status;
        output.textContent = n.status === 'online' ? `连接成功　${n.latency_ms} ms　${n.task_counts.total} 个任务` : '连接失败，请检查地址与凭据配置。';
      } else {
        form.reset();
        output.textContent = '';
        $('#enroll').open = false;
        refresh();
      }
    } catch {
      output.className = 'offline';
      output.textContent = '请检查机器 ID、路径和环境变量名。演示模式不连接新机器。';
    } finally {
      for (const b of form.elements) b.disabled = false;
    }
  };
}

export function machines(nodes, filter, refresh) {
  if (!$('#node-cards')) {
    $('#page').innerHTML = `<div class="title"><h1>机器</h1></div>
      <section class="panel fleet-kpis" aria-label="集群指标"></section>
      <details id="enroll"><summary class="button">${icon('plus')} 纳管新机器</summary>
        <form id="onboard" class="panel onboard-form" autocomplete="off"></form></details>
      <div class="node-cards" id="node-cards"></div>`;
    onboard(refresh);
  }
  $('.fleet-kpis').innerHTML = metrics(nodes);
  const grid = $('#node-cards');
  grid.innerHTML = nodes.filter(n => !filter || n.id === filter).map(card).join('');
  grid.onclick = async event => {
    const button = event.target.closest('[data-action]');
    if (!button) return;
    const action = button.dataset.action;
    const id = button.closest('[data-machine]').dataset.machine;
    const remove = action === 'delete';
    if (remove && !confirm('移除 ' + id + '？运行文件将保留。')) return;
    button.disabled = true;
    try {
      if (remove) await request('nodes/' + id, null, 'DELETE');
      else await request('nodes/' + id + '/' + action, {});
      if (remove && filter) location.hash = '#/nodes';
      else refresh();
    } catch {
      button.disabled = false;
      $('#notice').textContent = '操作失败，请刷新机器状态后重试。';
      $('#notice').hidden = false;
    }
  };
}

export function visibleNodes(nodes) {
  return nodes.some(n => n.id !== 'local')
    ? nodes.filter(n => n.id !== 'local' || n.task_counts?.total)
    : nodes;
}

function gpuChip(g) {
  const tone = g.util >= 80 ? 'busy' : g.util >= 30 ? 'working' : '';
  return `<span class="gpu-chip ${tone}">G${esc(g.index)} ${Number.isFinite(g.util) ? Math.round(g.util) + '%' : '—'} ${Number.isFinite(g.power) ? Math.round(g.power) + ' W' : '— W'}</span>`;
}

export function machineBar(nodes, activeNode, allTasks = []) {
  const machines = visibleNodes(nodes);
  const online = machines.filter(n => n.status === 'online').length;
  const running = n => n.task_counts?.running ??
    allTasks.filter(t => t.node_id === n.id && t.status === 'running').length;
  const total = machines.reduce((sum, n) => sum + running(n), 0);
  return `<button class="machine-pill ${!activeNode ? 'active' : ''}" data-switch-node="" aria-pressed="${!activeNode}">
    <b>全部机器</b><span>${online} 在线 · ${esc(total)} 运行</span></button>
    ${machines.map(n => `<button class="machine-pill ${activeNode === n.id ? 'active' : ''}"
      data-switch-node="${esc(n.id)}" aria-pressed="${activeNode === n.id}">
      <b><i class="machine-dot ${esc(n.status)}" role="img" aria-label="${badgeText(n.status)}"></i>${esc(n.name || n.id)}
        <span>${esc(running(n))} 运行 ${n.task_counts?.failed ? badge('failed', n.task_counts.failed + ' 失败') : ''}</span></b>
      <span>${(n.gpus || []).map(gpuChip).join('')}<strong>${speed(n.best_speedup)}</strong></span>
    </button>`).join('')}
    <a class="machine-manage" href="#/nodes">机器管理</a>`;
}
