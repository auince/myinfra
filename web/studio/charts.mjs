import { $, esc, speed, color, clock, empty, taskLink, layers, icon, badge } from './api.mjs';

const text = (x, y, value, anchor = 'middle') =>
  `<text x="${x}" y="${y}" text-anchor="${anchor}">${esc(value)}</text>`;
const svg = (width, height, title, content) =>
  `<div class="scroll chart"><svg viewBox="0 0 ${width} ${height}" aria-label="${title}" role="group">${content}</svg></div>`;

const gradient = (id) => `<defs><linearGradient id="${id}" x1="0" x2="0" y1="0" y2="1">
  <stop stop-color="currentColor" stop-opacity=".22"/><stop offset="1" stop-color="currentColor" stop-opacity=".01"/>
  </linearGradient></defs>`;

export function sparkline(samples, id, title) {
  const values = samples.filter(Number.isFinite).slice(-48);
  if (!values.length) return '';
  const lo = Math.min(...values),
    span = Math.max(...values) - lo;
  const xy = values.map((n, i) => [
    values.length === 1 ? 85 : 3 + (i * 82) / (values.length - 1),
    span ? 25 - (21 * (n - lo)) / span : 17,
  ]);
  const path = 'M' + xy.map(([x, y]) => x.toFixed(1) + ' ' + y.toFixed(1)).join(' L');
  return `<svg class="spark" viewBox="0 0 88 32" role="img" aria-label="${esc(title)}" data-tip="${esc(title)}">
    ${values.length > 1 ? `${gradient(id)}<path class="area" d="${path} V32 H3Z" fill="url(#${id})"/>` : '<path d="M3 17H80" class="gridline" stroke-dasharray="3 4"/>'}
    <path class="line" d="${path}"/><circle cx="85" cy="${xy.at(-1)[1]}" r="2.5" fill="currentColor"/></svg>`;
}

const muted = new Set();
const checkpoints = new Map();

// Make the space between markers useful too, including when several lines coincide.
function probes(x, bottom) {
  const rounds = [...checkpoints.keys()].sort((a, b) => a - b);
  return rounds
    .map((round, i) => {
      const cx = x(round);
      const start = (cx + x(rounds[i - 1] ?? round)) / 2;
      const end = (cx + x(rounds[i + 1] ?? round)) / 2;
      return `<g class="probe" aria-hidden="true"><rect data-round="${round}" x="${start}" y="14" width="${end - start}" height="${bottom - 14}"/><path d="M${cx} 14V${bottom}"/></g>`;
    })
    .join('');
}

export function evolution(series) {
  checkpoints.clear();
  const data = series.map((s, i) => ({ ...s, i })).filter((s) => s.points.length);
  if (!data.some((s) => s.points.length > 1)) return empty('等待首轮评测');
  const left = 60,
    right = 688,
    bottom = 198;
  const rounds = Math.max(...data.map((s) => s.points.at(-1).round), 1);
  const top = data.reduce((n, s) => Math.max(n, s.points.at(-1).speedup), 1.01);
  const step = Math.ceil(((top - 1) * 100) / 4) / 100;
  const x = (n) => left + (n * (right - left)) / rounds;
  const y = (n) => bottom - ((n - 1) * 178) / (4 * step);
  let plot = '';
  for (let i = 0; i <= 4; i++) {
    const val = 1 + i * step;
    plot +=
      `<path class="gridline" d="M${left} ${y(val)}H${right}"/>` +
      text(left - 10, y(val) + 4, val.toFixed(2) + '×', 'end');
  }
  for (let i = 0; i <= rounds; i += Math.ceil(rounds / 6)) plot += text(x(i), 224, i ? 'R' + i : '基线');
  const areas = [],
    lines = [];
  for (const { task_id: id, points, i } of data) {
    const path = points.map((p, j) => `${j ? 'L' : 'M'}${x(p.round)},${y(p.speedup)}`).join(' ');
    const start = `<g data-series="${i}" class="${muted.has(id) ? 'off' : ''}" style="color:${color(i)}">`;
    areas.push(
      `${start}${gradient('curve' + i)}<path class="area" fill="url(#curve${i})" d="${path}V${bottom}H${left}Z"/></g>`,
    );
    const marks = points
      .map((p, j) => {
        if (!checkpoints.has(p.round)) checkpoints.set(p.round, new Map());
        checkpoints.get(p.round).set(id, p.speedup);
        const tip = esc(
          `${id}   R${p.round}\n${speed(p.speedup)}   ${((p.speedup - 1) * 100).toFixed(2)}%${p.ts ? '   ' + clock(p.ts) : ''}`,
        );
        const last = j === points.length - 1;
        return `<a href="${taskLink(id)}" data-tip="${tip}" aria-label="${tip}" tabindex="${last ? 0 : -1}"><circle cx="${x(p.round)}" cy="${y(p.speedup)}" r="${last ? 5 : 3.1}"/></a>`;
      })
      .join('');
    lines.push(`${start}<path d="${path}" class="line"/>${marks}</g>`);
  }
  return (
    `<div class="legend series">${data.map(({ task_id: id, i }) => `<button type="button" data-line="${i}" data-task="${esc(id)}" aria-pressed="${!muted.has(id)}" title="显示或隐藏 ${esc(id)}"><i style="--swatch:${color(i)}"></i>${esc(id)}</button>`).join('')}</div>` +
    svg(
      710,
      236,
      '各轮最佳通过提速，从 1 倍基线起',
      plot + areas.join('') + probes(x, bottom) + lines.join(''),
    )
  );
}

function seconds(s) {
  if (!Number.isFinite(s)) return '未上报';
  return s > 0 && s < 1 ? Math.round(s * 1000) + ' ms' : +s.toFixed(1) + ' s';
}

export function gantt(leases, tasks) {
  const rows = leases.filter((l) => Number.isFinite(l.start)).sort((a, b) => a.start - b.start);
  if (!rows.length) return empty('尚未分配 GPU 租约');
  const first = rows[0].start,
    now = Date.now() / 1000;
  let last = first,
    overlap = false,
    uncertain = rows.length !== leases.length;
  const lanes = new Map();
  const machines = new Map(tasks.map(t => [t.id, t.node_id]));
  const occupiedUntil = new Map();
  for (const row of rows) {
    if (row.stale) uncertain = true;
    const end = row.active ? now : row.end;
    if (!Number.isFinite(end) || end < row.start) {
      uncertain = true;
      continue;
    }
    const machine = machines.get(row.task_id);
    const devices = row.devices.length ? row.devices : ['unknown'];
    const keys = devices.map(device => machine + ':' + device);
    const previous = Math.max(...keys.map(key => occupiedUntil.get(key) ?? -Infinity));
    const gap = Number.isFinite(previous) ? row.start - previous : null;
    for (const key of keys) occupiedUntil.set(key, Math.max(end, occupiedUntil.get(key) ?? -Infinity));
    if (gap < 0 && end > row.start) overlap = true;
    const lane = lanes.get(row.task_id) ?? [];
    lane.push({ ...row, end, gap });
    lanes.set(row.task_id, lane);
    last = Math.max(last, end);
  }
  const x = (t) => 88 + ((t - first) * 395) / Math.max(last - first, 1);
  const h = Math.max(5, tasks.length) * 39;
  let plot = '';
  for (let i = 0; i <= 4; i++) {
    const t = first + (i * (last - first)) / 4;
    plot +=
      text(x(t), h + 26, clock(t).slice(0, last - first < 300 ? 8 : 5), i === 4 ? 'end' : 'middle') +
      `<path class="gridline" d="M${x(t)} 3V${h}"/>`;
  }
  tasks.forEach(({ id, task_id: name = id }, i) => {
    const y = 10 + i * 39;
    plot +=
      text(0, y + 15, name.length > 10 ? name.slice(0, 9) + '…' : name, 'start') +
      `<rect x="88" y="${y}" width="395" height="21" rx="4" class="track"/>`;
    for (const row of lanes.get(id) ?? []) {
      const gap = row.gap == null ? '首条租约' : row.gap < 0 ? '重叠 ' + seconds(-row.gap) : seconds(row.gap);
      const tip = esc(
        `${id} / ${row.node_id}    GPU ${row.devices.join(', ') || '—'}\n${clock(row.start)} – ${row.stale ? '最后观测 ' + clock(row.end) : row.active ? '进行中' : clock(row.end)}\n时长 ${seconds(row.end - row.start)}    排队等待 ${seconds(row.queue_wait_s)}\n租约间隔（含冷却） ${gap}`,
      );
      const width = Math.max(1.5, x(row.end) - x(row.start));
      plot += `<a href="${taskLink(id)}" data-tip="${tip}" aria-label="${tip}"><rect x="${x(row.start)}" y="${y}" width="${width}" height="21" rx="1.8" fill="${color(i)}"/><rect class="hit" x="${x(row.start) - 3}" y="${y - 4}" width="${width + 6}" height="29"/></a>`;
    }
  });
  const active = rows.find((l) => l.active);
  const waits = rows.map((l) => l.queue_wait_s).filter(Number.isFinite);
  const audit = overlap
    ? badge('failed', '检测到重叠')
    : uncertain
      ? badge('queued', '时段不完整')
      : `<span class="pill PASS">${icon('check')}零重叠</span>`;
  return (
    `<div class="legend lease">${audit}${active ? `<a href="${taskLink(active.task_id)}">${esc(active.task_id)} / ${esc(active.node_id)} 占用中</a>` : 'GPU 空闲'}
    ${waits.length ? sparkline(waits, 'wait', '排队等待，最近一次 ' + seconds(waits.at(-1))) : ''}<small>${rows.length} 次分配</small></div>` +
    svg(502, h + 38, 'GPU 租约起止时间', plot)
  );
}

export function distribution(counts) {
  const max = Math.max(1, ...Object.values(counts));
  return `<div class="bars">${layers
    .map((name, i) => {
      const n = counts['L' + (i + 1)] || 0;
      return `<div data-tip="L${i + 1} ${name}  ${esc(n)} 个候选"><b>${esc(n)}</b><i style="height:${(100 * n) / max}px"></i>L${i + 1}</div>`;
    })
    .join('')}</div>`;
}

export function funnel(reasons) {
  const list = Object.entries(reasons)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5);
  if (!list.length) return empty('没有拒绝记录');
  return list
    .map(
      ([name, n]) =>
        `<div class="funnel"><span>${esc(name)}</span><b>${esc(n)}</b><i style="--share:${(100 * n) / list[0][1]}%"></i></div>`,
    )
    .join('');
}

export function bindTooltips() {
  const box = $('#tooltip');
  document.addEventListener('click', (event) => {
    const button = event.target.closest('[data-line]');
    if (!button) return;
    const { task, line } = button.dataset;
    if (muted.has(task)) muted.delete(task);
    else muted.add(task);
    button.setAttribute('aria-pressed', !muted.has(task));
    for (const group of document.querySelectorAll(`[data-series="${line}"]`))
      group.classList.toggle('off', muted.has(task));
  });
  function show(event) {
    const target = event.target.closest('[data-tip], [data-round]');
    if (!target) return;
    if (target.hasAttribute('data-round')) {
      const round = Number(target.dataset.round);
      const entries = [...checkpoints.get(round)].filter(([id]) => !muted.has(id));
      if (!entries.length) {
        box.hidden = true;
        return;
      }
      const rows = entries.slice(0, 8).map(([id, n]) => id + '    ' + speed(n));
      if (entries.length > 8) rows.push('另有 ' + (entries.length - 8) + ' 个任务');
      box.textContent = [round ? '第 ' + round + ' 轮' : '基线', ...rows].join('\n');
    } else box.textContent = target.dataset.tip;
    box.hidden = false;
    const pos = target.getBoundingClientRect();
    const x = event.clientX ?? pos.left,
      y = event.clientY ?? pos.top;
    box.style.left = Math.max(8, Math.min(x + 14, innerWidth - box.offsetWidth - 8)) + 'px';
    box.style.top = Math.max(8, y > box.offsetHeight + 16 ? y - box.offsetHeight - 12 : y + 16) + 'px';
  }
  for (const name of ['pointerover', 'pointermove', 'focusin']) document.addEventListener(name, show);
  for (const name of ['pointerout', 'focusout', 'scroll', 'keydown', 'hashchange'])
    window.addEventListener(name, () => (box.hidden = true), true);
}
