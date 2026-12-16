import { esc, speed, color, clock, empty, taskLink, layers } from './api.mjs';

const horizontal = (x, y, end) => `<path class="gridline" d="M${x} ${y}H${end}"/>`;
const text = (x, y, value, anchor = 'middle') =>
  `<text x="${x}" y="${y}" text-anchor="${anchor}">${esc(value)}</text>`;
const svg = (width, height, title, content) =>
  `<div class="scroll chart"><svg viewBox="0 0 ${width} ${height}" aria-label="${title}" role="group">${content}</svg></div>`;

export function evolution(series) {
  if (!series.some((s) => s.points.length > 1)) return empty('等待首轮评测');
  const ticks = 4,
    left = 56,
    right = 690,
    bottom = 184;
  const rounds = Math.max(...series.map((s) => s.points.at(-1).round), 1);
  const top = series.reduce((n, s) => Math.max(n, s.points.at(-1).speedup), 1.01);
  const step = Math.ceil(((top - 1) * 100) / ticks) / 100;
  const x = (n) => left + (n * (right - left)) / rounds,
    y = (n) => bottom - ((n - 1) * 164) / (step * ticks);
  let plot = '';
  for (let i = 0; i <= ticks; i++) {
    const val = 1 + i * step;
    plot += horizontal(left, y(val), right) + text(left - 10, y(val) + 4, val.toFixed(2) + '×', 'end');
  }
  for (let i = 0; i <= rounds; i += Math.ceil(rounds / 6)) plot += text(x(i), 208, i ? 'R' + i : '基线');
  series.forEach(({ task_id: id, points }, i) => {
    const path = points.map((p, j) => `${j ? 'L' : 'M'}${x(p.round)},${y(p.speedup)}`).join(' ');
    plot += `<g style="color:${color(i)}"><path d="${path}" class="line"/>`;
    points.forEach((p, j) => {
      const tip = esc(`${id}  R${p.round}  ${speed(p.speedup)}`);
      plot += `<a href="${taskLink(id)}" data-tip="${tip}" aria-label="${tip}" tabindex="${j === points.length - 1 ? 0 : -1}"><circle cx="${x(p.round)}" cy="${y(p.speedup)}" r="${j === points.length - 1 ? 4.5 : 3}" /></a>`;
    });
    plot += '</g>';
  });
  return (
    `<div class="legend">${series.map((s, i) => `<a href="${taskLink(s.task_id)}"><i style="--swatch:${color(i)}"></i>${esc(s.task_id)}</a>`).join('')}</div>` +
    svg(710, 218, '各轮最佳通过提速', plot)
  );
}

export function gantt(leases, tasks) {
  const rows = leases.filter((l) => Number.isFinite(l.start));
  if (!rows.length) return empty('尚未分配 GPU 租约');
  const first = rows.reduce((a, b) => Math.min(a, b.start), Infinity);
  const last = rows.reduce((a, b) => Math.max(a, b.end ?? Date.now() / 1000), first + 1);
  const x = (t) => 93 + ((t - first) * 389) / (last - first);
  let plot = '';
  const h = Math.max(5, tasks.length) * 36;
  for (let i = 0; i <= 4; i++) {
    const t = first + (i * (last - first)) / 4;
    plot += text(x(t), h + 24, clock(t).slice(0, 5)) + `<path class="gridline" d="M${x(t)} 2V${h}"/>`;
  }
  tasks.forEach((task, i) => {
    const y = 10 + 36 * i;
    plot +=
      text(0, y + 13, task.id.slice(0, 11), 'start') +
      `<rect x="93" y="${y}" width="389" height="18" rx="2" class="track"/>`;
    for (const l of rows.filter((l) => l.task_id === task.id)) {
      const tip = esc(`${task.id}  ${l.node_id}  ${clock(l.start)} – ${l.active ? '进行中' : clock(l.end)}`);
      plot += `<a href="${taskLink(task.id)}" data-tip="${tip}" aria-label="${tip}"><rect x="${x(l.start)}" y="${y}" width="${Math.max(1.5, x(l.end ?? last) - x(l.start))}" height="18" rx="2" fill="${color(i)}"/></a>`;
    }
  });
  return svg(506, h + 34, 'GPU 租约起止时间', plot);
}

export function distribution(counts) {
  const max = Math.max(1, ...Object.values(counts));
  return `<div class="bars">${Object.entries(counts)
    .map(
      ([l, n], i) =>
        `<div data-tip="${l} ${layers[i]}  ${n} 个候选"><b>${n}</b><i style="height:${(105 * n) / max}px"></i>${l}</div>`,
    )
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
        `<div class="funnel"><span>${esc(name)}</span><b>${n}</b><i style="width:${(100 * n) / list[0][1]}%"></i></div>`,
    )
    .join('');
}

export function bindTooltips() {
  const box = document.querySelector('#tooltip');
  function show(e) {
    const target = e.target.closest('[data-tip]');
    if (!target) return;
    box.textContent = target.dataset.tip;
    box.hidden = false;
    const pos = target.getBoundingClientRect();
    box.style.left =
      Math.max(8, Math.min((e.clientX || pos.left) + 12, innerWidth - box.offsetWidth - 8)) + 'px';
    box.style.top = Math.max(8, (e.clientY || pos.top) - box.offsetHeight - 12) + 'px';
  }
  for (const name of ['pointerover', 'focusin']) document.addEventListener(name, show);
  for (const name of ['pointerout', 'focusout', 'scroll', 'keydown', 'hashchange'])
    window.addEventListener(name, () => (box.hidden = true), true);
}
