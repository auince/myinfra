export async function request(path, body, method = body ? "POST" : "GET") {
  const response = await fetch(
    '/api/v1/' + path,
    body
      ? {
          method,
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        }
      : { method },
  );
  if (response.status === 409) throw Error('多个会话有同名任务，请在任务列表选择会话。');
  if (!response.ok)
    throw Error(response.status === 404 ? '任务不存在或已移走。' : '无法读取任务数据，请检查服务后重试。');
  return response.json();
}

export function stream(update, status, query = '') {
  const source = new EventSource('/api/v1/stream' + query);
  source.onopen = () => status('实时');
  source.onerror = () => status('重连中');
  source.addEventListener('update', update);
  return source;
}

export const $ = (selector) => document.querySelector(selector);
export const esc = (value) =>
  String(value ?? '—').replace(
    /[&<>"']/g,
    (char) =>
      ({
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#39;',
      })[char],
  );
export const speed = (n) => (Number.isFinite(n) ? n.toFixed(3) + '×' : '—');
export const pct = (n) => (Number.isFinite(n) ? (100 * n).toFixed(1) + '%' : '—');
export const clock = (t) => (t ? new Date(t * 1000).toLocaleTimeString('zh-CN', { hour12: false }) : '—');
export function scopeQuery(node, session) {
  const q = new URLSearchParams();
  if (node) q.set('node', node);
  if (session) q.set('session', session);
  return q.size ? '?' + q : '';
}
export function taskScope(id) {
  const parts = id.split('::');
  return scopeQuery(parts.length === 3 ? parts[0] : 'local', parts.at(-2));
}
export const taskLink = (id) => '#/tasks/' + encodeURIComponent(id) + taskScope(id);
export const empty = (message) => `<div class="empty">${esc(message)}</div>`;
export const options = (values, selected) =>
  values
    .map(
      ([key, name]) =>
        `<option value="${esc(key)}" ${key === selected ? 'selected' : ''}>${esc(name)}</option>`,
    )
    .join('');
export const labels = {
  SCREEN_ONLY: '仅初筛', BUILD_REJECT: '构建失败', FAST_REJECT: '快拒', PASS: '通过', REJECT: '未通过', INVALID: '无效',
  converged: '已收敛', blocked: '受阻', screen_only: '仅初筛', isolated: '沙箱隔离', trusted: '受信任',
  online: '在线', offline: '离线', degraded: '降级', connecting: '连接中', disabled: '已停用',
  local: '本地', http: 'HTTP 节点', ssh: 'SSH 主机',
  running: '运行中',
  unknown: '状态未知',
  frozen: '余额封存中',
  completed: '已完成',
  queued: '已入队',
  failed: '失败',
  paused: '暂停',
  stopped: '已停止',
  applied: '已投递',
  delivered: '已投递',
  adopted: '已采纳',
  executed: '已执行',
  verified: '已验证',
  answered: '总控已回复',
  director: '总控',
  optimizer: '优化者',
  verdict: '评测',
  user: '人工建议',
};
export const badge = (name, label) =>
  `<span class="pill ${esc(name)}">${esc(label ?? labels[name] ?? name)}</span>`;
export const layers = ['运行时逻辑', '计算语义', '全图规划', '子图优化', '算子算法', '硬件映射'];
export const colors = ['blue', 'teal', 'amber', 'violet', 'rose', 'indigo', 'slate'];
export const color = (i) => `var(--${colors[i % colors.length]})`;
const paths = {
  server: 'M3 3h18v7H3zM3 14h18v7H3zM6 6.5h2M6 17.5h2',
  plus: 'M12 4v16M4 12h16',
  trash: 'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7M14 10v7',
  plug: 'M8 3v5m8-5v5M5 8h14v3a7 7 0 0 1-14 0zM12 18v4',
  snow: 'M12 2v20M3 7l18 10M3 17 21 7M9 4l3 3 3-3M9 20l3-3 3 3',
  moon: 'M21 13.5A9.3 9.3 0 0 1 10.5 3 9.3 9.3 0 1 0 21 13.5Z',
  sun: 'M17 12a5 5 0 1 0-10 0 5 5 0 1 0 10 0M12 1v2M12 21v2M1 12h2M21 12h2M4 4l1.5 1.5M18.5 18.5L20 20M4 20l1.5-1.5M18.5 5.5L20 4',
  search: 'M17 10a7 7 0 1 0-14 0 7 7 0 1 0 14 0M15 15l6 6',
  star: 'M12 2l3 6.6 7 1-5 5 .99 7L12 18.3l-6.2 3.3 1.1-7L2 9.6l7-1z',
  copy: 'M8 8h13v13H8zM16 5V3H3v13h2',
  file: 'M5 2h9l5 5v15H5zM14 2v6h5M9 13h6M9 17h4',
  up: 'M5 17 17 5M6 5h11v11',
  down: 'M5 5l12 12M6 17h11V6',
  disk: 'M5 4h14l3 10v6H2v-6zM2 14h20M6 17h1M10 17h1',
  dashboard: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  tasks: 'M9 5h12M9 12h12M9 19h12M3 5h1M3 12h1M3 19h1',
  activity: 'M2 12h5l4-9 4 18 3-9h4',
  pause: 'M8 5v14M16 5v14',
  play: 'M6 4l13 8-13 8z',
  refresh: 'M20 5v6h-6M4 19v-6h6M20 11a8 8 0 0 0-15-3M4 13a8 8 0 0 0 15 3',
  check: 'M21 12a9 9 0 1 1-5-8M8 11l4 4 9-10',
  chart: 'M3 3v18h18M7 15l4-5 4 2 6-8',
  chip: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3',
  branch:
    'M6 8v8M6 13c0-5 12 0 12-5M6 8a3 3 0 1 0 0-6 3 3 0 0 0 0 6M18 8a3 3 0 1 0 0-6 3 3 0 0 0 0 6M6 22a3 3 0 1 0 0-6 3 3 0 0 0 0 6',
  chat: 'M4 3h16a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2H9l-6 4v-5L2 5a2 2 0 0 1 2-2M7 9h10M7 13h6',
  close: 'M5 5l14 14M19 5L5 19',
  next: 'M9 6l6 6-6 6',
  api: 'M8 6l-6 6 6 6M16 6l6 6-6 6M14 3l-4 18',
  send: 'M3 3l19 9-19 9 3-9zM6 12h15',
  fit: 'M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6',
};
export const icon = (name) =>
  `<svg class="icon" aria-hidden="true" viewBox="0 0 24 24"><path d="${paths[name]}"/></svg>`;
export function setFilter(name, value) {
  const [path, query] = location.hash.split('?');
  const q = new URLSearchParams(query);
  if (value) q.set(name, value);
  else q.delete(name);
  history.replaceState(null, '', path + (q.size ? '?' + q : ''));
}

export function delta(change, suffix = '%', digits = 2, title = '相对基线') {
  if (!Number.isFinite(change)) return '';
  const value = Number(change.toFixed(digits));
  const direction = value > 0 ? 'up' : value < 0 ? 'down' : '';
  return `<span class="delta ${direction}" title="${esc(title)}">${direction ? icon(direction) : ''}${value > 0 ? '+' : ''}${value.toFixed(digits)}${esc(suffix)}</span>`;
}
export const gain = (speedup) => (Number.isFinite(speedup) ? delta((speedup - 1) * 100) : '');

export function chips(name, title, values, selected) {
  return `<div class="chips" role="group" aria-label="${esc(title)}" data-group="${esc(name)}">
    ${values.map(([id, label]) => `<button type="button" data-value="${esc(id)}" aria-pressed="${selected === id}">${esc(label)}</button>`).join('')}
  </div>`;
}

export function bindChips(root, params, draw) {
  for (const group of root.querySelectorAll('[data-group]')) {
    group.onclick = (event) => {
      const button = event.target.closest('[data-value]');
      if (!button) return;
      const key = group.dataset.group;
      if (key === 'node') {
        const filter = $('#node-filter');
        filter.value = button.dataset.value;
        filter.dispatchEvent(new Event('change'));
        return;
      }
      params.set(key, button.dataset.value);
      setFilter(key, button.dataset.value);
      for (const item of group.children) item.setAttribute('aria-pressed', item === button);
      draw();
    };
  }
}

export function generation(depth) {
  let name = '';
  while (depth > 0) {
    name = String.fromCharCode(65 + ((depth - 1) % 26)) + name;
    depth = Math.floor((depth - 1) / 26);
  }
  return name || 'base';
}
