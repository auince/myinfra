import { machines, machineBar, visibleNodes } from './nodes.mjs';
import { $, request, scopeQuery, stream, options, icon, clock, empty } from './api.mjs';
import { dashboard } from './dashboard.mjs';
import { taskList, workspace } from './tasks.mjs';
import { bindTooltips } from './charts.mjs';

const bar = $('#machine-bar');
let lastTasks = [], lastBar = '';
let source,
  cleanup,
  revision = 0,
  paused = false,
  node = '', streamScope = '',
  session = '',
  sessions = [],
  current,
  focusSearch = false;
const page = $('#page'),
  notice = $('#notice'),
  drawer = $('#drawer');
const themeKey = 'myinfra_studio_theme';
function setTheme(dark) {
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  const button = $('#theme');
  button.setAttribute('aria-pressed', dark);
  button.title = (dark ? '切换到亮色' : '切换到深色') + ' (T)';
  button.innerHTML = icon(dark ? 'sun' : 'moon') + '<kbd>T</kbd>';
}
let savedTheme;
try {
  savedTheme = localStorage.getItem(themeKey);
} catch {
  /* Storage can be disabled. */
}
setTheme(savedTheme === 'dark');
$('#theme').onclick = () => {
  setTheme(document.documentElement.dataset.theme !== 'dark');
  try {
    localStorage.setItem(themeKey, document.documentElement.dataset.theme);
  } catch {
    /* Session only. */
  }
};
$('#find').innerHTML = icon('search') + '<kbd>/</kbd>';
$('#find').onclick = () => {
  if ($('#search')) $('#search').select();
  else {
    focusSearch = true;
    location.hash = $('#tasks').hash;
  }
};
window.addEventListener('keydown', (event) => {
  if (
    event.defaultPrevented ||
    event.isComposing ||
    event.repeat ||
    event.altKey ||
    event.ctrlKey ||
    event.metaKey ||
    event.target.isContentEditable ||
    event.target.closest?.('input,textarea,select')
  )
    return;
  if (event.key === 'Escape' && drawer.open) {
    $('#close').click();
    return;
  }
  switch (event.key.toLowerCase()) {
    case '[':
    case ']': {
      const buttons = [...bar.querySelectorAll('[data-switch-node]')];
      if (!buttons.length) return;
      const index = buttons.findIndex(b => b.getAttribute('aria-pressed') === 'true');
      const next = buttons[(index + (event.key === ']' ? 1 : -1) + buttons.length) % buttons.length];
      next.focus({ preventScroll: true });
      next.click();
      break;
    }
    case 't':
      $('#theme').click();
      break;
    case '1':
      location.hash = $('#overview').hash;
      break;
    case '2':
      location.hash = $('#tasks').hash;
      break;
    case '3':
      location.hash = $('#nodes').hash;
      break;
    case '/':
      $('#find').click();
      break;
    default:
      return;
  }
  event.preventDefault();
});

function status(label) {
  $('#live').innerHTML = icon('activity') + label;
  $('#live').className = label === '实时' ? 'good' : '';
}
function updateSource() {
  source?.close();
  $('#pause').innerHTML = icon(paused ? 'play' : 'pause');
  const label = paused ? '继续更新' : '暂停更新';
  $('#pause').title = label;
  $('#pause').setAttribute('aria-label', label);
  if (paused) status('已暂停');
  else source = stream(refresh, status, streamScope);
}
function setNavigation(q) {
  $('#tasks').href = '#/tasks' + q;
  $('#overview').href = '#/' + q;
  $('#nodes').href = '#/nodes' + q;
}

function switchMachine(targetNodeId) {
  const [route] = location.hash.split('?');
  const scope = scopeQuery(targetNodeId, '');
  if (!route.startsWith('#/tasks/')) {
    location.hash = (route || '#/') + scope;
    return;
  }
  const tasks = lastTasks.filter(t => t.node_id === targetNodeId);
  const next = tasks.find(t => t.status === 'running') || tasks[0];
  location.hash = next ? '#/tasks/' + encodeURIComponent(next.id) : '#/tasks' + scope;
}

bar.onclick = event => {
  const button = event.target.closest('[data-switch-node]');
  if (button) switchMachine(button.dataset.switchNode);
};

function renderMachineBar(nodes, allTasks) {
  const html = machineBar(nodes, node, allTasks);
  if (html === lastBar) return;
  lastBar = html;
  const focus = bar.contains(document.activeElement) ? document.activeElement : null;
  const left = bar.scrollLeft;
  const changed = bar.querySelector('.active')?.dataset.switchNode !== node;
  bar.innerHTML = html;
  if (focus) {
    const target = [...bar.children].find(el => el.dataset.switchNode === focus.dataset.switchNode);
    target?.focus({ preventScroll: true });
  }
  bar.scrollTo({ left, behavior: 'instant' });
  if (changed) bar.querySelector('.active')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
}

async function refresh() {
  const id = ++revision;
  const [route] = location.hash.split('?');
  const taskPage = route.startsWith('#/tasks');
  const key = taskPage && route.split('/')[2];
  const params = new URLSearchParams(location.hash.split('?')[1]);
  const fleetPage = route === '#/nodes';
  const parts = new URLSearchParams('id=' + (key || '')).get('id').split('::');
  node = params.get('node') || (parts.length === 3 ? parts[0] : parts.length === 2 ? 'local' : '');
  session = params.get('session') || parts.at(-2) || '';
  const q = scopeQuery(node, session);
  setNavigation(q);
  if (streamScope !== q) {
    streamScope = q;
    updateSource();
  }
  const view = route + q;
  const switching = current !== view;
  if (switching) {
    cleanup?.();
    cleanup = undefined;
    drawer.close();
    document.body.classList.remove('chat-open');
    $('#tooltip').hidden = true;
    if (route !== '#/tasks') focusSearch = false;
    notice.hidden = true;
    page.innerHTML = '<div class="loading" role="status">正在读取任务…</div>';
    window.scrollTo(0, 0);
    current = view;
  }
  for (const name of ['overview', 'tasks', 'nodes'])
    $('#' + name).setAttribute('aria-current', (fleetPage ? 'nodes' : taskPage ? 'tasks' : 'overview') === name ? 'page' : 'false');
  try {
    const path = key ? 'tasks/' + key : taskPage ? 'tasks' : fleetPage ? 'nodes' : 'overview';
    const [data, all, summaries] = await Promise.all([
      request(path + q),
      taskPage ? request('nodes') : null,
      key ? request('tasks') : null,
    ]);
    const nodes = all ?? (fleetPage ? data : data.nodes);
    if (revision !== id) return;
    const allTasks = summaries ?? (fleetPage ? [] : taskPage ? data : data.tasks);
    if (key) {
      node = data.task.node_id;
      lastTasks = allTasks;
    }
    renderMachineBar(nodes, allTasks);
    // Pin a legacy bare link as soon as it resolves, including across live refreshes.
    if (key && key !== encodeURIComponent(data.task.id)) {
      session = data.task.session;
      params.set('session', session);
      const resolvedScope = scopeQuery(node, session);
      setNavigation(resolvedScope);
      const canonical = '#/tasks/' + encodeURIComponent(data.task.id);
      current = canonical + resolvedScope;
      history.replaceState(null, '', canonical + '?' + params);
    }
    const expanded = [...document.querySelectorAll('[data-turn][open]')].map((el) => el.dataset.turn);
    const firstWorkspace = key && !$('.sibling-tasks');
    const scroll = ['.turns', '.canvas', '.sibling-tasks', '.live-telemetry-strip'].map((k) => [k, $(k)?.scrollTop, $(k)?.scrollLeft]);
    const focus = page.contains(document.activeElement) ? document.activeElement : null;
    const caret = focus?.selectionStart;
    const end = focus?.selectionEnd;
    $('#node-filter').innerHTML = options([['', '全部机器'], ...visibleNodes(nodes).map(n => [n.id,n.name])], node);
    sessions = [...new Set(nodes.filter(n => !node || n.id === node).flatMap(n => n.sessions))];
    $('#sessions').innerHTML = options(
      [['', '全部会话'], ...sessions.map((n) => [n, n === 'Demo' ? 'Demo 演示' : n])],
      session,
    );

    notice.hidden = true;
    $('#tooltip').hidden = true;
    cleanup?.();
    if (fleetPage) machines(nodes, node, refresh);
    else if (key) cleanup = workspace(data, params, refresh, allTasks.filter(t => t.node_id === node));
    else if (!taskPage && !data.tasks.length && !nodes.length)
      page.innerHTML = empty('暂无任务。请在运行目录启动任务，或使用 --demo 预览。');
    else if (taskPage) taskList(data, params);
    else dashboard(data, q, nodes.find(n => n.id === node));
    for (const el of document.querySelectorAll('[data-turn]'))
      if (expanded.includes(el.dataset.turn)) el.open = true;
    for (const [name, y, x] of scroll) if (y || x) $(name)?.scrollTo({ left: x, top: y, behavior: 'instant' });
    if (firstWorkspace) $('.sibling-tab[aria-current]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    if (focus?.matches('.sibling-tab')) {
      [...document.querySelectorAll('.sibling-tab')].find(a => a.href === focus.href)?.focus({ preventScroll: true });
    } else if (focusSearch && $('#search')) {
      $('#search').select();
      focusSearch = false;
    } else if (focus?.id) {
      const target = document.getElementById(focus.id);
      target?.focus({ preventScroll: true });
      if (caret != null) target?.setSelectionRange(caret, end);
    }
    $('#updated').textContent = clock(Date.now() / 1000);
  } catch (error) {
    if (revision !== id) return;
    if ($('.loading')) page.replaceChildren();
    notice.textContent = error.message + ' ';
    const retry = document.createElement('button');
    retry.textContent = '重试';
    retry.onclick = refresh;
    notice.append(retry);
    notice.hidden = false;
  }
}

$('#refresh').innerHTML = icon('refresh');
$('#overview').insertAdjacentHTML('afterbegin', icon('dashboard'));
$('#tasks').insertAdjacentHTML('afterbegin', icon('tasks'));
$('#refresh').onclick = refresh;
$('#pause').onclick = () => {
  paused = !paused;
  updateSource();
};
$('#nodes').insertAdjacentHTML('afterbegin', icon('server'));
function changeScope(machine, run) {
  const [route, query] = location.hash.split('?');
  const params = new URLSearchParams(query);
  const detail = route.startsWith('#/tasks/');
  const next = detail ? new URLSearchParams() : params;
  for (const [key, value] of [['node', machine], ['session', run]])
    if (value) next.set(key, value);
    else next.delete(key);
  location.hash = (detail ? '#/tasks' : route || '#/') + (next.size ? '?' + next : '');
}
$('#sessions').onchange = e => changeScope(node, e.target.value);
$('#node-filter').onchange = e => switchMachine(e.target.value);
page.onclick = (e) => {
  const row = e.target.closest('[data-href]');
  if (row && !e.target.closest('a')) location.hash = row.dataset.href;
};
$('.skip').onclick = (event) => {
  event.preventDefault();
  $('#content').focus();
};
window.addEventListener('hashchange', refresh);
bindTooltips();
refresh();
updateSource();
