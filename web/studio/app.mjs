import { $, request, sessionQuery, stream, options, icon, clock, empty } from './api.mjs';
import { dashboard } from './dashboard.mjs';
import { taskList, workspace } from './tasks.mjs';
import { bindTooltips } from './charts.mjs';

let source,
  cleanup,
  revision = 0,
  paused = false,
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
    location.hash = '#/tasks';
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
    case 't':
      $('#theme').click();
      break;
    case '1':
      location.hash = '#/';
      break;
    case '2':
      location.hash = '#/tasks';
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
  else source = stream(refresh, status);
}
async function refresh() {
  const id = ++revision;
  const [route] = location.hash.split('?');
  const taskPage = route.startsWith('#/tasks');
  const key = taskPage && route.split('/')[2];
  const params = new URLSearchParams(location.hash.split('?')[1]);
  if (key) {
    const task = new URLSearchParams('id=' + key).get('id');
    session = params.get('session') || (task.includes('::') ? task.split('::')[0] : '');
  }
  const view = route + sessionQuery(session);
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
  for (const name of ['overview', 'tasks'])
    $('#' + name).setAttribute('aria-current', (taskPage ? 'tasks' : 'overview') === name ? 'page' : 'false');
  try {
    const q = sessionQuery(session);
    const path = key ? 'tasks/' + key : taskPage ? 'tasks' : 'overview';
    const [data, all] = await Promise.all([
      request(path + q),
      !sessions.length && taskPage ? request('overview') : null,
    ]);
    if (revision !== id) return;
    // Pin a legacy bare link as soon as it resolves, including across live refreshes.
    if (key && key !== encodeURIComponent(data.task.id)) {
      session = data.task.session;
      params.set('session', session);
      const canonical = '#/tasks/' + encodeURIComponent(data.task.id);
      current = canonical + sessionQuery(session);
      history.replaceState(null, '', canonical + '?' + params);
    }
    const expanded = [...document.querySelectorAll('[data-turn][open]')].map((el) => el.dataset.turn);
    const scroll = ['.turns', '.canvas'].map((k) => [k, $(k)?.scrollTop, $(k)?.scrollLeft]);
    const focus = page.contains(document.activeElement) ? document.activeElement : null;
    const caret = focus?.selectionStart;
    const end = focus?.selectionEnd;
    sessions = all?.sessions ?? data.sessions ?? sessions;
    $('#sessions').innerHTML = options(
      [['', '全部会话'], ...sessions.map((n) => [n, n === 'Demo' ? 'Demo 演示' : n])],
      session,
    );
    if (sessions.length === 1 && !session) $('#sessions').selectedIndex = 1;
    notice.hidden = true;
    $('#tooltip').hidden = true;
    cleanup?.();
    if (key) cleanup = workspace(data, params, refresh);
    else if (!(taskPage ? data : data.tasks).length)
      page.innerHTML = empty('暂无任务。请在运行目录启动任务，或使用 --demo 预览。');
    else if (taskPage) taskList(data, params);
    else dashboard(data, session);
    for (const el of document.querySelectorAll('[data-turn]'))
      if (expanded.includes(el.dataset.turn)) el.open = true;
    for (const [name, y, x] of scroll) if (y || x) $(name)?.scrollTo(x, y);
    if (focusSearch && $('#search')) {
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
$('#sessions').onchange = (e) => {
  session = e.target.value;
  if (location.hash.startsWith('#/tasks/')) location.hash = '#/tasks';
  else refresh();
};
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
