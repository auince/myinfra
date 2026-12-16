import { $, request, stream, options, icon, clock, empty } from './api.mjs';
import { dashboard } from './dashboard.mjs';
import { taskList, workspace } from './tasks.mjs';
import { bindTooltips } from './charts.mjs';

let source,
  revision = 0,
  paused = false,
  session = '',
  sessions = [],
  current = '';
const page = $('#page'),
  notice = $('#notice'),
  drawer = $('#drawer');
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
  const key = route.split('/')[2];
  const switching = current !== route;
  if (switching) {
    drawer.close();
    notice.hidden = true;
    page.innerHTML = '<div class="loading" role="status">正在读取任务…</div>';
    window.scrollTo(0, 0);
    current = route;
  }
  for (const name of ['overview', 'tasks'])
    $('#' + name).setAttribute('aria-current', (taskPage ? 'tasks' : 'overview') === name ? 'page' : 'false');
  try {
    const q = session ? '?session=' + encodeURIComponent(session) : '';
    const path = key ? 'tasks/' + key : taskPage ? 'tasks' : 'overview';
    const [data, all] = await Promise.all([
      request(path + q),
      !sessions.length && taskPage ? request('overview') : null,
    ]);
    if (revision !== id) return;
    const params = new URLSearchParams(location.hash.split('?')[1]);
    const expanded = [...document.querySelectorAll('[data-turn][open]')].map((el) => el.dataset.turn);
    const scroll = ['.turns', '.canvas', '.events'].map((k) => [k, $(k)?.scrollTop, $(k)?.scrollLeft]);
    const focus = page.contains(document.activeElement) ? document.activeElement.id : null;
    sessions = all?.sessions ?? data.sessions ?? sessions;
    $('#sessions').innerHTML = options(
      [['', '全部会话'], ...sessions.map((n) => [n, n === 'Demo' ? 'Demo 演示' : n])],
      session,
    );
    if (sessions.length === 1 && !session) $('#sessions').selectedIndex = 1;
    notice.hidden = true;
    window.onresize = null;
    if (key) workspace(data, params, refresh);
    else if (!(taskPage ? data : data.tasks).length)
      page.innerHTML = empty('暂无任务。请在运行目录启动任务，或使用 --demo 预览。');
    else if (taskPage) taskList(data, params);
    else page.innerHTML = dashboard(data);
    for (const el of document.querySelectorAll('[data-turn]'))
      if (expanded.includes(el.dataset.turn)) el.open = true;
    for (const [name, y, x] of scroll) if (y || x) $(name)?.scrollTo(x, y);
    if (focus) document.getElementById(focus)?.focus({ preventScroll: true });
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
