import { createClient, createLedger, groupKey, MonitorError, sameOrigin } from './data.mjs';
import {
  el, button, link, JOB, FRESH, filterForm, runTable, taskIdentifier, panelMessage, skeleton,
  detailHeader, inference, eventTable,
} from './view.mjs';
import { training } from './charts.mjs';
import { branchState, treePanel } from './tree.mjs';
import { explorer } from './explorer.mjs';

const view = document.querySelector('#view');
const sourceSelect = document.querySelector('#source-select');
const sourceStatus = document.querySelector('#source-status');
const networkStatus = document.querySelector('#network-status');
const home = document.querySelector('#home');
const sources = { api: '同源接口', demo: '本地模拟', replay: '本地回放' };
const kinds = { awaited: '等待确认数据来源', simulated: '模拟数据（非实测）', replay: '回放数据（不用于正式验收）', live: '现场数据' };
const narrow = matchMedia('(max-width: 60rem)');
const pageTrails = new Map();
const clients = new Map();
const defaultSort = '-updated_at';
let active;

function readRoute() {
  const params = new URLSearchParams(location.search);
  const source = params.get('source');
  const type = params.get('type');
  const status = params.get('status');
  const freshness = params.get('freshness');
  const taskCursor = params.get('view') !== 'runs' && params.get('task_cursor');
  const cursor = taskCursor || params.get('cursor') || '';
  const page = Number(params.get('page'));
  const roundsCursor = params.get('round_cursor') || '';
  const roundsPage = Number(params.get('round_page'));
  const legacy = params.get('view') === 'runs';
  return {
    source: Object.hasOwn(sources, source) ? source : 'api', q: params.get('q') ?? '',
    type: ['training', 'inference'].includes(type) ? type : '',
    status: Object.hasOwn(JOB, status) ? status : '',
    freshness: Object.hasOwn(FRESH, freshness) ? freshness : '',
    sort: params.get('sort') === 'updated_at' ? 'updated_at' : defaultSort,
    cursor, taskCursor: Boolean(taskCursor), page: cursor ? Number.isSafeInteger(page) && page >= 2 ? page : 2 : 1,
    legacy, task: legacy ? null : params.get('task') || null,
    subject: legacy ? null : params.get('task_id') || null,
    roundsCursor, roundsPage: roundsCursor && Number.isSafeInteger(roundsPage) && roundsPage >= 2 ? roundsPage : 1,
    run: params.get('run') || null,
    attempt: params.get('attempt') || null,
    empty: params.get('case') === 'empty' && (source === 'demo' || source === 'replay'),
  };
}

function href(route) {
  const params = new URLSearchParams();
  if (route.source && route.source !== 'api') params.set('source', route.source);
  for (const key of ['q', 'type', 'status', 'freshness', 'run', 'attempt']) {
    if (route[key]) params.set(key, route[key]);
  }
  if (route.cursor) params.set(route.taskCursor ? 'task_cursor' : 'cursor', route.cursor);
  if (route.sort && route.sort !== defaultSort) params.set('sort', route.sort);
  if (route.cursor && route.page > 1) params.set('page', route.page);
  if (route.legacy) params.set('view', 'runs');
  if ((route.task || route.subject) && !route.legacy) {
    if (route.subject) params.set('task_id', route.subject);
    if (route.task) params.set('task', route.task);
    if (route.roundsCursor) {
      params.set('round_cursor', route.roundsCursor);
      params.set('round_page', route.roundsPage);
    }
  }
  if (route.empty) params.set('case', 'empty');
  const query = params.toString();
  return `${location.pathname}${query ? '?' + query : ''}`;
}

const listRoute = (route) => ({ ...route, run: null, attempt: null });
const firstPage = (route) => ({ ...route, cursor: '', taskCursor: false, page: 1, task: null, roundsCursor: '', roundsPage: 1 });
const clearFilters = (route) => firstPage({ ...route, q: '', type: '', status: '', freshness: '' });
const filtered = (route) => Boolean(route.q || route.type || route.status || route.freshness);

function cachedClient(route) {
  const key = route.source + (route.empty ? ':empty' : '');
  if (!clients.has(key)) {
    clients.set(key, route.source === 'api' ? Promise.resolve(createClient(sameOrigin))
      : import('./fixtures.mjs').then(({ fixtureTransport }) => {
        const kind = route.source === 'demo' ? 'simulated' : 'replay';
        return createClient(fixtureTransport({ kind, empty: route.empty }), kind);
      }));
  }
  return clients.get(key);
}

function sourceDisplay(route, response) {
  const kind = response?.kind ?? (route.source === 'api' ? 'awaited' : route.source === 'demo' ? 'simulated' : 'replay');
  const label = `${sources[route.source]} / ${kinds[kind]}${kind === 'live' && !response.acceptanceEligible ? '（不可用于正式验收）' : ''}`;
  if (sourceStatus.textContent === label) return;
  sourceStatus.textContent = label;
  sourceStatus.dataset.kind = kind;
}

function browserStatus() {
  networkStatus.hidden = navigator.onLine;
  networkStatus.textContent = navigator.onLine ? '' : '浏览器已离线，采集状态仍以接口记录为准。';
}

function navigate(route, { replace = false, restore = null, focus = 'title', note = null, from = history.state?.from } = {}) {
  history[replace ? 'replaceState' : 'pushState']({ restore, from }, '', href(route));
  mount({ focus, restore, note });
}

function restorable({ restore, focus }, target) {
  if (restore) {
    if (restore.run) {
      const selector = restore.viaRound ? '[data-round-list] [data-run-id]' : '[data-run-id]';
      const row = [...view.querySelectorAll(selector)].find((item) => item.dataset.runId === restore.run);
      (row ?? target)?.focus({ preventScroll: true });
    } else if (restore.subject) {
      const item = [...view.querySelectorAll('.task-link')].find(a => a.dataset.taskId === restore.subject);
      (item ?? target)?.focus({ preventScroll: true });
    } else if (restore.task) {
      const toggle = [...view.querySelectorAll('[data-task-key]')].find((item) => item.dataset.taskKey === restore.task);
      toggle?.focus({ preventScroll: true });
    } else if (restore.id) {
      document.getElementById(restore.id)?.focus({ preventScroll: true });
    }
    window.scrollTo(0, restore.scroll);
  } else if (focus) {
    const element = focus === 'attempt' ? view.querySelector('#attempt-select') : target;
    element?.focus({ preventScroll: true });
    if (focus === 'title') window.scrollTo(0, 0);
  }
}

function focusReplacement(container, content) {
  const focused = container.contains(document.activeElement) ? document.activeElement : null;
  const runId = focused?.dataset.runId;
  const taskId = focused?.dataset.taskId;
  const taskKey = focused?.dataset.taskKey;
  const id = focused?.id;
  container.replaceChildren(content);
  if (id) document.getElementById(id)?.focus({ preventScroll: true });
  if (taskId || taskKey) [...container.querySelectorAll('.task-link, .task-toggle')]
    .find(item => taskId ? item.dataset.taskId === taskId : item.dataset.taskKey === taskKey)?.focus({ preventScroll: true });
  if (runId) [...container.querySelectorAll('[data-run-id]')]
    .find((row) => row.dataset.runId === runId)?.focus({ preventScroll: true });
}

function mount(options = {}) {
  active?.close();
  const route = readRoute();
  const controller = new AbortController();
  const { signal } = controller;
  const cleanup = [];
  let tick;
  const session = {
    route, signal, cleanup, options, request: null,
    get alive() { return !signal.aborted; },
    denied(error) {
      if (error.status !== 401 && error.status !== 403) return false;
      // End this page's read lifetime, including concurrent rounds and trees.
      session.close();
      session.diagram?.update(null);
      if (history.state?.restore?.diagram) history.replaceState({ ...history.state, restore: null }, '');
      active = null;
      document.title = '运行监控 | myInfra';
      const retry = button('重试');
      retry.addEventListener('click', () => mount({ focus: 'title' }));
      view.replaceChildren(panelMessage('无法访问', error.message, retry));
      retry.focus();
      return true;
    },
    plan(retry, delay) {
      clearTimeout(tick);
      if (!signal.aborted) tick = setTimeout(retry, delay);
    },
    close() {
      clearTimeout(tick);
      controller.abort();
      cleanup.forEach((dispose) => dispose());
    },
  };
  active = session;
  sourceSelect.value = route.source;
  sourceDisplay(route);
  home.href = href({ source: route.source });
  browserStatus();
  document.title = route.run ? `${route.run} | myInfra 运行详情` : '运行监控 | myInfra';
  if (route.run) openDetail(session);
  else if (route.subject) openTask(session);
  else openList(session);
}

const transient = (error) => !error.protocol && (error.status == null || error.status >= 500 || error.status === 429);

function cursorTrail(key) {
  const trail = pageTrails.get(key) ?? new Map();
  pageTrails.set(key, trail);
  return trail;
}

async function previousCursor(session, query, page, trail) {
  if (page <= 2) return '';
  if (trail.has(query.cursor)) return trail.get(query.cursor);
  let cursor = '';
  const client = await cachedClient(session.route);
  const visited = new Set();
  // A pasted page URL has no history. Walk the same query from its first page.
  for (let number = 1; number < page && number <= 200; number += 1) {
    if (visited.has(cursor)) break;
    visited.add(cursor);
    const packet = await client.list({ ...query, cursor }, session.signal);
    if (packet.next === query.cursor) return cursor;
    if (!packet.next) break;
    cursor = packet.next;
  }
  return null;
}

function pageControls({ session, packet, query, page, trail, move, prefix = '' }) {
  const prev = button('上一页', { disabled: !query.cursor, id: `${prefix}previous-page` });
  const next = button('下一页', { disabled: !packet.next, id: `${prefix}next-page` });
  prev.addEventListener('click', async () => {
    prev.disabled = true;
    let cursor;
    try {
      cursor = await previousCursor(session, query, page, trail);
    } catch (error) {
      if (session.alive && session.denied(error)) return;
      cursor = null;
    }
    if (session.alive) move(cursor, Math.max(1, page - 1), prev.id);
  });
  next.addEventListener('click', () => {
    trail.set(packet.next, query.cursor);
    move(packet.next, page + 1, next.id);
  });
  return el('div', { class: 'paging-inner' }, prev, el('span', { class: 'number' },
    `第 ${page} 页${packet.next ? '' : ' / 末页'}`), next);
}

function openRounds(session, container, row, options) {
  const { route, signal } = session;
  if (row.runCount === 0) {
    container.replaceChildren(taskIdentifier(row.taskId));
    return;
  }
  const body = el('div', {}, skeleton('detail'));
  const paging = el('nav', { class: 'paging', 'aria-label': '任务轮次分页' });
  container.replaceChildren(el('div', { class: 'section-heading' }, el('h3', {}, '全部轮次'),
    el('span', { class: 'muted', id: 'round-count' }, `共 ${row.runCount ?? 1} 轮`)),
    el('p', { class: 'round-note muted' }, '按更新时间倒序，含未匹配轮次。'),
    ...(row.taskId ? [taskIdentifier(row.taskId)] : []), body, paging);
  const query = { taskId: row.taskId, cursor: route.roundsCursor, sort: defaultSort };
  const trail = cursorTrail(JSON.stringify([route.source, route.empty, 'rounds', row.taskId, route.sort]));
  const current = () => session.alive && container.isConnected;
  const move = (cursor, page, id) => navigate({
    ...route, roundsCursor: cursor ?? '', roundsPage: cursor ? page : 1,
  }, {
    focus: null,
    restore: { id: cursor === null ? null : id, task: cursor === null ? route.task : null, scroll: window.scrollY,
      diagram: session.diagram?.remember() },
    note: cursor === null ? '轮次游标已过期，已重新加载该任务的首页。' : null,
  });

  async function load() {
    try {
      const client = await cachedClient(route);
      const packet = row.taskId ? await client.list(query, signal) : { rows: [row], next: null };
      if (!current()) return;
      focusReplacement(body, packet.rows.length
        ? runTable(packet.rows, { sort: defaultSort, detailHref: (run) => href({ ...route, run: run.runId }), rounds: true })
        : panelMessage('没有可显示的轮次', '同源端未返回该任务的运行。', button('重试轮次', { 'data-round-retry': '' })));
      paging.replaceChildren(pageControls({ session, packet, query, page: route.roundsPage, trail, move, prefix: 'round-' }));
      body.querySelector('[data-round-retry]')?.addEventListener('click', load);
      if (options.restore?.viaRound || options.restore?.id?.startsWith('round-')) {
        restorable(options, view.querySelector('[data-task-key][aria-expanded="true"]'));
        options.restore = null;
      }
    } catch (error) {
      if (!current() || session.denied(error)) return;
      if (transient(error)) session.expire?.();
      if (error.status === 410 && route.roundsCursor) { move(null, 1); return; }
      const retry = button('重试轮次', { id: 'round-retry' });
      retry.addEventListener('click', load);
      focusReplacement(body, panelMessage('轮次读取失败', error.message, retry));
    }
  }

  load();
}

const taskList = route => ({ ...route, subject: null, roundsCursor: '', roundsPage: 1 });

function openTask(session) {
  const { route, signal, options } = session;
  const from = history.state?.from;
  const back = link('试验任务', href(from?.route ?? taskList(route)), { class: 'back-link', id: 'task-back' });
  const title = el('h1', { id: 'view-title', tabindex: '-1' }, '任务详情');
  const refresh = button('刷新', { id: 'task-refresh' });
  const count = el('span', { class: 'muted' });
  const heading = el('div', { class: 'task-heading' }, title, count, refresh);
  const status = el('div', { class: 'inline-status', role: 'status', hidden: true });
  const content = el('div', {}, skeleton('detail'));
  const historyBox = el('details', { class: 'task-history' });
  const rounds = el('div', { id: 'task-rounds', class: 'rounds', 'data-round-list': '' });
  const label = el('summary');
  historyBox.append(label, rounds);
  view.replaceChildren(el('nav', { class: 'crumbs', 'aria-label': '位置' }, back,
    el('span', { 'aria-hidden': 'true' }, '/'), el('span', { 'aria-current': 'page' }, '任务详情')),
  heading, status, content);
  const initial = options.restore?.diagram;
  const detailHref = run => href({ ...route, run: run.runId, attempt: run.attemptId });
  const diagram = session.diagram = explorer(detailHref, initial, signal, {
    source: route.source,
    savePosition(position) {
      if (!session.alive) return;
      history.replaceState({ ...history.state, restore: position && { diagram: position } }, '');
    },
  });
  // A version boundary belongs to this entry even when no node was selected.
  // Keep it independent of the position and never store response content.
  const floor = history.state?.treeFloor;
  const branches = treePanel(route.subject, signal, null, detailHref, diagram, session.denied, {
    floor: floor?.source === route.source ? floor : null,
    // Only a live API tree can publish a mode. Keep its independent lower
    // bound on this entry, never the marker, timestamps or display state.
    modeFloor: history.state?.modeFloor,
    saveMode(modeFloor) {
      history.replaceState({ ...history.state, modeFloor }, '');
    },
    saveVersion({ key, snapshot, detailRevision }) {
      const treeFloor = { source: route.source, key, snapshot, detailRevision };
      history.replaceState({ ...history.state, treeFloor }, '');
    },
  });
  session.expire = branches.expire;
  const empty = panelMessage('暂无优化树', '该任务尚无可显示的分支。');
  let last;
  let historyVersion;
  let reading = false;
  async function load() {
    if (reading || !session.alive) return;
    reading = true;
    refresh.setAttribute('aria-busy', 'true');
    try {
      const client = await cachedClient(route);
      const packet = await client.task(route.subject, signal);
      if (!session.alive) return;
      sourceDisplay(route, packet);
      status.hidden = true;
      const row = packet.row;
      if (!row) {
        branches.clear();
        title.textContent = '未找到任务';
        document.title = title.textContent + ' | myInfra';
        count.textContent = '';
        content.replaceChildren(panelMessage('无法定位该任务', '请检查任务编号与数据来源，或返回任务列表。'));
        last = null;
        return;
      }
      title.textContent = row.taskName ?? (row.taskId.length <= 24 ? row.taskId : '任务详情');
      document.title = title.textContent + ' | myInfra';
      count.textContent = row.runCount + ' 轮';
      if (!last || last.hasTree !== row.hasTree) {
        content.replaceChildren(row.hasTree === false ? empty : branches.element, historyBox);
        if (row.hasTree === false) branches.clear();
        historyBox.open = !!route.roundsCursor || !!options.restore?.viaRound || !!options.restore?.id?.startsWith('round-');
      }
      if (!last || row.runCount !== last.runCount) {
        label.textContent = '历史轮次与任务编号（' + row.runCount + ' 轮）';
      }
      // Do not replace an active round link, copy field or page control on
      // a poll. Catch up when focus leaves this part of the task page.
      const version = JSON.stringify([row.updatedAt, row.runCount]);
      if (!last || (version !== historyVersion && !rounds.contains(document.activeElement))) {
        historyVersion = version;
        historyBox.ontoggle = () => {
          if (historyBox.open && !rounds.querySelector('.round-body')) showRounds();
        };
        function showRounds() {
          const inner = el('div', { class: 'round-body' });
          rounds.replaceChildren(inner);
          openRounds(session, inner, row, options);
        }
        if (historyBox.open) showRounds();
        else rounds.replaceChildren();
      }
      const first = !last;
      last = row;
      if (row.hasTree !== false) await branches.refresh(client);
      if (!session.alive) return;
      if (first && !initial && !options.restore?.viaRound && !options.restore?.id?.startsWith('round-')) {
        restorable(options, title);
      }
      session.plan(load, 10_000);
    } catch (error) {
      if (!session.alive || session.denied(error)) return;
      branches.clearNotice();
      if (transient(error)) branches.expire();
      if (error.mismatch || error.status === 404) {
        branches.clear();
        last = null;
        title.textContent = '任务详情';
        document.title = title.textContent + ' | myInfra';
        count.textContent = '';
      }
      const retry = button('重试', { id: 'task-retry' });
      retry.addEventListener('click', load);
      if (!last) content.replaceChildren(panelMessage('任务读取失败', error.message, retry));
      else {
        status.replaceChildren('任务刷新失败，显示上次读取的快照，可能已过期。', error.message, retry);
        status.hidden = false;
      }
      if (transient(error)) session.plan(load, 4_000);
    } finally {
      refresh.removeAttribute('aria-busy');
      reading = false;
    }
  }
  refresh.addEventListener('click', load);
  session.request = load;
  load();
}

function openList(session) {
  const { route, signal, options } = session;
  let branches;
  const branchReturn = options.restore?.branch;
  if (branchReturn) {
    options.restore = null;
    options.focus = null;
  }
  const title = el('h1', { id: 'view-title', tabindex: '-1' }, route.legacy ? '运行记录' : '试验任务');
  const refresh = button('刷新', { id: 'list-refresh' });
  const clear = () => navigate(clearFilters(route), { focus: null });
  const form = filterForm(route);
  form.querySelector('[data-clear]').addEventListener('click', clear);
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    const data = new FormData(form);
    navigate(firstPage({
      ...route, q: String(data.get('q')).trim(), type: data.get('type'),
      status: data.get('status'), freshness: data.get('freshness'),
    }), { focus: null });
    view.querySelector('[type="submit"]').focus();
  });
  const disclosure = el('details', { class: 'filter-disclosure', open: filtered(route) || !narrow.matches },
    el('summary', {}, filtered(route) ? '筛选条件（已应用）' : '筛选条件'), form);
  const syncDisclosure = () => { disclosure.open = !narrow.matches || filtered(route); };
  narrow.addEventListener('change', syncDisclosure);
  session.cleanup.push(() => narrow.removeEventListener('change', syncDisclosure));
  const results = el('div', { id: 'run-results' }, skeleton());
  const listStatus = el('div', { class: 'inline-status', role: 'status', hidden: !options.note }, options.note);
  const paging = el('nav', { class: 'paging', 'aria-label': '运行列表分页' });
  const summaryText = el('p', { class: 'muted number' }, '读取列表…');
  const sortHref = href(firstPage({ ...route, sort: route.sort === defaultSort ? 'updated_at' : defaultSort }));
  const narrowSort = link(route.sort === defaultSort ? '最新在前' : '最早在前', sortHref, {
    class: 'narrow-sort', 'aria-label': route.sort === defaultSort ? '最新在前，切换到最早在前' : '最早在前，切换到最新在前',
  });
  view.replaceChildren(
    el('div', { class: 'page-heading' }, el('div', {}, title, el('p', { class: 'subtitle' }, '推理与训练任务')), refresh),
    disclosure,
    el('section', { class: 'run-section', 'aria-labelledby': 'table-title' },
      el('div', { class: 'section-heading run-section-head' }, el('h2', { id: 'table-title' }, route.legacy ? '运行列表' : '任务列表'),
        el('div', { class: 'section-meta' }, summaryText, el('span', { class: 'muted' }, '时间 UTC'), narrowSort)),
      listStatus, results, paging),
  );

  // Keep existing run/group page URLs readable without sending their cursors to /tasks.
  const discover = route.source === 'api' && !route.legacy && (!route.cursor || route.taskCursor);
  const query = { ...route, groupBy: route.legacy ? undefined : 'task', discover };
  const key = JSON.stringify([route.source, route.empty, route.legacy ? 'runs' : discover ? 'tasks' : 'groups',
    route.q, route.type, route.status, route.freshness, route.sort]);
  const trail = cursorTrail(key);
  let trusted;
  let reading = false;

  function render(packet) {
    const change = JSON.stringify(trusted) !== JSON.stringify(packet);
    trusted = packet;
    if (!change) return;
    if (packet.collection) form.querySelector('label[for=q]').textContent = '任务名、任务 ID、运行 ID 或模型';
    if (packet.rows.length) {
      const focusedBranch = branches?.element.contains(document.activeElement) && document.activeElement;
      focusReplacement(results, runTable(packet.rows, {
        sort: route.sort, detailHref: (run) => href({ ...route, run: run.runId }),
        taskHref: row => href({ ...route, subject: row.taskId, task: null, roundsCursor: '', roundsPage: 1 }),
        sortHref,
        grouped: !route.legacy, expandedKey: route.task,
        toggleTask: (key) => navigate({ ...route, task: route.task === key ? null : key, roundsCursor: '', roundsPage: 1 },
          { focus: null, restore: { task: key, scroll: window.scrollY } }),
      }));
      const holder = results.querySelector('#task-rounds');
      if (holder) {
        const row = packet.rows.find((item) => groupKey(item) === route.task);
        openRounds(session, holder, row, options);
        if (route.source === 'api' && row.taskId && row.hasTree !== false) {
          branches ??= treePanel(row.taskId, signal, branchReturn,
            (run) => href({ ...route, run: run.runId, attempt: run.attemptId }), null, session.denied);
          holder.prepend(branches.element);
          if (focusedBranch) focusedBranch.focus({ preventScroll: true });
        } else {
          branches = null;
        }
      }
    } else {
      const action = filtered(route) ? button('清除筛选') : button('刷新列表');
      action.addEventListener('click', filtered(route) ? clear : load);
      const empty = packet.collection ? (filtered(route) ? '没有匹配的任务' : '暂无任务')
        : (filtered(route) ? '没有匹配的运行' : '暂无运行记录');
      results.replaceChildren(panelMessage(empty,
        filtered(route) ? '试试清除筛选条件。' : '数据来源返回了空列表。', action));
    }
    summaryText.textContent = `本页 ${packet.rows.length} ${route.legacy ? '条运行' : '个任务'}`;
    focusReplacement(paging, pageControls({
      session, packet, query, page: route.page, trail,
      move: (cursor, page) => navigate({ ...firstPage(route), cursor: cursor ?? '', taskCursor: packet.collection, page: cursor ? page : 1 }, {
        note: cursor === null ? '上一页游标已不可用，已返回首页。' : null,
      }),
    }));
  }

  const status = (text) => {
    listStatus.hidden = !text;
    if (listStatus.textContent !== text) listStatus.textContent = text;
  };

  async function load() {
    if (reading) return;
    reading = true;
    refresh.setAttribute('aria-busy', 'true');
    try {
      const client = await cachedClient(route);
      const packet = await client.list(query, signal);
      if (!session.alive) return;
      sourceDisplay(route, packet);
      status(options.note ?? '');
      render(packet);
      if (branches?.element.isConnected) branches.refresh(client);
      if (!(options.restore?.viaRound || options.restore?.id?.startsWith('round-')) && (options.restore || options.focus)) {
        restorable(options, title);
        options.restore = null;
        options.focus = null;
      }
      session.plan(load, 10_000);
    } catch (error) {
      if (!session.alive || session.denied(error)) return;
      if (error.status === 410 && route.cursor) {
        navigate(firstPage(route), { replace: true, note: '列表游标已过期，已重新加载首页。' });
        return;
      }
      if (trusted) {
        status(transient(error) ? `连接中断，正在重连。保留上次列表。 ${error.message}` : error.message);
      } else {
        const retry = button('重试', { id: 'list-retry' });
        retry.addEventListener('click', load);
        focusReplacement(results, panelMessage('运行列表读取失败', error.message, retry));
        summaryText.textContent = '读取失败';
      }
      if (transient(error)) session.plan(load, 4_000);
    } finally {
      reading = false;
      refresh.removeAttribute('aria-busy');
    }
  }

  refresh.addEventListener('click', load);
  session.request = load;
  load();
}

function openDetail(session) {
  const { route, signal, options } = session;
  const header = el('div', { id: 'run-header' }, skeleton('detail'));
  const region = el('div', { id: 'event-region' });
  const back = link(route.subject ? '任务详情' : route.legacy ? '运行记录' : '试验任务', href(listRoute(route)),
    { class: 'back-link', id: 'back-link' });
  const taskCrumb = el('span', { class: 'task-crumb', hidden: true });
  view.replaceChildren(el('nav', { class: 'crumbs', 'aria-label': '位置' }, back,
    el('span', { 'aria-hidden': 'true' }, '/'), taskCrumb, el('span', { 'aria-current': 'page' }, '运行详情')), header, region);
  let detail;
  let ledger = createLedger();
  let lastRendered = { count: -1, done: false };
  let recoveryLedger;
  let recoveryNotice = '';
  let lastTrustedRead = null;
  let summaryWarning = '';
  let reading = false;
  let sealed = false;
  let blocked = false;
  let client;
  let summaryTime = 0;
  const selections = new Map();
  const chartCleanup = [];
  session.cleanup.push(() => chartCleanup.splice(0).forEach((dispose) => dispose()));

  const statusLabel = el('p', { id: 'event-status', role: 'status' }, '正在读取事件…');
  const streamNote = el('p', { class: 'muted stream-note', id: 'event-note', hidden: true });
  const readAgain = button('重试读取', { id: 'event-retry' });
  const content = el('div', { id: 'event-content' }, skeleton('detail'));
  const raw = el('details', { class: 'raw-events', id: 'raw-events', hidden: true });

  function streamStatus(message, note = '') {
    if (statusLabel.textContent !== message) statusLabel.textContent = message;
    streamNote.hidden = !note;
    if (streamNote.textContent !== note) streamNote.textContent = note;
  }

  function prepareContent() {
    const title = detail.selected.type === 'training' ? '训练曲线' : detail.selected.type === 'inference' ? '推理指标' : '尝试事件';
    region.replaceChildren(el('section', { class: 'event-section', 'aria-labelledby': 'event-title' },
      el('div', { class: 'section-heading event-section-head' }, el('h2', { id: 'event-title' }, title), readAgain),
      el('div', { class: 'stream-status' }, statusLabel, streamNote),
      content, raw));
  }

  function drawData(done, force = false) {
    const records = ledger.events;
    if (!force && records.length === lastRendered.count && done === lastRendered.done) return;
    lastRendered = { count: records.length, done };
    const run = detail.selected;
    const ended = done || Boolean(run.finishedAt) || ['succeeded', 'failed', 'cancelled', 'invalid'].includes(run.status);
    chartCleanup.splice(0).forEach((dispose) => dispose());
    if (run.type === 'training') focusReplacement(content, training(run, records, ended, selections, chartCleanup));
    else if (run.type === 'inference') focusReplacement(content, inference(run, records, ended));
    else content.replaceChildren(panelMessage('运行类型未知', '可在原始事件中查看采集记录。'));
    raw.hidden = !records.length;
    if (records.length) {
      const keepFocus = raw.querySelector('summary') === document.activeElement;
      raw.replaceChildren(el('summary', {}, `原始事件（${records.length}）`), eventTable(records));
      if (keepFocus) raw.querySelector('summary').focus({ preventScroll: true });
    }
  }

  async function loadHeader({ quiet = false } = {}) {
    try {
      client ??= await cachedClient(route);
      const next = await client.detail(route.run, detail?.selected.attemptId ?? route.attempt, signal);
      if (!session.alive) return false;
      const first = !detail;
      const changed = JSON.stringify(detail) !== JSON.stringify(next);
      detail = next;
      sourceDisplay(route, next);
      const task = next.current.taskName ?? next.current.taskId;
      taskCrumb.hidden = !task;
      if (task) taskCrumb.replaceChildren(task, el('span', { 'aria-hidden': 'true' }, '/'));
      summaryTime = Date.now();
      summaryWarning = '';
      if (changed) {
        const keepOpen = header.querySelector('details')?.open;
        const markup = detailHeader(detail);
        if (keepOpen) markup.querySelector('details').open = true;
        focusReplacement(header, markup);
        const picker = header.querySelector('#attempt-select');
        const choose = (attempt) => navigate({ ...route, attempt }, { focus: 'attempt', restore: options.restore });
        picker.setAttribute('aria-keyshortcuts', 'ArrowLeft ArrowRight');
        picker.addEventListener('change', () => choose(picker.value));
        picker.addEventListener('keydown', (event) => {
          if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
          event.preventDefault();
          const next = picker.options[picker.selectedIndex + (event.key === 'ArrowLeft' ? -1 : 1)];
          if (next) choose(next.value);
        });
      }
      if (!first) return true;
      prepareContent();
      restorable({ focus: options.focus, restore: null }, header.querySelector('h1'));
      return true;
    } catch (error) {
      if (!session.alive || session.denied(error)) return false;
      if (quiet) {
        summaryWarning = `摘要更新失败，保留上次记录。 ${error.message}`;
        summaryTime = Date.now();
        return false;
      }
      const retry = button('重试', { id: 'detail-retry' });
      retry.addEventListener('click', start);
      focusReplacement(header, panelMessage('运行详情读取失败', error.message, retry));
      if (transient(error)) session.plan(start, 4_000);
      return false;
    }
  }

  function trustedTime() {
    return lastTrustedRead ? `末次可信读取 ${lastTrustedRead}。` : '';
  }

  async function readEvents({ manual = false } = {}) {
    if (reading || (!manual && (sealed || blocked))) return;
    if (manual && blocked) recoveryLedger = null;
    reading = true;
    readAgain.setAttribute('aria-busy', 'true');
    try {
      if (manual || Date.now() - summaryTime >= 10_000) await loadHeader({ quiet: true });
      if (!session.alive) return;
      const target = detail.selected.attemptId;
      let batch;
      const ledgerInUse = recoveryLedger ?? ledger;
      try {
        batch = await client.events(route.run, target, ledgerInUse.after, signal);
      } catch (error) {
        if (!session.alive) return;
        if (error.status === 410) {
          if (recoveryLedger || error.firstAvailable == null || error.lastSeq == null
            || error.firstAvailable > error.lastSeq || error.firstAvailable - 1 <= ledgerInUse.after) {
            throw new MonitorError('事件游标已过期，但接口没有提供有效的补读边界。已保留最后可信记录。',
              { protocol: true });
          }
          recoveryNotice = '事件游标已过期，正在重新读取可用范围。';
          recoveryLedger = createLedger({ retainedFrom: error.firstAvailable, lastSeq: error.lastSeq });
          streamStatus(recoveryNotice, trustedTime());
          session.plan(readEvents, 0);
          return;
        }
        throw error;
      }
      if (!session.alive) return;
      sourceDisplay(route, batch);
      const { advanced, done } = ledgerInUse.append(batch);
      if (recoveryLedger) {
        ledger = recoveryLedger;
        recoveryLedger = null;
        recoveryNotice = ledger.gap ? '' : '游标过期后已重新读取可用事件。';
        lastRendered.count = -1;
      }
      if (ledger.events.length) lastTrustedRead = new Date().toISOString();
      blocked = false;
      sealed = done;
      const note = [
        ledger.gap ? `历史序号 1–${ledger.gap} 已不可补读。` : recoveryNotice,
        summaryWarning,
      ].filter(Boolean).join(' ');
      if (ledger.pending) streamStatus(`事件存在缺口，正在从序号 ${ledger.after + 1} 补读。`, note);
      else if (done) streamStatus('已读完封存尾页', note);
      else if (batch.more) streamStatus('正在补读后续事件…', note);
      else if (detail.selected.finishedAt) streamStatus('尝试已结束，正在核对封存状态。', note);
      else streamStatus('正在订阅增量事件', note);
      drawData(done);
      if (!done) session.plan(readEvents, batch.more && advanced ? 30 : 3_000);
    } catch (error) {
      if (!session.alive || session.denied(error)) return;
      blocked = !transient(error);
      streamStatus(blocked ? error.message : '连接中断，正在重连', [trustedTime(), blocked ? '' : error.message, recoveryNotice].filter(Boolean).join(' '));
      if (lastRendered.count < 0) content.replaceChildren(panelMessage('暂时无法读取事件',
        '运行信息仍可查看。可使用“重试读取”重新连接。'));
      if (!blocked) session.plan(readEvents, 4_000);
    } finally {
      reading = false;
      readAgain.removeAttribute('aria-busy');
    }
  }

  async function start() {
    if (reading) return;
    reading = true;
    const ready = await loadHeader();
    reading = false;
    if (ready) readEvents();
  }

  readAgain.addEventListener('click', () => readEvents({ manual: true }));
  session.request = () => detail ? readEvents({ manual: true }) : start();
  start();
}

document.addEventListener('click', (event) => {
  const anchor = event.target.closest('a[data-route], #home');
  if (!anchor || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.defaultPrevented) return;
  if (anchor.origin !== location.origin) return;
  event.preventDefault();
  const current = active?.route ?? readRoute();
  if (anchor.id === 'task-back') {
    const from = history.state?.from;
    navigate(from?.route ?? taskList(current), { restore: from?.restore, from: null });
    return;
  }
  if (anchor.id === 'back-link') {
    navigate(listRoute(current), { restore: history.state?.restore ?? { run: current.run, scroll: 0 } });
    return;
  }
  let restore;
  let from = history.state?.from;
  if (anchor.dataset.taskId) {
    from = { route: current, restore: { subject: anchor.dataset.taskId, scroll: window.scrollY } };
    history.replaceState({ restore: from.restore }, '', location.href);
  } else if (anchor.dataset.branchId && active.diagram) {
    restore = { diagram: active.diagram.remember(anchor), scroll: window.scrollY };
  } else if (anchor.dataset.branchId) {
    restore = { branch: branchState(anchor.closest('.optimization-tree'), anchor) };
  } else if (anchor.dataset.runId) {
    restore = { run: anchor.dataset.runId, scroll: window.scrollY, viaRound: Boolean(anchor.closest('[data-round-list]')),
      diagram: active.diagram?.remember() };
  }
  if (restore) history.replaceState({ ...history.state, restore, from }, '', location.href);
  history.pushState({ restore, from: anchor.id === 'home' ? null : from }, '', anchor.href);
  mount({ focus: 'title', restore });
});

sourceSelect.addEventListener('change', () => navigate({ source: sourceSelect.value }, { focus: null }));
window.addEventListener('popstate', () => mount({ focus: 'title', restore: history.state?.restore }));
window.addEventListener('offline', () => {
  browserStatus();
  active?.expire?.();
});
window.addEventListener('online', () => {
  browserStatus();
  if (active?.route.source === 'api') active.request?.();
});
history.scrollRestoration = 'manual';
const entry = readRoute();
mount(entry.subject && !entry.run ? { restore: history.state?.restore } : {});
