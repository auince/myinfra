import { nextTree, olderTree } from './data.mjs';
import { button, el, link, time } from './view.mjs';

export const EXECUTION = {
  queued: '排队中', running: '运行中', succeeded: '已完成', failed: '失败', cancelled: '已取消',
};
export const ANALYSIS = {
  none: '无分析', pending: '待分析', claimed: '分析中', submitted: '已提交', skipped: '已跳过',
};
export const ADOPTION = { baseline: '原始基线', trial: '仅试跑' };
const SUGGESTION = { explore: '继续探索', stop: '停止扩展', diagnose: '排查原因' };
export const TREE = { running: '进行中', stopped: '已停止', completed: '已结束', exhausted: '预算已用尽' };
const PHASE = {
  planning_pending: '等待领取规划', planning_claimed: '规划已领取', working: '处理中', backoff: '退避等待',
  reconcile: '待对账', stopped: '已停止', completed: '已完成', exhausted: '已终止',
};
const REASON = {
  initial: '首次规划', drained: '队列已空，补充规划', empty: '响应为空', invalid: '响应无效',
  temporary: '暂时不可用', rejected: '全部被拒绝', duplicate: '全部重复', stopped: '已停止',
  target: '已达目标', node_limit: '达到节点上限', model_limit: '达到模型调用上限',
  gpu_limit: '达到 GPU 用时上限', wall_limit: '达到墙钟时间上限', baseline_failed: '基线失败',
};
const BUDGET = {
  nodes: '节点', depth: '深度', parallel: '并发', analyses: '分析', model_calls: '模型调用',
  gpu_seconds: 'GPU 时间', wall_seconds: '墙钟时间',
};
export const named = (names, key) => Object.hasOwn(names, key) ? names[key] : '未知';
const text = value => typeof value === 'string' && value.trim() ? value : null;

// Only unique, explicitly rooted nodes can form a lineage. Quarantine duplicates,
// cycles and detached subtrees instead of reparenting them to the baseline.
export function hierarchy({ rootId, nodes }) {
  const byId = new Map();
  for (const node of nodes) {
    if (text(node.id)) byId.set(node.id, byId.has(node.id) ? null : node);
  }
  const root = byId.get(rootId);
  const children = new Map();
  for (const node of nodes) {
    if (byId.get(node.id) !== node || !byId.get(node.parentId)) continue;
    if (!children.has(node.parentId)) children.set(node.parentId, []);
    children.get(node.parentId).push(node);
  }
  const ordered = [];
  const seen = new Set();
  const pending = root?.parentId === null ? [{ node: root, depth: 0 }] : [];
  while (pending.length) {
    const { node, depth } = pending.pop();
    if (seen.has(node)) continue;
    seen.add(node);
    const next = children.get(node.id) ?? [];
    ordered.push({ node, depth, hasChildren: next.length > 0 });
    for (let i = next.length - 1; i >= 0; i--) pending.push({ node: next[i], depth: depth + 1 });
  }
  return { ordered, detached: nodes.filter(node => !seen.has(node)) };
}

const percent = new Intl.NumberFormat('zh-CN', {
  style: 'percent', signDisplay: 'exceptZero', maximumSignificantDigits: 6,
});
export const gainText = ratio => Number.isFinite(ratio) ? percent.format(ratio) : '未知';

export function fact(label, value) {
  return el('div', {}, el('dt', {}, label), el('dd', {}, value));
}

export function loopStatus({ state, loop }, compact = false) {
  const { phase, reason, round, retryAt, unresolvedRuns, unresolvedCalls, budget } = loop;
  // A startup round is only a compatibility value until planning is explicit.
  const hasOpportunity = round > 1 || phase === 'planning_pending' || phase === 'planning_claimed';
  const balances = Object.entries(BUDGET).filter(([key]) => budget[key] != null);
  return el('div', { class: 'loop-status', role: 'status' },
    el('dl', { class: 'loop-facts' },
      fact('全树状态', el('strong', {}, state === 'exhausted' ? '已终止' : named(TREE, state))),
      fact('持续阶段', el('span', { class: phase === 'reconcile' ? 'state warning' : 'state strong' }, named(PHASE, phase))),
      reason != null && fact('原因', named(REASON, reason)),
      hasOpportunity && round != null && fact('规划机会', '第 ' + round + ' 次'),
      phase === 'backoff' && retryAt && fact('可重试时间（UTC）', time(retryAt))),
    (!compact || phase === 'reconcile' || unresolvedRuns > 0 || unresolvedCalls > 0) &&
    (phase === 'reconcile' || unresolvedRuns != null || unresolvedCalls != null) &&
      el('dl', { class: 'loop-facts' }, fact('待核对执行尝试', unresolvedRuns ?? '未知'),
        fact('待核对模型请求', unresolvedCalls ?? '未知')),
    !compact && balances.length > 0 && el('div', { class: 'loop-budget' }, el('strong', {}, '剩余预算'),
      el('dl', { class: 'loop-facts' }, balances.map(([key, label]) =>
        fact(label, String(budget[key]) + (key.endsWith('_seconds') ? ' 秒' : ''))))));
}

function note(label, value) {
  return text(value) && el('p', {}, el('span', { class: 'muted' }, label + ' '), value);
}

export function runReference(node, run, detailHref) {
  const label = ['运行 ', run.runId ?? '未知', ' / 尝试 ', run.attemptId ?? '未知'];
  const href = run.linked && run.runId && run.attemptId && detailHref?.(run);
  return el('li', {}, href ? link(label, href, {
    class: 'branch-link measured', 'data-branch-id': node.id,
  }) : el('span', { class: 'measured' }, label));
}

function nodeDetails(node, detailHref, continuous) {
  const runs = node.runs ?? [];
  const label = runs.length ? '节点依据与运行（' + runs.length + '）' : '节点依据';
  return el('details', { class: 'branch-details' },
    el('summary', { 'aria-label': label + ' · ' + node.id }, label),
    el('div', { class: 'branch-notes' },
      note('节点 ID', node.id), note('版本', node.revision),
      note('父节点', node.parentId), note('父版', node.parentRevision),
      note('来源节点', node.sourceId), !continuous && note('改动摘要', node.change ?? '未知'), note('假设', node.hypothesis),
      node.score != null && note('可比分值', String(node.score)),
      note('分析发现', node.findings),
      node.decision && note('分析建议', named(SUGGESTION, node.decision)),
      node.execution === 'failed' && !node.failure && note('失败原因', '未知'),
      node.execution === 'failed' && !node.rollback && note('回退目标', '未知'),
      node.rollback?.id && node.rollback.revision && note('回退依据', node.rollbackReason),
      node.created && el('p', { class: 'muted' }, '创建时间 ', time(node.created)),
      node.updated && el('p', { class: 'muted' }, '更新时间 ', time(node.updated)),
      runs.length ? el('ul', { class: 'branch-runs' }, runs.map(run => runReference(node, run, detailHref))) : null));
}

function branchRow(node, tree, depth, toggle) {
  const root = node.id === tree.rootId;
  const best = node.id === tree.bestId && (!tree.loop || (node.execution === 'succeeded' && node.score != null));
  const label = node.change ?? node.hypothesis;
  const execution = node.execution;
  return el('div', { class: 'branch-row' },
    el('div', { class: 'branch-label' },
      toggle,
      el('div', {},
        el('div', { class: 'branch-tags' },
          root && el('strong', {}, '固定原版'),
          best && el('strong', { class: 'state strong' }, node.adoption === 'trial' ? '当前最佳（试跑）' : '当前最佳'),
          !root && el('span', { class: 'muted' }, '第 ' + depth + ' 层'),
          el('span', { class: 'compact-id measured' }, node.id)),
        label && el('strong', {}, label),
        !root && el('small', { class: 'measured' }, '父节点 ', node.parentId),
        node.failure && note('失败原因', node.failure),
        node.rollback?.id && node.rollback.revision &&
          note('回退至', node.rollback.id + ' · 版本 ' + node.rollback.revision))),
    el('dl', { class: 'branch-states' },
      fact('运行', el('span', { class: 'state ' + (execution === 'failed' ? 'warning' : execution === 'running' ? 'active' : 'neutral') },
        named(EXECUTION, execution))),
      fact('分析', named(ANALYSIS, node.analysis)),
      fact('采用', named(ADOPTION, node.adoption))),
    el('dl', { class: 'branch-gains' },
      fact('相对原版', gainText(node.vsRoot)),
      fact('相对父版', gainText(node.vsParent))),
    tree.loop
      ? node.stopped && el('dl', { class: 'branch-next' }, fact('本分支', '已结束'))
      : el('dl', { class: 'branch-next' }, fact('后续方向', node.next ?? '未知')));
}

export function treeView(tree, { detailHref } = {}) {
  const { ordered, detached } = hierarchy(tree);
  const list = el('ul', { class: 'branch-list', role: 'list' });
  const groups = new Map();
  for (const { node, depth, hasChildren } of ordered) {
    const nested = hasChildren ? el('ul', { class: 'branch-list', role: 'list' }) : null;
    let toggle;
    if (nested) {
      groups.set(node.id, nested);
      toggle = button('−', { class: 'branch-toggle', 'aria-label': '子分支 ' + node.id, 'aria-expanded': 'true' });
      toggle.addEventListener('click', () => {
        nested.hidden = !nested.hidden;
        toggle.setAttribute('aria-expanded', String(!nested.hidden));
        toggle.textContent = nested.hidden ? '+' : '−';
      });
    }
    const parent = depth === 0 ? list : groups.get(node.parentId);
    parent.append(el('li', { 'data-node-id': node.id },
      el('div', { class: 'branch-item level-' + Math.min(depth, 3) },
        branchRow(node, tree, depth, toggle), nodeDetails(node, detailHref, !!tree.loop)), nested));
  }
  return el('section', { class: 'optimization-tree', 'aria-label': '优化分支', 'data-tree-key': tree.key },
    el('div', { class: 'section-heading' }, el('h3', {}, '优化分支'),
      !tree.loop && el('span', { class: 'muted' }, named(TREE, tree.state))),
    el('p', { class: 'branch-caption muted' }, '树 ID ', el('span', { class: 'measured' }, tree.id),
      tree.snapshot != null && [' · 快照 ', String(tree.snapshot)]),
    tree.loop && loopStatus(tree),
    !tree.nodes.length && el('p', { class: 'inline-status' }, '当前树尚无节点。'),
    detached.length ? el('details', { class: 'branch-detached' },
      el('summary', {}, '有 ' + detached.length + ' 条记录无法确认父子关系，未纳入分支。'),
      el('ul', {}, detached.map(node => el('li', {}, '节点 ', node.id ?? '未知', ' / 父节点 ', node.parentId ?? '未知')))) : null,
    list);
}

// Capture disclosure and focus by full identity, never by DOM position.
export function branchState(root, focus = document.activeElement) {
  if (!root) return null;
  const ids = selector => [...root.querySelectorAll(selector)].map(el => el.closest('[data-node-id]').dataset.nodeId);
  const target = root.contains(focus) ? focus : null;
  return {
    key: root.dataset.treeKey, open: ids('.branch-details[open]'), collapsed: ids('.branch-toggle[aria-expanded="false"]'),
    node: target?.closest('[data-node-id]')?.dataset.nodeId, href: target?.getAttribute('href'),
    control: target?.tagName, scroll: window.scrollY,
  };
}

function restoreBranches(root, state) {
  if (!root || !state || state.key !== root.dataset.treeKey) return;
  const open = new Set(state.open);
  const collapsed = new Set(state.collapsed);
  for (const item of root.querySelectorAll('[data-node-id]')) {
    const id = item.dataset.nodeId;
    const row = item.firstElementChild;
    if (open.has(id)) row.querySelector('.branch-details').open = true;
    if (collapsed.has(id)) row.querySelector('.branch-toggle')?.click();
    if (id !== state.node) continue;
    const target = state.href
      ? [...row.querySelectorAll('.branch-link')].find(a => a.getAttribute('href') === state.href)
      : state.control === 'BUTTON' && row.querySelector('.branch-toggle');
    (target || row.querySelector('summary')).focus({ preventScroll: true });
    window.scrollTo(0, state.scroll);
  }
}

function snapshotNotice(taskId, signal, denied, { modeFloor, saveMode }) {
  const line = el('p', { class: 'snapshot-note', role: 'note', 'aria-label': '快照更新状态', hidden: true });
  let request;
  function clear() {
    request?.abort();
    line.hidden = true;
    line.replaceChildren();
  }
  function show(value) {
    // A late, lower revision cannot replace an accepted mode. Missing or
    // invalid data must remove a previously displayed stop notice.
    if (value === undefined || (value === null && line.hidden)) return;
    line.hidden = false;
    if (!value || value.mode === 'unknown') {
      line.textContent = '刷新状态未知';
      return;
    }
    const parts = value.trial ? [el('strong', {}, '试跑')] : [];
    if (value.mode === 'last_snapshot') {
      const local = new Date(Date.parse(value.eventAt) + 8 * 3_600_000).toISOString().slice(0, -1).replace('T', ' ');
      const stamp = el('time', { datetime: value.eventAt, 'aria-label': local + ' 北京时间', title: local + ' 北京时间' },
        el('span', { class: 'snapshot-year' }, local.slice(0, 5)), local.slice(5), ' 北京时间');
      parts.push(el('span', {}, '最后快照 ', stamp), el('strong', {}, '已停止刷新'));
    } else parts.push(el('span', {}, '快照刷新中'));
    line.replaceChildren(...parts);
  }
  async function read(client, tree) {
    request?.abort();
    request = new AbortController();
    const current = AbortSignal.any([signal, request.signal]);
    try {
      const floor = modeFloor?.key === tree.key ? modeFloor.revision : 0;
      const value = await client.snapshotMode(taskId, tree, current, floor);
      if (current.aborted || !line.isConnected) return;
      if (value && value.revision > floor) {
        modeFloor = { key: tree.key, revision: value.revision };
        saveMode(modeFloor);
      }
      show(value);
    } catch (error) {
      if (current.aborted || !line.isConnected || denied?.(error)) return;
      show(null);
    }
  }
  return { line, read, clear };
}

// A panel lives for one expanded task. Only version numbers survive navigation
// within a data source. An aborted or disconnected panel cannot advance them.
const versionsByClient = new WeakMap();
export function treePanel(taskId, signal, returning, detailHref, diagram, denied, historyEntry = {}) {
  const { floor, saveVersion } = historyEntry;
  const status = el('div', { class: 'inline-status', role: 'status', hidden: true });
  const body = el('div');
  const notice = diagram && snapshotNotice(taskId, signal, denied, historyEntry);
  const element = el('div', { hidden: true }, status, notice?.line, body);
  let trusted;
  let reading = false;
  let unsupported = false;
  let generation = 0;
  let expired = false;
  function clear() {
    notice?.clear();
    generation++;
    expired = false;
    trusted = undefined;
    diagram?.update(null);
    body.replaceChildren();
    element.hidden = true;
  }

  function expire() {
    notice?.clear();
    generation++;
    if (!trusted || expired) return;
    expired = true;
    // Keep only public tree facts. A successful task list request alone
    // cannot revalidate a plan or measurement on the tree.
    if (trusted.nodes.some(node => node.detail)) {
      trusted = { ...trusted, nodes: trusted.nodes.map(node => ({ ...node, detail: null })) };
      diagram?.update(trusted);
    }
    status.textContent = '快照可能已过期，重新读取前暂不展示节点明细。';
    status.hidden = false;
  }

  async function refresh(client) {
    if (reading || unsupported || signal.aborted) return;
    reading = true;
    const request = generation;
    const loading = setTimeout(() => {
      if (trusted || signal.aborted || !element.isConnected) return;
      status.textContent = '正在读取优化分支…';
      element.hidden = status.hidden = false;
    }, 300);
    try {
      const packet = await client.tree(taskId, signal);
      if (signal.aborted || !element.isConnected || request !== generation) return;
      // A fresh, identity-checked task GET may point at a replacement tree.
      if (!versionsByClient.has(client)) versionsByClient.set(client, new Map());
      const prior = diagram && trusted?.key !== packet.tree?.key ? null : trusted;
      const versions = versionsByClient.get(client);
      if (floor && floor.key === packet.tree?.key) {
        const known = versions.get(floor.key);
        if (!known || olderTree(known, floor)) versions.set(floor.key, floor);
      }
      const next = nextTree(prior, packet.tree, versions);
      if (expired && prior && packet.tree && olderTree(packet.tree, prior)) return;
      expired = false;
      unsupported = packet.unsupported;
      body.hidden = false;
      status.hidden = true;
      element.hidden = !next && !diagram;
      if (notice && (trusted?.key !== next?.key || trusted?.snapshot !== next?.snapshot)) notice.clear();
      if (diagram && trusted !== next) {
        if (next) saveVersion(next);
        if (!body.contains(diagram.element)) body.replaceChildren(diagram.element);
        diagram.update(next);
        trusted = next;
      } else if (trusted !== next) {
        const state = returning ?? branchState(body.firstElementChild);
        trusted = next;
        body.replaceChildren(...(next ? [treeView(next, { detailHref })] : []));
        restoreBranches(body.firstElementChild, state);
      }
      if (notice && next && packet.kind === 'live' && !olderTree(packet.tree, next)) {
        // Do not delay tree rendering or the polling cycle for the optional file.
        notice.read(client, next);
      }
      returning = null;
    } catch (error) {
      if (signal.aborted || !element.isConnected) return;
      if (error.status === 401 || error.status === 403) {
        clear();
        if (denied?.(error)) return;
      } else if (request !== generation) return;
      else if (error.status === 404 || error.mismatch) clear();
      else if (diagram) expire();
      if (error.mismatch) body.hidden = true;
      const retry = button('重试分支');
      retry.addEventListener('click', () => refresh(client));
      const stale = expired ? ' 上次快照可能已过期，重新读取前暂不展示节点明细。' : ' 显示上次读取的快照，可能已过期。';
      status.replaceChildren('优化分支读取失败。', error.message, trusted && !body.hidden ? stale : '', retry);
      element.hidden = status.hidden = false;
    } finally {
      clearTimeout(loading);
      reading = false;
    }
  }
  return { element, refresh, clear, expire, clearNotice: notice?.clear };
}
