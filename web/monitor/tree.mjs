import { nextTree } from './data.mjs';
import { button, el, link, time } from './view.mjs';

const EXECUTION = {
  queued: '排队中', running: '运行中', succeeded: '已完成', failed: '失败', cancelled: '已取消',
};
const ANALYSIS = {
  none: '无分析', pending: '待分析', claimed: '分析中', submitted: '已提交', skipped: '已跳过',
};
const ADOPTION = { baseline: '原始基线', trial: '仅试跑' };
const SUGGESTION = { explore: '继续探索', stop: '停止扩展', diagnose: '排查原因' };
const TREE = { running: '进行中', stopped: '已停止', completed: '已结束', exhausted: '预算已用尽' };
const named = (names, key) => Object.hasOwn(names, key) ? names[key] : '未知';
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

function fact(label, value) {
  return el('div', {}, el('dt', {}, label), el('dd', {}, value));
}

function note(label, value) {
  return text(value) && el('p', {}, el('span', { class: 'muted' }, label + ' '), value);
}

function runReference(node, run, detailHref) {
  const label = ['运行 ', run.runId ?? '未知', ' / 尝试 ', run.attemptId ?? '未知'];
  const href = run.linked && run.runId && run.attemptId && detailHref?.(run);
  return el('li', {}, href ? link(label, href, {
    class: 'branch-link measured', 'data-branch-id': node.id,
  }) : el('span', { class: 'measured' }, label));
}

function nodeDetails(node, detailHref) {
  const runs = node.runs ?? [];
  const label = runs.length ? '节点依据与运行（' + runs.length + '）' : '节点依据';
  return el('details', { class: 'branch-details' },
    el('summary', { 'aria-label': label + ' · ' + node.id }, label),
    el('div', { class: 'branch-notes' },
      note('节点 ID', node.id), note('版本', node.revision),
      note('父节点', node.parentId), note('父版', node.parentRevision),
      note('来源节点', node.sourceId), note('改动摘要', node.change ?? '未知'), note('假设', node.hypothesis),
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
  const best = node.id === tree.bestId;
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
    el('dl', { class: 'branch-next' }, fact('后续方向', node.next ?? '未知')));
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
        branchRow(node, tree, depth, toggle), nodeDetails(node, detailHref)), nested));
  }
  return el('section', { class: 'optimization-tree', 'aria-label': '优化分支', 'data-tree-key': tree.key },
    el('div', { class: 'section-heading' }, el('h3', {}, '优化分支'),
      el('span', { class: 'muted' }, named(TREE, tree.state))),
    el('p', { class: 'branch-caption muted' }, '树 ID ', el('span', { class: 'measured' }, tree.id),
      tree.snapshot != null && [' · 快照 ', String(tree.snapshot)]),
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

// A panel lives for one expanded task. Poll with the list and share its abort signal.
export function treePanel(taskId, signal, returning, detailHref) {
  const status = el('div', { class: 'inline-status', role: 'status', hidden: true });
  const body = el('div');
  const element = el('div', { hidden: true }, status, body);
  let trusted;
  let reading = false;
  let unsupported = false;

  async function refresh(client) {
    if (reading || unsupported || signal.aborted) return;
    reading = true;
    const loading = setTimeout(() => {
      if (trusted || signal.aborted || !element.isConnected) return;
      status.textContent = '正在读取优化分支…';
      element.hidden = status.hidden = false;
    }, 300);
    try {
      const packet = await client.tree(taskId, signal);
      if (signal.aborted || !element.isConnected) return;
      const next = nextTree(trusted, packet.tree);
      unsupported = packet.unsupported;
      status.hidden = true;
      element.hidden = !next;
      if (trusted !== next) {
        const state = returning ?? branchState(body.firstElementChild);
        trusted = next;
        body.replaceChildren(...(next ? [treeView(next, { detailHref })] : []));
        restoreBranches(body.firstElementChild, state);
      }
      returning = null;
    } catch (error) {
      if (signal.aborted || !element.isConnected) return;
      if (error.status === 404) {
        trusted = null;
        body.replaceChildren();
      }
      const retry = button('重试分支');
      retry.addEventListener('click', () => refresh(client));
      status.replaceChildren('优化分支读取失败。', error.message, trusted ? ' 显示上次读取的快照。' : '', retry);
      element.hidden = status.hidden = false;
    } finally {
      clearTimeout(loading);
      reading = false;
    }
  }
  return { element, refresh };
}
