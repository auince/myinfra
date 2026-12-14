import { button, el, panelMessage, RESULT, time } from './view.mjs';
import { ADOPTION, ANALYSIS, EXECUTION, TREE, fact, gainText, hierarchy, loopStatus, named, runReference } from './tree.mjs';

// Each visible subtree owns part of its parent's finite column budget.
// No depth-dependent canvas or estimates based on missing nodes.
export function layout(root, children, columns, collapsed, anchors, path) {
  const levels = [];
  const visit = (node, depth, left, span, parent) => {
    const list = children.get(node.id) ?? [];
    const active = list.findIndex(child => path.has(child.id));
    const anchor = list.findIndex(child => child.id === anchors.get(node.id));
    const start = Math.floor(Math.max(0, active < 0 ? anchor : active) / span) * span;
    const visible = depth === 4 || collapsed.has(node.id) ? [] : list.slice(start, start + span);
    const item = { node, left, span, parent, start, list, visible, depth };
    (levels[depth] ??= []).push(item);
    if (!visible.length) return;
    const widths = visible.map(() => 1);
    const expandable = visible.map((child, i) => children.has(child.id) && !collapsed.has(child.id) ? i : -1)
      .filter(i => i >= 0);
    const distribute = expandable.length ? expandable : visible.map((_, i) => i);
    for (let i = 0; i < span - visible.length; i++) widths[distribute[i % distribute.length]]++;
    let x = left;
    visible.forEach((child, i) => {
      visit(child, depth + 1, x, widths[i], item);
      x += widths[i];
    });
  };
  visit(root, 0, 0, columns, null);
  return levels;
}

function connectors(items, slots, path) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 1000 32');
  svg.setAttribute('preserveAspectRatio', 'none');
  svg.setAttribute('aria-hidden', 'true');
  const middle = item => (item.left + item.span / 2) * 1000 / slots;
  for (const item of items) {
    const line = document.createElementNS(svg.namespaceURI, 'path');
    line.setAttribute('d', 'M' + middle(item.parent) + ' 0 V16 H' + middle(item) + ' V32');
    line.setAttribute('vector-effect', 'non-scaling-stroke');
    line.dataset.child = item.node.id;
    if (path.has(item.node.id)) {
      line.classList.add('chosen-edge');
      svg.append(line);
    } else svg.prepend(line);
  }
  return svg;
}

const missing = '未提供';
const failures = {
  进程退出: '进程退出', process_exit: '进程退出', timeout: '执行超时', out_of_memory: '内存不足',
  preempted: '资源被抢占', node_failure: '执行节点故障', invalid_input: '输入无效',
};
const measurement = item => item ? item.value + ' ' + item.unit : null;
const graphemes = new Intl.Segmenter('zh-CN');
function shortPoint(text) {
  let count = 0;
  for (const { index } of graphemes.segment(text)) {
    if (++count > 12) return text.slice(0, index) + '…';
  }
  return text;
}

function signedChange(item) {
  if (!item) return null;
  if (item.unit === 'ratio') return gainText(item.value);
  return (item.value > 0 ? '+' : '') + item.value + (item.unit === '%' ? '%' : ' ' + item.unit);
}

function inspector(node, label, detailHref, actions) {
  const info = node.detail;
  const failure = info?.failure && named(failures, info.failure);
  const target = node.rollback;
  const fields = [
    ...(info?.point ? [['优化点', info.point]] : []),
    ...(node.parentId || info?.change ? [['实际改动', info?.change]] : []),
    ['结论', info?.conclusion && named(RESULT, info.conclusion)],
    ['节点分值', measurement(info?.score) ?? node.score], ['测量', measurement(info?.measurement)],
    ...(node.parentId ? [['相对父版变化', signedChange(info?.parent)]] : []),
    ['相对原版变化', signedChange(info?.root)],
    ...(node.parentId ? [['对父版增益', node.vsParent != null && gainText(node.vsParent)]] : []),
    ['对原版增益', node.vsRoot != null && gainText(node.vsRoot)],
    ['采用', named(ADOPTION, node.adoption)], ['分析', named(ANALYSIS, node.analysis)],
    ...(node.execution === 'failed' ? [['失败原因', failure]] : []),
    ...(target ? [['回退至', target.id + ' · ' + target.revision]] : []),
  ];
  const omitted = fields.filter(([, v]) => v == null || v === false).map(([name]) => name);
  return el('aside', { class: 'node-info', id: 'node-info', 'aria-label': '节点详情' },
    el('div', { class: 'info-title' }, el('h3', {}, label), actions),
    info?.plan && el('section', { class: 'node-plan', 'aria-label': '计划' },
      el('strong', {}, '计划'), el('dl', { class: 'info-facts' },
        fact('环节', info.plan.stage), fact('拟改动', info.plan.change), fact('目的', info.plan.purpose))),
    el('dl', { class: 'info-facts' }, fact('运行', named(EXECUTION, node.execution)),
      fields.filter(([, v]) => v != null && v !== false).map(([name, value]) => fact(name, value))),
    node.runs.length > 0 && el('ul', { class: 'branch-runs' }, node.runs.map(run => runReference(node, run, detailHref))),
    node.parentId && !info?.point && !info?.plan && el('p', { class: 'muted info-missing' }, '优化点未提供。'),
    omitted.length > 0 && el('details', { class: 'node-ids' },
      el('summary', { 'data-control': 'missing' }, '未提供的字段（' + omitted.length + '）'),
      el('p', { class: 'muted' }, omitted.join('、'))),
    el('details', { class: 'node-ids' }, el('summary', { 'data-control': 'ids' }, '标识与时间'),
      el('dl', { class: 'info-facts' }, fact('节点', node.id), fact('版本', node.revision || missing),
        node.parentId && fact('父节点', node.parentId), node.parentId && fact('父版', node.parentRevision || missing),
        node.created && fact('创建', time(node.created)), node.updated && fact('更新', time(node.updated)))));
}

export function explorer(detailHref, initial, signal, { source, savePosition }) {
  const element = el('section', { class: 'tree-explorer', 'aria-label': '优化树' });
  const summary = el('div', { class: 'map-summary' });
  const canvas = el('div', { class: 'map-canvas' });
  const side = el('div', { class: 'map-side' });
  const board = el('div', { class: 'map-board' }, canvas, side);
  const controls = el('div', { class: 'map-tools' });
  const more = el('details', { class: 'tree-meta' });
  const bad = el('details', { class: 'branch-detached' });
  element.append(summary, controls, board, bad, more);
  const narrow = matchMedia('(max-width: 60rem)');
  let tree, selected, scope, columns, mobile, showInfo = false;
  let nodes, children, numbers = new Map(), collapsed = new Set(), anchors = new Map();
  const title = id => id === tree.rootId ? '原版' : '节点 ' + numbers.get(id);
  function lineage(id) {
    const path = [];
    for (let current = nodes.get(id); current; current = nodes.get(current.parentId)) path.push(current.id);
    return path;
  }
  function remember(target = document.activeElement) {
    if (!tree) return null;
    return { source, key: tree.key, selected, scope, showInfo, collapsed: [...collapsed], anchors: [...anchors],
      path: lineage(selected), ids: !!board.querySelector('[data-control=ids]')?.parentElement.open,
      missing: !!board.querySelector('[data-control=missing]')?.parentElement.open, more: more.open, scroll: window.scrollY,
      focus: element.contains(target) ? target.dataset.control ?? target.getAttribute('href') : null };
  }
  function action(text, key, label, fn, options = {}) {
    const b = button(text, { 'data-control': key, 'aria-label': label, ...options });
    b.addEventListener('click', () => {
      const focus = fn();
      draw({ focus: focus ?? key, scroll: window.scrollY });
      if (mobile && showInfo && key.startsWith('select-')) {
        canvas.querySelector('[aria-pressed=true]')?.scrollIntoView({ block: 'start' });
      } else if (focus) document.activeElement.scrollIntoView({ block: 'nearest' });
      savePosition(remember());
    });
    return b;
  }
  function zoom(id) {
    scope = selected = id;
    showInfo = false;
    collapsed.delete(id);
    return 'select-' + id;
  }
  function card(item, path) {
    const { node, parent, list, visible, depth, left, span, start } = item;
    const id = node.id;
    const label = title(id);
    const active = selected === id;
    const best = id === tree.bestId && node.score != null && node.execution === 'succeeded';
    const status = named(EXECUTION, node.execution);
    const analysis = node.analysis === 'none' ? null : named(ANALYSIS, node.analysis);
    const result = node.detail?.conclusion ? named(RESULT, node.detail.conclusion) : node.vsRoot != null ? '对原版 ' + gainText(node.vsRoot)
      : node.score != null ? '节点分值 ' + (measurement(node.detail?.score) ?? node.score) : null;
    const choose = action([
      el('span', { class: 'map-name' }, el('strong', {}, label),
        best && el('span', { class: 'map-best' }, node.adoption === 'trial' ? '试跑最佳' : '最佳')),
      node.detail?.point ? el('span', { class: 'map-point' }, shortPoint(node.detail.point))
        : node.detail?.plan && el('span', { class: 'map-point' }, '计划 · ' + node.detail.plan.stage),
      el('span', { class: 'map-state' }, status, analysis && ' · ' + analysis),
      node.stopped && el('span', {}, '本分支已结束'),
      result && el('span', { class: 'map-result' }, result),
    ], 'select-' + id, [label, parent && '父节点 ' + title(parent.node.id), node.detail?.point,
      node.detail?.plan && '计划 · ' + node.detail.plan.stage, status, analysis,
      node.stopped && '本分支已结束', best && '当前最佳', result, '查看详情'].filter(Boolean).join('，'), () => {
      showInfo = !mobile || !active || !showInfo;
      selected = id;
    }, { class: 'map-select', 'aria-pressed': String(active), 'aria-expanded': mobile ? String(active && showInfo) : null });
    const row = el('li', { class: 'map-cell', 'data-node-id': id, 'data-path': path.has(id) });
    row.style.gridColumn = (left + 1) + ' / span ' + span;
    if (visible.length) row.dataset.connected = '';
    const box = el('div', { class: 'map-node', 'data-state': node.execution }, choose);
    row.append(box);
    if (!list.length) return row;
    const nav = el('div', { class: 'child-controls' });
    if (depth === 4) {
      nav.append(action('下钻 ' + list.length + ' 个', 'drill-' + id, '查看 ' + label + ' 的子树', () => zoom(id)));
    } else {
      const folded = collapsed.has(id);
      const pages = !folded && list.length > span;
      const arrow = (delta, text, direction) => action(text, direction + id, label + ' 的' + direction + '子节点', () => {
        anchors.set(id, list[start + delta * span].id);
        if (path.has(id)) selected = id;
        showInfo = false;
        return 'select-' + list[start + delta * span].id;
      }, { disabled: delta < 0 ? !start : start + span >= list.length });
      if (pages) nav.append(arrow(-1, '‹', '上一组'));
      nav.append(action(folded ? '展开 ' + list.length + ' 个' : pages ? '另 ' + (list.length - visible.length) + ' 个' : '收起 ' + list.length + ' 个',
        'fold-' + id, (folded ? '展开' : '收起') + label + ' 的 ' + list.length + ' 个子节点', () => {
          if (folded) collapsed.delete(id);
          else {
            collapsed.add(id);
            if (path.has(id)) selected = id;
          }
          showInfo = false;
        }, { 'aria-expanded': String(!folded) }));
      if (pages) nav.append(arrow(1, '›', '下一组'));
      if (pages) box.append(el('small', { class: 'map-range' }, (start + 1) + '–' + (start + visible.length) + ' / ' + list.length));
    }
    box.append(nav);
    return row;
  }

  function draw(restore = remember()) {
    if (!tree || !nodes.size || !canvas.clientWidth) return;
    mobile = narrow.matches;
    columns = Math.max(1, Math.min(6, Math.floor(canvas.clientWidth / 160)));
    const path = new Set(lineage(selected));
    if (!path.has(scope)) scope = tree.rootId;
    function demand(node, depth = 0) {
      if (depth === 4 || collapsed.has(node.id)) return 1;
      let size = 0;
      for (const child of children.get(node.id) ?? []) {
        size += demand(child, depth + 1);
        if (size >= 6) return 6;
      }
      return size || 1;
    }
    const needed = demand(nodes.get(scope));
    board.dataset.slots = needed;
    const slots = Math.min(columns, needed);
    const levels = layout(nodes.get(scope), children, slots, collapsed, anchors, path);
    const shown = levels.flat().length;
    const labels = [...path].reverse().map(title);
    const trail = labels.length > 3 ? [labels[0], '…', ...labels.slice(-2)] : labels;
    controls.replaceChildren(el('div', { class: 'map-breadcrumb' },
      el('h2', {}, '优化树'),
      (scope !== tree.rootId || selected !== tree.rootId) && action('原版', 'root', '返回原版', () => zoom(tree.rootId)),
      scope !== tree.rootId && action('上一级', 'up', '返回上一级', () => zoom(nodes.get(scope).parentId)),
      el('span', { class: 'muted', 'aria-label': labels.join(' / ') }, trail.slice(1).join(' / '))),
    el('span', { class: 'muted', role: 'status' }, '显示 ' + shown + ' / ' + nodes.size + ' 个节点'));
    const actions = el('div', { class: 'actions' },
      children.has(selected) && selected !== scope &&
        action('聚焦子树', 'zoom', '聚焦子树', () => zoom(selected)),
      mobile && action('收起', 'dismiss', '收起详情', () => { showInfo = false; return 'select-' + selected; }));
    const details = inspector(nodes.get(selected), title(selected) + '详情', detailHref, actions);
    details.querySelector('[data-control=ids]').parentElement.open = !!restore?.ids;
    const unavailable = details.querySelector('[data-control=missing]');
    if (unavailable) unavailable.parentElement.open = !!restore?.missing;
    side.replaceChildren(...(mobile ? [] : [details]));
    const rows = [];
    for (const [i, items] of levels.entries()) {
      if (i) rows.push(connectors(items, slots, path));
      const row = el('ul', { class: 'map-level', 'aria-label': '子树第 ' + (i + 1) + ' 层' }, items.map(item => card(item, path)));
      row.style.gridTemplateColumns = 'repeat(' + slots + ', minmax(0,1fr))';
      rows.push(row);
      if (mobile && showInfo && items.some(item => item.node.id === selected)) {
        rows.push(details);
        // Repeat the actual parent endpoints below an inline inspector. Edges
        // start at these labels, never at the unrelated inspector border.
        if (levels[i + 1]) {
          const continuation = el('div', { class: 'map-continuation' });
          continuation.style.gridTemplateColumns = row.style.gridTemplateColumns;
          for (const item of items.filter(item => item.visible.length)) {
            const caption = el('span', { 'data-parent': item.node.id, 'data-path': path.has(item.node.id) },
              '接 ' + title(item.node.id));
            caption.style.gridColumn = (item.left + 1) + ' / span ' + item.span;
            continuation.append(caption);
          }
          rows.push(continuation);
        }
      }
    }
    const plot = el('div', { class: 'map-plot' }, rows);
    plot.style.maxWidth = Math.max(2, slots) * 235 + 'px';
    canvas.replaceChildren(plot);
    if (restore?.focus) {
      const target = [...element.querySelectorAll('[data-control], a')].find(el =>
        el.dataset.control === restore.focus || el.getAttribute('href') === restore.focus);
      (target ?? canvas.querySelector('[aria-pressed=true]'))?.focus({ preventScroll: true });
    }
    if (restore?.scroll != null) window.scrollTo(0, restore.scroll);
  }

  const resize = new ResizeObserver(() => {
    if (columns !== Math.max(1, Math.min(6, Math.floor(canvas.clientWidth / 160))) || mobile !== narrow.matches) draw();
  });
  resize.observe(canvas);
  signal.addEventListener('abort', () => resize.disconnect(), { once: true });
  function update(next) {
    const restore = tree ? remember() : initial;
    initial = null;
    tree = next;
    if (!tree) {
      if (restore) savePosition(null);
      nodes = children = null;
      side.replaceChildren();
      canvas.replaceChildren();
      summary.replaceChildren();
      controls.replaceChildren();
      more.replaceChildren();
      bad.replaceChildren();
      element.replaceChildren(panelMessage('暂无优化树', '可在历史轮次中查看已登记的运行。'));
      return;
    }
    if (!board.isConnected) element.replaceChildren(summary, controls, board, bad, more);
    const { ordered, detached } = hierarchy(tree);
    nodes = new Map(ordered.map(({ node }) => [node.id, node]));
    children = new Map();
    // Rebind only positions on the same validated lineage. Never persist a
    // copy of the diagram or trust an old group index after the tree shrinks.
    const path = restore && lineage(restore.selected);
    const same = restore?.key === tree.key && restore.source === source && path.includes(restore.scope) &&
      restore.path?.length === path.length && path.every((id, i) => id === restore.path[i]);
    if (!same) numbers = new Map();
    for (const { node } of ordered) {
      if (node.parentId === null) continue;
      if (!numbers.has(node.id)) numbers.set(node.id, numbers.size + 1);
      if (!children.has(node.parentId)) children.set(node.parentId, []);
      children.get(node.parentId).push(node);
    }
    selected = same && nodes.has(restore.selected) ? restore.selected : tree.rootId;
    scope = same && nodes.has(restore.scope) ? restore.scope : tree.rootId;
    showInfo = same && restore.showInfo;
    collapsed = new Set(same ? restore.collapsed.filter(id => children.has(id)) : []);
    anchors = new Map(same ? restore.anchors.filter(([parent, child]) => nodes.get(child)?.parentId === parent) : []);
    summary.replaceChildren(tree.loop ? loopStatus(tree, true) : el('strong', {}, '全树状态 · ' + named(TREE, tree.state)),
      el('span', { class: 'muted' }, '快照 ' + tree.snapshot));
    more.replaceChildren(el('summary', { 'data-control': 'meta' }, tree.loop ? '预算、对账与树编号' : '树编号'),
      ...(tree.loop ? [loopStatus(tree)] : []), el('p', { class: 'measured' }, tree.id));
    more.open = same && restore.more;
    bad.hidden = !detached.length;
    bad.replaceChildren(el('summary', {}, detached.length + ' 个节点无法确认关系，未连线'),
      el('ul', {}, detached.map(n => el('li', {}, n.id ?? missing, ' · ', named(EXECUTION, n.execution)))));
    board.hidden = controls.hidden = !nodes.size;
    if (!nodes.size) summary.append(el('span', {}, '暂无可连接的节点。'));
    else if (!same) draw(null);
    else {
      const lostFocus = restore.anchors.some(([parent, child]) =>
        restore.focus === 'select-' + child && anchors.get(parent) !== child);
      draw(lostFocus ? { ...restore, focus: 'select-' + selected } : restore);
    }
    // Save the surviving groups and actual fallback focus after drawing.
    // Losing a sibling anchor does not invalidate the selected lineage.
    if (restore && !same) savePosition(null);
    else if (same && (collapsed.size !== restore.collapsed.length || anchors.size !== restore.anchors.length)) {
      savePosition(remember());
    }
  }
  return { element, update, remember };
}
