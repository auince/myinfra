import {
  $,
  esc,
  badge,
  speed,
  pct,
  icon,
  empty,
  layers,
  setFilter,
  chips,
  bindChips,
  gain,
  generation,
} from './api.mjs';

function ancestors(ids, byId) {
  const found = new Set(),
    queue = [...ids];
  while (queue.length) {
    const key = queue.pop();
    if (found.has(key) || !byId.has(key)) continue;
    found.add(key);
    queue.push(...byId.get(key).parents);
  }
  return found;
}

function metricValue(value) {
  if (!Number.isFinite(value)) return value;
  return value.toFixed(Math.abs(value) >= 100 ? 2 : 4).replace(/\.?0+$/, '');
}

function metrics(s, label) {
  if (!s) return `<div><b>${label}</b><p>未执行或未记录</p></div>`;
  const values = [s.baseline_metric, s.candidate_metric, s.rollback_metric];
  const max = Math.max(0, ...values.filter(Number.isFinite));
  const exact = s.correctness_ok;
  return `<div><div class="result"><b>${label}</b>${badge(s.status || '—')} <strong>${speed(s.speedup)}</strong><small>${esc(s.metric_unit)}</small></div>
    <div class="compare">${['基线', '候选', '回滚']
      .map((name, i) => {
        const n = values[i];
        return `<div><small>${name}</small><code>${esc(metricValue(n))}</code><div class="rail"><i style="width:${max && Number.isFinite(n) ? Math.max(0, (100 * n) / max) : 0}%"></i></div></div>`;
      })
      .join('')}</div>
    <div class="result">${badge('drift', '漂移 ' + pct(s.drift))}${badge(exact == null ? '' : exact ? 'PASS' : 'failed', '正确性 ' + (exact == null ? '—' : exact ? '通过' : '失败'))}
    ${s.iou_match != null ? badge('layer', 'IoU ' + s.iou_match) : ''}${s.max_abs_err != null ? badge('layer', '最大误差 ' + s.max_abs_err) : ''}</div></div>`;
}

export function inspection(node, byId) {
  const chain = [...ancestors([node.id], byId)]
    .map((id) => byId.get(id))
    .sort((a, b) => a.generation - b.generation || a.id.localeCompare(b.id));
  const crumbs = chain
    .map((n, i) => {
      const sep = !i ? '' : chain[i - 1].generation === n.generation ? ' + ' : icon('next');
      return (
        sep +
        `<button type="button" data-jump="${esc(n.id)}" aria-pressed="${n.id === node.id}">${esc(n.id)}</button>`
      );
    })
    .join('');
  return `<div class="lineage"><b>${esc(node.id)}</b>${badge(node.status)}${node.promoted ? badge('promoted', '已晋升') : ''}${node.execution_mode ? badge(node.execution_mode) : ''}${Number.isFinite(node.relative_speedup) ? `<span>相对父节点 ${speed(node.relative_speedup)}</span>` : ''}<span>${esc(node.layer || '基线')} / ${esc(node.action)}</span>
    <span>门槛 ${speed(node.threshold)}</span><div class="crumbs">血缘 ${crumbs}</div></div>
    <div class="inspector">${metrics(node.stage1, 'Stage-1')}${metrics(node.stage2, 'Stage-2')}
    <div class="notes"><div><b>诊断</b><p>${esc(node.diagnosis || '暂无诊断')}</p></div>
    <div><b>优化依据</b><p>${esc(node.rationale || '暂无记录')}</p></div>
    <div class="files">${node.files.map((f) => `<code>${icon('file')}${esc(f)}</code>`).join('') || '未记录编辑文件'}</div></div></div>`;
}

const w = 188,
  h = 72,
  dy = 88;
function layout(nodes, width) {
  const cols = new Map();
  for (const n of nodes) {
    if (!cols.has(n.generation)) cols.set(n.generation, []);
    cols.get(n.generation).push(n);
  }
  const positions = new Map();
  const dx = Math.min(306, Math.max(235, (width - w - 48) / Math.max(1, cols.size - 1)));
  const height = Math.max(244, Math.max(...[...cols.values()].map((col) => col.length)) * dy + 48);
  let headings = '',
    x = 24;
  for (const [depth, col] of [...cols].sort(([a], [b]) => a - b)) {
    col.sort((a, b) => (positions.get(a.parents[0])?.y || 0) - (positions.get(b.parents[0])?.y || 0));
    headings += `<div class="generation" style="left:${x}px">${generation(depth)}${depth ? ' 代' : ''}</div>`;
    col.forEach((node, i) => {
      positions.set(node.id, { x, y: 40 + (height - 48 - dy * col.length) / 2 + i * dy });
    });
    x += dx;
  }
  return { width: x - dx + w + 24, height, headings, positions };
}

export function mountTree(tree, best, params) {
  const { nodes, edges } = tree;
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const parents = new Set(nodes.flatMap((n) => n.parents));
  const statuses = [...new Set(nodes.map((n) => n.status).filter((s) => s !== 'BASELINE'))];
  const root = $('#tree');
  root.innerHTML = `<div class="heading"><h2>优化搜索树 <small id="fold"></small></h2>
    <div class="treeKey"><span>分支</span><span>Merge</span><label><input id="leaves" type="checkbox" ${params.get('all') ? 'checked' : ''}>展开全部快拒叶节点</label></div></div>
    <div class="filters">
    ${chips('layer', '层级筛选', [['', '全部层级'], ...layers.map((_, i) => ['L' + (i + 1), 'L' + (i + 1)])], params.get('layer') || '')}
    ${chips('verdict', '节点状态', [['', '全部状态'], ...statuses.map((s) => [s, s])], params.get('verdict') || '')}</div>
    <div class="viewport"><div class="canvas" tabindex="0" aria-label="横向优化搜索树，拖动画布平移"></div>
    <div class="segment" role="group" aria-label="画布控制">
    <button type="button" id="minus" aria-label="缩小">−</button><output id="scale"></output><button type="button" id="plus" aria-label="放大">+</button>
    <button type="button" id="fit">${icon('fit')}适配</button><button type="button" id="best">${icon('star')}聚焦最优</button>
    </div></div><div id="inspector"></div>`;
  const canvas = $('.canvas');
  let picked = params.get('candidate'),
    zoom = Number(params.get('zoom')) || 0;
  let scale = 1,
    graph,
    drag;
  const fitRequested = () => params.get('fit') === '1';

  function center(id) {
    const point = graph?.positions.get(id);
    if (!point) return;
    canvas.scrollTo(
      (point.x + w / 2) * scale,
      scale * graph.height <= canvas.clientHeight + 1
        ? (scale * graph.height) / 2
        : (point.y + h / 2) * scale,
    );
  }
  function draw(anchor) {
    const layer = params.get('layer'),
      status = params.get('verdict');
    const matches = nodes.filter((n) => {
      if (layer || status) return (!layer || layer === n.layer) && (!status || status === n.status);
      return (
        $('#leaves').checked ||
        n.id === best ||
        parents.has(n.id) ||
        !(n.fast_rejected || ['INVALID', 'BUILD_REJECT'].includes(n.status))
      );
    });
    const keep = ancestors(
      matches.map((n) => n.id),
      byId,
    );
    const visible = nodes.filter((n) => keep.has(n.id));
    $('#fold').textContent = `${visible.length} / ${nodes.length} 节点`;
    $('#best').disabled = !byId.has(best);
    $('#fit').disabled = !visible.length;
    if (picked && !keep.has(picked)) {
      picked = null;
      setFilter('candidate', null);
    }
    if (!visible.length) {
      graph = null;
      canvas.innerHTML = empty('没有匹配的节点，请调整筛选条件');
      $('#inspector').replaceChildren();
      $('#minus').disabled = $('#plus').disabled = true;
      $('#scale').textContent = '—';
      return;
    }
    const active = ancestors([picked], byId);
    for (const n of visible) if (n.parents.includes(picked)) active.add(n.id);
    graph = layout(visible, canvas.clientWidth);
    const { positions, width, height, headings } = graph;
    const fit = Math.min(1, (canvas.clientWidth - 2) / width, 440 / height);
    scale = zoom ? Math.max(0.12, Math.min(2, zoom)) : fitRequested() ? fit : Math.max(0.8, fit);
    $('#minus').disabled = scale <= 0.12;
    $('#plus').disabled = scale >= 2;
    $('#scale').textContent = Math.round(scale * 100) + '%';
    const cards = visible
      .map((node) => {
        const { x, y } = positions.get(node.id);
        const selected = picked === node.id;
        const tone = !picked ? '' : selected ? 'selected' : active.has(node.id) ? 'related' : 'dim';
        const winner = node.id === best;
        const tag = node.layer || (node.generation ? '—' : 'Base');
        return `<button type="button" class="node ${esc(node.status)} ${tone} ${winner ? 'winner' : ''}" style="left:${x}px;top:${y}px" data-node="${esc(node.id)}" aria-pressed="${selected}" title="${esc(node.id)} / ${esc(node.action)}">
      <b>${winner ? icon('star') : ''}${esc(node.id)}</b><small>${esc(tag)} / ${esc(node.status)}</small>
      <span class="result"><strong>${speed(node.speedup)}</strong>${node.generation ? gain(node.speedup) : ''}</span></button>`;
      })
      .join('');
    const paths = edges
      .map((e) => {
        const a = positions.get(e.source),
          b = positions.get(e.target);
        if (!a || !b) return '';
        const mid = (a.x + w + b.x) / 2,
          y1 = a.y + h / 2,
          y2 = b.y + h / 2;
        const tone = picked ? (active.has(e.source) && active.has(e.target) ? 'hot' : 'dim') : '';
        return `<path class="${esc(e.kind)} ${tone}" d="M${a.x + w} ${y1}C${mid} ${y1} ${mid} ${y2} ${b.x} ${y2}"/>`;
      })
      .join('');
    canvas.style.height = Math.max(256, Math.min(440, height * scale)) + 'px';
    canvas.classList.toggle('fits-y', height * scale <= canvas.clientHeight + 1);
    // Overscan lets a boundary node reach the center without clipping a branch.
    const offset = { x: canvas.clientWidth / 2, y: canvas.clientHeight / 2 };
    canvas.innerHTML = `<div class="sizer" style="width:${width * scale + offset.x * 2}px;height:${height * scale + offset.y * 2}px">
      <div class="diagram" style="left:${offset.x}px;top:${offset.y}px;transform:scale(${scale});--node-w:${w}px;--node-h:${h}px"><svg width="${width}" height="${height}" aria-hidden="true">${paths}</svg>${headings}${cards}</div></div>`;
    const fallback = layer || status ? matches[0] : (byId.get(best) ?? visible[0]);
    $('#inspector').innerHTML = inspection(byId.get(picked) ?? fallback, byId);
    if (anchor) canvas.scrollTo(anchor.x * scale, anchor.y * scale);
    else if (picked) center(picked);
    else canvas.scrollTo(Math.min((width * scale) / 2, offset.x), Math.min((height * scale) / 2, offset.y));
  }
  const view = () => ({ x: canvas.scrollLeft / scale, y: canvas.scrollTop / scale });
  function pick(id, jump) {
    picked = id;
    setFilter('candidate', picked);
    draw(view());
    if (jump) {
      center(id);
      canvas.parentElement.scrollIntoView({ block: 'nearest' });
    }
    [...canvas.querySelectorAll('[data-node]')]
      .find((b) => b.dataset.node === id)
      ?.focus({ preventScroll: true });
  }
  root.onclick = (e) => {
    const jump = e.target.closest('[data-jump]'),
      button = e.target.closest('[data-node]');
    if (jump) pick(jump.dataset.jump, true);
    if (button) pick(button.dataset.node === picked ? null : button.dataset.node, false);
  };
  canvas.onpointerdown = (e) => {
    if (e.button !== 0 || e.pointerType === 'touch' || e.target.closest('button')) return;
    canvas.setPointerCapture(e.pointerId);
    drag = { x: canvas.scrollLeft + e.clientX, y: canvas.scrollTop + e.clientY };
    canvas.classList.add('dragging');
  };
  canvas.onpointermove = (e) => {
    if (drag) canvas.scrollTo(drag.x - e.clientX, drag.y - e.clientY);
  };
  canvas.onlostpointercapture = () => {
    drag = null;
    canvas.classList.remove('dragging');
  };
  for (const [key, step] of [
    ['minus', -0.15],
    ['plus', 0.15],
  ])
    $('#' + key).onclick = () => {
      zoom = Math.max(0.12, Math.min(2, scale + step));
      setFilter('zoom', zoom.toFixed(3));
      draw(view());
    };
  $('#fit').onclick = () => {
    zoom = 0;
    params.set('fit', '1');
    setFilter('zoom', null);
    setFilter('fit', '1');
    draw();
    if (graph) canvas.scrollTo((graph.width * scale) / 2, (graph.height * scale) / 2);
    canvas.parentElement.scrollIntoView({ block: 'nearest' });
  };
  $('#best').onclick = () => {
    for (const key of ['layer', 'verdict']) {
      params.delete(key);
      setFilter(key, null);
      for (const b of root.querySelectorAll(`[data-group="${key}"] button`))
        b.setAttribute('aria-pressed', !b.dataset.value);
    }
    zoom = Math.max(scale, 1);
    setFilter('zoom', zoom);
    pick(best, true);
  };
  $('#leaves').onchange = (e) => {
    setFilter('all', e.target.checked ? '1' : '');
    draw();
  };
  bindChips(root, params, () => draw());
  draw();
  let lastWidth = canvas.clientWidth;
  const resize = new ResizeObserver(() => {
    if (lastWidth !== canvas.clientWidth) {
      lastWidth = canvas.clientWidth;
      draw();
    }
  });
  resize.observe(canvas);
  return () => resize.disconnect();
}
