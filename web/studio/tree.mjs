import { $, esc, badge, options, speed, pct, icon, empty, layers, setFilter } from './api.mjs';

function ancestors(id, byId) {
  const found = new Set(),
    queue = [id];
  while (queue.length) {
    const key = queue.pop();
    if (found.has(key) || !byId.has(key)) continue;
    found.add(key);
    queue.push(...byId.get(key).parents);
  }
  return found;
}

function inspection(node, byId) {
  if (!node) return empty('选择一个节点查看评测详情');
  const family = ancestors(node.id, byId);
  const chain = [...family]
    .map((id) => byId.get(id))
    .sort((a, b) => a.generation - b.generation || a.id.localeCompare(b.id));
  const groups = new Map();
  for (const n of chain) groups.set(n.generation, [...(groups.get(n.generation) || []), n.id]);
  function metrics(s, label) {
    if (!s) return `<div><b>${label}</b><p>未执行或未记录</p></div>`;
    return `<div><b>${label}</b> ${badge(s.status)} <strong>${speed(s.speedup)}</strong>
      <p>基线 / 候选 / 回滚（${esc(s.metric_unit)}）</p>
      <code>${[s.baseline_metric, s.candidate_metric, s.rollback_metric].map(esc).join(' / ')}</code>
      <p>漂移 ${pct(s.drift)}　正确性 ${s.correctness_ok == null ? '—' : s.correctness_ok ? '通过' : '失败'} ${s.iou_match != null ? '　IoU ' + esc(s.iou_match) : ''}</p></div>`;
  }
  return `<div class="lineage"><b>${esc(node.id)}</b> ${badge(node.status)}<span>${esc(node.layer)} / ${esc(node.action)}</span>
    <span>血缘　${[...groups.values()].map((ids) => ids.map(esc).join(' + ')).join(' → ')}</span><span>门槛 ${speed(node.threshold)}</span></div>
    <div class="inspector">${metrics(node.stage1, 'Stage-1')}${metrics(node.stage2, 'Stage-2')}
      <div><b>诊断与依据</b><p>${esc(node.diagnosis || '暂无诊断')} ${esc(node.rationale || '')}</p><p>编辑文件　<code>${node.files.map(esc).join(', ') || '—'}</code></p></div>
    </div>`;
}

export function mountTree(tree, best, params) {
  const { nodes, edges } = tree;
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const parents = new Set(nodes.flatMap((n) => n.parents));
  let picked = params.get('node'),
    zoom = Number(params.get('zoom')) || 0;
  if (!byId.has(picked)) picked = null;
  const stats = [...new Set(nodes.map((n) => n.status).filter((s) => s !== 'BASELINE'))];
  $('#tree').innerHTML = `<div class="heading"><h2>优化搜索树</h2><div class="controls">
    <select id="layer" aria-label="层级筛选">${options([['', '全部层级'], ...layers.map((l, i) => ['L' + (i + 1), 'L' + (i + 1) + ' ' + l])], params.get('layer'))}</select>
    <select id="verdict" aria-label="节点状态">${options([['', '全部状态'], ...stats.map((s) => [s, s])], params.get('verdict'))}</select>
    <div class="segment"><button id="minus" aria-label="缩小">−</button><button id="fit">${icon('fit')}适配</button><button id="plus" aria-label="放大">+</button></div>
    </div></div><div class="treeKey"><span>分支</span><span>Merge</span><label><input id="leaves" type="checkbox" ${params.get('all') ? 'checked' : ''}> 展开全部快拒/无效叶节点</label><small id="fold"></small></div>
    <div class="canvas" tabindex="0" aria-label="横向优化搜索树"></div><div id="inspector"></div>`;
  const canvas = $('.canvas');
  function draw() {
    const layer = $('#layer').value,
      status = $('#verdict').value,
      all = $('#leaves').checked;
    const matches = nodes.filter((n) => (!layer || n.layer === layer) && (!status || n.status === status));
    const keep = new Set();
    for (const n of matches) {
      if (
        !all &&
        !status &&
        !layer &&
        !parents.has(n.id) &&
        (n.fast_rejected || ['INVALID', 'BUILD_REJECT'].includes(n.status))
      )
        continue;
      for (const id of ancestors(n.id, byId)) keep.add(id);
    }
    const visible = nodes.filter((n) => keep.has(n.id));
    $('#fold').textContent = `显示 ${visible.length} / ${nodes.length}`;
    if (!visible.length) {
      canvas.innerHTML = empty('没有匹配的节点，请调整筛选条件');
      $('#inspector').replaceChildren();
      return;
    }
    if (!keep.has(picked)) picked = null;
    const active = ancestors(picked, byId);
    for (const n of visible) if (n.parents.includes(picked)) active.add(n.id);
    const cols = new Map();
    for (const node of visible) {
      if (!cols.has(node.generation)) cols.set(node.generation, []);
      cols.get(node.generation).push(node);
    }
    const w = 164,
      h = 52,
      dx = Math.min(258, Math.max(222, (canvas.clientWidth - w - 46) / Math.max(1, cols.size - 1))),
      dy = 76,
      positions = new Map();
    const width = (cols.size - 1) * dx + w + 44,
      height = Math.max(238, Math.max(...[...cols.values()].map((c) => c.length)) * dy + 52);
    const fit = Math.max(0.8, Math.min(1, (canvas.clientWidth - 2) / width));
    const scale = zoom ? Math.min(2, Math.max(0.2, zoom)) : fit;
    let html = '';
    for (const [depth, col] of [...cols].sort(([a], [b]) => a - b)) {
      col.sort((a, b) => (positions.get(a.parents[0])?.y || 0) - (positions.get(b.parents[0])?.y || 0));
      const x = 22 + dx * depth;
      html += `<div class="generation" style="left:${x}px">${depth ? '第 ' + depth + ' 代' : '基线'}</div>`;
      col.forEach((node, i) => {
        const y = 40 + (height - 52 - dy * col.length) / 2 + i * dy;
        positions.set(node.id, { x, y });
        const selected = picked === node.id;
        const style = picked && !active.has(node.id) ? 'dim' : selected ? 'selected' : '';
        html += `<button class="node ${esc(node.status)} ${style}" style="left:${x}px;top:${y}px" data-node="${esc(node.id)}" aria-pressed="${selected}">
        <b>${esc(node.id)}</b><strong>${speed(node.speedup)}</strong><small>${esc(node.layer || (node.generation ? '—' : 'Base'))} / ${esc(node.action)}</small><small>${esc(node.status)}</small></button>`;
      });
    }
    const paths = edges
      .map((e) => {
        const a = positions.get(e.source),
          b = positions.get(e.target);
        if (!a || !b) return '';
        const mid = (a.x + w + b.x) / 2,
          y1 = a.y + h / 2,
          y2 = b.y + h / 2;
        const tone = picked ? (active.has(e.source) && active.has(e.target) ? 'hot' : 'dim') : '';
        return `<path class="${e.kind} ${tone}" d="M${a.x + w} ${y1}C${mid} ${y1} ${mid} ${y2} ${b.x} ${y2}"/>`;
      })
      .join('');
    canvas.innerHTML = `<div class="sizer" style="width:${width * scale}px;height:${height * scale}px"><div class="diagram" style="transform:scale(${scale})"><svg width="${width}" height="${height}" aria-hidden="true">${paths}</svg>${html}</div></div>`;
    const fallback = matches.find((n) => keep.has(n.id) && (layer || status)) || byId.get(best) || visible[0];
    $('#inspector').innerHTML = inspection(byId.get(picked) ?? fallback, byId);
    for (const sign of [-1, 1]) {
      const button = $(sign === 1 ? '#plus' : '#minus');
      button.disabled = sign === 1 ? scale >= 2 : scale <= 0.2;
      button.onclick = () => {
        zoom = Math.max(0.2, Math.min(2, scale + sign * 0.15));
        setFilter('zoom', zoom.toFixed(2));
        draw();
      };
    }
  }
  canvas.onclick = (e) => {
    const button = e.target.closest('[data-node]');
    if (!button) return;
    const id = button.dataset.node;
    picked = id === picked ? null : id;
    setFilter('node', picked);
    draw();
    [...canvas.querySelectorAll('button')].find((b) => b.dataset.node === id)?.focus({ preventScroll: true });
  };
  for (const name of ['layer', 'verdict', 'leaves']) {
    $('#' + name).onchange = (e) => {
      setFilter(
        name === 'leaves' ? 'all' : name,
        name === 'leaves' ? (e.target.checked ? '1' : '') : e.target.value,
      );
      draw();
    };
  }
  $('#fit').onclick = () => {
    const width = canvas.querySelector('.diagram svg')?.width.baseVal.value;
    zoom = width ? Math.min(1, (canvas.clientWidth - 2) / width) : 0;
    setFilter('zoom', null);
    draw();
  };
  draw();
  window.onresize = () => {
    if (!zoom) draw();
  };
}
