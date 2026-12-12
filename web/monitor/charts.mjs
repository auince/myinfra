import { el, panelMessage, phaseName, statDetails, statScope, time } from './view.mjs';

const definitions = [
  { key: 'loss-train', title: '训练损失', metric: 'loss', phase: 'train', unit: '1' },
  { key: 'loss-eval', title: '评估损失', metric: 'loss', phase: 'eval', unit: '1' },
  { key: 'rate', title: '学习率', metric: 'learning_rate', unit: '1' },
  { key: 'throughput', title: '训练吞吐', metric: 'training_throughput', legacyMetric: 'throughput' },
];

export function chartSeries(rows) {
  const chronology = [];
  let epoch = 0;
  for (const row of rows) {
    if (row.kind === 'gap' || row.kind === 'resume') epoch += 1;
    if (row.kind === 'metric' && row.step !== null) chronology.push({ ...row, epoch });
  }
  return definitions.flatMap((definition) => {
    const matching = chronology.filter((row) => (row.metric === definition.metric
      || (definition.legacyMetric && row.metric === definition.legacyMetric))
      && (!definition.phase || row.phase === definition.phase));
    const groups = Map.groupBy(matching, (row) => JSON.stringify(
      [row.metric, row.unit ?? definition.unit, row.phase, row.stat, row.scope, row.statObject, row.denominator]));
    if (!groups.size) return [{ ...definition, rows: [] }];
    return [...groups].map(([key, points], index) => ({
      ...definition, key: `${definition.key}-${index}`, unit: points[0].unit ?? definition.unit,
      metric: points[0].metric, scope: points[0].scope, stat: points[0].stat, phase: points[0].phase,
      rows: points.sort((a, b) => a.epoch - b.epoch || a.step - b.step || a.seq - b.seq),
    }));
  });
}

export function chartSegments(rows) {
  const segments = [];
  let segment = null;
  let epoch;
  for (const row of rows) {
    if (row.value === null || row.epoch !== epoch) segment = null;
    epoch = row.epoch;
    if (row.value === null) continue;
    if (!segment) {
      segment = [];
      segments.push(segment);
    }
    segment.push(row);
  }
  return segments;
}

function stepExtent(rows, run) {
  let lo = run.resumedFrom?.step ?? Infinity;
  let hi = run.resumedFrom?.step ?? -Infinity;
  for (const row of rows) {
    if (row.step === null) continue;
    lo = Math.min(lo, row.step);
    hi = Math.max(hi, row.step);
  }
  if (!Number.isFinite(lo)) return [0, 1];
  return lo === hi ? [Math.max(0, lo - 1), hi + 1] : [lo, hi];
}

function readingsExtent(rows) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const row of rows) {
    if (row.value === null) continue;
    lo = Math.min(lo, row.value);
    hi = Math.max(hi, row.value);
  }
  if (!Number.isFinite(lo)) return null;
  const span = hi - lo || Math.abs(lo) * 0.1 || 0.01;
  const base = 10 ** Math.floor(Math.log10(span / 3));
  const step = [1, 2, 2.5, 5, 10].find((size) => size * base >= span / 3) * base;
  if (!Number.isFinite(step) || step === 0) return null;
  const first = lo === hi && lo !== 0 ? Math.floor(lo / step) - 1 : Math.floor(lo / step);
  const last = Math.max(Math.ceil(hi / step), first + 3);
  return Array.from({ length: last - first + 1 }, (_, index) => (first + index) * step);
}

function svg(tag, attrs = {}, value) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, attr] of Object.entries(attrs)) node.setAttribute(name, attr);
  if (value !== undefined) node.textContent = value;
  return node;
}

export function axisLabels(ticks) {
  for (let digits = 2; digits <= 17; digits++) {
    const labels = ticks.map((value) => {
      if (value === 0) return '0';
      if (Math.abs(value) < 0.001 || Math.abs(value) >= 1e6) return value.toExponential(digits - 1);
      return Number(value.toPrecision(Math.max(4, digits))).toString();
    });
    if (new Set(labels).size === ticks.length) return labels;
  }
  return ticks.map(String);
}

function plot(series, extent, boundaries, selected, choose) {
  const node = svg('svg', { 'aria-hidden': 'true', class: 'trace' });
  const range = readingsExtent(series.rows);
  const labels = axisLabels(range ?? []);
  const segments = chartSegments(series.rows);
  const height = 172;
  let width;
  let positions = [];

  const draw = () => {
    node.setAttribute('viewBox', `0 0 ${width} ${height}`);
    const left = Math.max(width < 360 ? 49 : 63, ...labels.map((label) => label.length * 7 + 9));
    const right = width - 24;
    const top = 17;
    const bottom = 129;
    const x = (step) => left + (step - extent[0]) / (extent[1] - extent[0]) * (right - left);
    const y = (value) => range && value !== null
      ? bottom - (value / 2 - range[0] / 2) / (range.at(-1) / 2 - range[0] / 2) * (bottom - top) : bottom;
    const xTicks = width < 355 ? 3 : 5;
    node.replaceChildren();
    (range ?? [null, null]).forEach((tick, index) => {
      const tickY = range ? y(tick) : index === 0 ? bottom : top;
      node.append(svg('line', { x1: left, x2: right, y1: tickY, y2: tickY, class: 'grid-line' }));
      if (range) node.append(svg('text', { x: left - 7, y: tickY + 4, 'text-anchor': 'end' },
        labels[index]));
    });

    const steps = [...new Set(Array.from({ length: xTicks }, (_, index) =>
      Math.round(extent[0] + (extent[1] - extent[0]) * index / (xTicks - 1))))];
    const stepLabels = axisLabels(steps);
    steps.forEach((step, index) => {
      node.append(svg('text', { x: x(step), y: 149, 'text-anchor': 'middle' }, stepLabels[index]));
    });
    node.append(svg('text', { x: (left + right) / 2, y: 168, 'text-anchor': 'middle' }, '全局步'));
    for (const boundary of boundaries) {
      node.append(svg('line', { x1: x(boundary.step), x2: x(boundary.step), y1: top, y2: bottom,
        class: boundary.kind === 'gap' ? 'trace-gap' : 'trace-boundary' }));
    }
    for (const segment of segments) {
      if (segment.length > 1) node.append(svg('polyline', {
        points: segment.map((row) => `${x(row.step)},${y(row.value)}`).join(' '), class: 'trace-line',
      }));
    }
    positions = series.rows.map((row) => ({ row, x: x(row.step), y: y(row.value) }));
    for (const point of positions) {
      const active = point.row.seq === selected();
      if (point.row.value === null) {
        node.append(svg('path', { d: `M${point.x - 3} ${point.y - 3}l6 6m-6 0 6 -6`, class: 'missing-mark' }));
      } else {
        node.append(svg('circle', { cx: point.x, cy: point.y, r: active ? 5 : 3.2,
          class: active ? 'trace-selected' : 'trace-point' }));
      }
    }
  };

  node.addEventListener('click', (event) => {
    const bounds = node.getBoundingClientRect();
    const targetX = (event.clientX - bounds.left) / bounds.width * width;
    const targetY = (event.clientY - bounds.top) / bounds.height * height;
    let closest;
    let distance = 24;
    for (const point of positions) {
      const delta = Math.hypot(point.x - targetX, point.y - targetY);
      if (delta < distance) {
        closest = point;
        distance = delta;
      }
    }
    if (closest) choose(closest.row.seq);
  });

  const observer = new ResizeObserver(([entry]) => {
    width = Math.max(250, Math.round(entry.contentRect.width));
    draw();
  });
  node.setAttribute('height', height);
  observer.observe(node);
  return { node, draw, dispose: () => observer.disconnect() };
}

export function training(run, events, ended, selections, disposers) {
  const charts = chartSeries(events);
  if (!charts.some((chart) => chart.rows.length)) {
    const withoutSteps = events.some((event) => event.kind === 'metric');
    return panelMessage(withoutSteps ? '没有可绘制的全局步' : ended ? '本次运行未记录训练曲线' : '等待训练采样',
      withoutSteps ? '可在原始事件中核对未带步号的记录。'
        : ended ? '可切换尝试查看其他采样。' : '收到带全局步的记录后将在此显示。');
  }
  const extent = stepExtent(events, run);
  const boundaries = events.filter((event) => (event.kind === 'gap' || event.kind === 'resume') && event.step !== null);
  if (run.resumedFrom?.step != null && !boundaries.some((event) => event.kind === 'resume' && event.step === run.resumedFrom.step)) {
    boundaries.unshift({ kind: 'resume', step: run.resumedFrom.step, resumedFrom: run.resumedFrom.attemptId });
  }
  return el('div', {},
    el('div', { class: 'section-intro chart-intro' },
      el('p', { class: 'muted' }, '横轴为全局步。选择采样点可查看原值。'),
      boundaries.length ? el('ul', { class: 'boundaries' }, boundaries.map((marker) =>
        el('li', { class: marker.kind === 'resume' ? 'resume-key' : 'gap-key' },
          marker.kind === 'resume'
            ? `第 ${marker.step} 步续训${marker.resumedFrom ? `，来自 ${marker.resumedFrom}` : ''}`
            : `第 ${marker.step} 步采集缺口`))) : null),
    el('div', { class: 'charts' }, charts.map((chart) => {
      const axisUnit = chart.unit === '1' ? '无量纲' : chart.unit;
      const title = `${chart.title}${axisUnit ? `（${axisUnit}）` : ''}`;
      const caption = el('div', { class: 'chart-heading' }, el('h3', {}, title),
        el('span', { class: 'muted' }, statScope(chart)));
      if (!chart.rows.length) return el('section', { class: 'chart' }, caption,
        el('p', { class: 'chart-empty muted' }, ended ? '本次尝试未记录该指标。' : '等待该指标采样。'));

      const id = `point-${chart.key}`;
      const control = el('select', { id, name: id, autocomplete: 'off', 'aria-keyshortcuts': 'ArrowLeft ArrowRight' }, chart.rows.map((row) =>
        el('option', { value: row.seq }, `步 ${row.step} / #${row.seq}${row.value === null ? '（未采集）' : ''}`)));
      const reading = el('p', { class: 'point-reading', role: 'status' });
      let selected = chart.rows.find((row) => row.seq === selections.get(chart.key)) ?? chart.rows[0];
      const choose = (seq) => {
        selected = chart.rows.find((row) => row.seq === seq) ?? selected;
        selections.set(chart.key, selected.seq);
        control.value = selected.seq;
        const unit = selected.unit === '1' ? '' : ` ${selected.unit ?? '（单位未提供）'}`;
        reading.replaceChildren(
          el('strong', { class: 'reading-value' }, selected.value === null ? '未采集' : `${selected.value}${unit}`),
          ...(selected.statObject ? [el('span', {}, statDetails(selected))] : []),
          el('span', { class: 'muted' }, [phaseName(selected.phase), `尝试 ${run.attemptId}`].join(' / ')),
          time(selected.timestamp), ...(selected.reason ? [el('span', {}, selected.reason)] : []),
        );
      };
      choose(selected.seq);
      const trace = plot(chart, extent, boundaries, () => selected.seq, (seq) => {
        choose(seq);
        trace.draw();
      });
      control.addEventListener('change', () => {
        choose(Number(control.value));
        trace.draw();
      });
      control.addEventListener('keydown', (event) => {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
        event.preventDefault();
        const index = control.selectedIndex + (event.key === 'ArrowLeft' ? -1 : 1);
        const row = chart.rows[index];
        if (!row) return;
        choose(row.seq);
        trace.draw();
      });
      disposers.push(trace.dispose);
      return el('section', { class: 'chart' }, caption, trace.node,
        el('div', { class: 'chart-controls' }, el('label', { for: id }, '采样点'), control), reading);
    })));
}
