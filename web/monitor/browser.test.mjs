import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { once } from 'node:events';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { createLocalServer } from './serve.mjs';
import { fixtureReply } from './fixtures.mjs';

const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const output = process.env.MONITOR_EVIDENCE;
if (output) await mkdir(output, { recursive: true });
const requests = [];
let failure;
let fixtureKind = 'simulated';
let oldEvents = false;
let heldRounds = false;
let verdictShape;
let invalidBounds = false;
let opaqueIds = false;
let taskTree;
const longRun = 'opaque/' + 'unbroken'.repeat(17) + '?中文';
const longTask = 'task-' + 'long'.repeat(24);
const service = createLocalServer({ api: async (url) => {
  const path = url.pathname;
  requests.push(path + url.search);
  if (failure?.(url)) return { status: 503, body: {} };
  if (taskTree && path.endsWith('/tasks/vision-fixture/optimization-tree')) {
    return { status: 200, body: { schema_version: 'v0', data_kind: 'simulated',
      task_id: 'vision-fixture', has_tree: true, tree: taskTree } };
  }
  if (heldRounds && url.searchParams.get('task_id') === 'vision-fixture') await delay(1_000);
  if (oldEvents && path.endsWith('/A2/events')) await delay(1_000);
  if (invalidBounds && path.endsWith('/G1/events')) return { status: 410, body: { first_available_seq: 4, last_seq: 2 } };
  const result = fixtureReply(url.href, { kind: fixtureKind, privateFields: true });
  if (opaqueIds && url.searchParams.get('group_by') === 'task') {
    Object.assign(result.body.items[0], { run_id: longRun, task_id: longTask, model: '<b>文字模型</b>' });
  }
  if (verdictShape && path.endsWith('/R6')) result.body.final_result = verdictShape;
  return result;
} });
const emptyService = createLocalServer();
for (const server of [service, emptyService]) {
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
}
const origin = `http://127.0.0.1:${service.address().port}`;
const unavailable = `http://127.0.0.1:${emptyService.address().port}`;
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH, headless: true,
  args: ['--disable-gpu', '--disable-background-networking', '--disable-sync', '--disable-component-update', '--no-first-run'],
});
const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
const forbidden = [];
await context.route('**/*', (route) => {
  const url = new URL(route.request().url());
  if (url.origin === origin || url.origin === unavailable) return route.continue();
  forbidden.push(url.origin);
  return route.abort();
});
const page = await context.newPage();
const errors = [];
page.on('pageerror', (error) => errors.push(error.message));
page.setDefaultTimeout(5500);
const visible = (locator) => locator.waitFor({ state: 'visible' });
const text = (locator, content) => locator.filter({ hasText: content }).waitFor();
const heading = (label) => visible(page.getByRole('heading', { name: label, exact: true }));
const task = (name) => page.getByRole('button', { name: '轮次与分支 · ' + name, exact: true });
const run = (name, scope = page) => scope.getByRole('link', { name, exact: true });
const goto = (query = '', target = origin) => page.goto(target + '/web/monitor/' + query);
const shot = (file, fullPage = false) => output ? page.screenshot({ path: join(output, file), fullPage }) : null;
const check = (label) => console.log('PASS ' + label);
const checkedWidths = [320, 375, 414, 768, 1024, 1280, 1440, 1920];

async function noOverflow(label) {
  for (const width of checkedWidths) {
    await page.setViewportSize({ width, height: 900 });
    const right = await page.evaluate(() => {
      const selectors = '.records tbody, .chart, .filters, .trace, .rounds, .source-field';
      return Math.max(document.documentElement.scrollWidth,
        ...Array.from(document.querySelectorAll(selectors), (node) => node.getBoundingClientRect().right));
    });
    assert.ok(right <= width + 1, `${label} ${width}px right edge ${right}`);
  }
  await page.setViewportSize({ width: 1440, height: 900 });
}

async function checkTimeCellSpacing(table, label) {
  for (const width of [375, 320, 414, 480, 640, 641, 768, 960, 961, 1024]) {
    await page.setViewportSize({ width, height: 900 });
    const measurements = await table.locator(':scope > tbody > tr:not(.expand-row)').evaluateAll((rows) => {
      function textRects(element) {
        const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
        const range = document.createRange();
        const rectangles = [];
        while (walker.nextNode()) {
          const text = walker.currentNode;
          if (!text.data.trim() || !text.parentElement.checkVisibility()) continue;
          range.selectNodeContents(text);
          rectangles.push(...Array.from(range.getClientRects()).filter((rect) => rect.width > 0 && rect.height > 0));
        }
        return rectangles;
      }

      return rows.flatMap((row, index) => [...row.querySelectorAll(':scope > .time-cell time')].map((time) => {
        const cell = time.closest('.time-cell');
        const bounds = cell.getBoundingClientRect();
        const parts = textRects(time);
        const neighbors = [...row.cells].filter((other) => other !== cell).flatMap(textRects);
        const gaps = parts.flatMap((part) => neighbors
          .filter((neighbor) => part.top < neighbor.bottom && neighbor.top < part.bottom)
          .map((neighbor) => Math.max(neighbor.left - part.right, part.left - neighbor.right)));
        return {
          row: index + 1,
          field: cell.querySelector('.cell-label').textContent,
          shown: time.innerText.replace(/\s+/g, ' '),
          expected: time.dateTime.slice(5, 19).replace('T', ' '),
          visible: parts.length > 0 && parts.every((part) =>
            part.left >= Math.max(0, bounds.left) - 0.5 && part.right <= Math.min(innerWidth, bounds.right) + 0.5),
          gap: gaps.length ? Math.min(...gaps) : null,
        };
      }));
    });
    assert.ok(measurements.length >= 2, `${label} ${width}px has timestamps to measure`);
    for (const { row, field, shown, expected, visible: withinCell, gap } of measurements) {
      const at = `${label} ${width}px row ${row} ${field}`;
      assert.equal(shown, expected, `${at} keeps both the date and seconds`);
      assert.ok(withinCell, `${at} text exceeds its cell`);
      assert.ok(gap === null || gap >= 8, `${at} leaves only ${gap}px from adjacent text`);
    }
  }
  await page.setViewportSize({ width: 1440, height: 900 });
}

try {
  await goto();
  await visible(task('视觉吞吐试验'));
  await text(page.locator('#source-status'), '同源接口 / 模拟数据');
  assert.equal(await page.locator('.group-table > tbody > tr').count(), 6);
  assert.match(requests[0], /^\/api\/v1\/tasks\?/);
  assert.match(requests[1], /limit=50&group_by=task$/);
  assert.doesNotMatch(await page.locator('body').innerText(), /PRIVATE_FIELD_SENTINEL/);
  await shot('01-dashboard-same-origin-simulated.png');
  await noOverflow('group home');
  await checkTimeCellSpacing(page.locator('.group-table'), 'group home');
  const tasks = await page.locator('table.group-table').ariaSnapshot();
  assert.match(tasks, /columnheader "任务与轮数"/);
  assert.match(tasks, /button "轮次与分支 · 视觉吞吐试验"/);
  assert.match(tasks, /link "视觉吞吐试验"/);
  const subject = run('视觉吞吐试验');
  assert.match(await subject.getAttribute('href'), /task_id=vision-fixture/);
  await subject.press('Enter');
  await heading('视觉吞吐试验');
  await visible(page.getByText('暂无优化树', { exact: true }));
  await page.locator('.task-history > summary').press('Enter');
  await visible(run('R4', page.locator('#task-rounds')));
  await page.locator('#task-back').press('Enter');
  await visible(subject);
  assert.ok(await subject.evaluate(element => document.activeElement === element));
  taskTree = { version: 'optimization-tree-v1', tree_id: 'position', snapshot_cursor: 1, root_node_id: 'top',
    nodes: [{ node_id: 'top', parent_node_id: null }, { node_id: 'group', parent_node_id: 'top' },
      ...Array.from({ length: 9 }, (_, i) => ({ node_id: 'child-' + i, parent_node_id: 'group',
        detail: { optimization_point: 'SAMPLE_POINT' } }))] };
  const control = key => page.locator('[data-control="' + key + '"]');
  await subject.press('Enter');
  const entries = await page.evaluate(() => history.length);
  for (const key of ['select-group', 'zoom', '下一组group', 'select-child-8']) await control(key).press('Enter');
  assert.doesNotMatch(await page.evaluate(() => JSON.stringify(history.state)), /SAMPLE_POINT|child-0|nodes|numbers/);
  taskTree.snapshot_cursor++;
  taskTree.nodes.at(-1).detail = null;
  await page.reload();
  await visible(control('select-child-8'));
  assert.equal(await control('select-child-8').getAttribute('aria-pressed'), 'true');
  assert.equal(await page.locator('.map-cell').first().getAttribute('data-node-id'), 'group');
  assert.doesNotMatch(await page.locator('.node-info').innerText(), /SAMPLE_POINT/);
  assert.equal(await page.evaluate(() => history.length), entries);
  taskTree.nodes.at(-1).parent_node_id = 'top';
  taskTree.snapshot_cursor++;
  await page.reload();
  await visible(control('select-top'));
  assert.equal(await control('select-top').getAttribute('aria-pressed'), 'true');
  await control('missing').press('Enter');
  assert.doesNotMatch(await page.locator('.node-info').innerText(), /相对父版变化|对父版增益/);

  // The focused page anchor is not the selected subtree.
  taskTree.nodes.push({ node_id: 'outer', parent_node_id: 'top' });
  taskTree.nodes[1].parent_node_id = 'outer';
  taskTree.snapshot_cursor++;
  await page.reload();
  for (const key of ['select-outer', 'zoom', '下一组group']) await control(key).press('Enter');
  const anchor = await page.evaluate(() => document.activeElement.closest('.map-cell').dataset.nodeId);
  assert.match(anchor, /^child-/);
  taskTree.nodes = taskTree.nodes.filter(node => node.node_id !== anchor);
  taskTree.snapshot_cursor++;
  for (let i = 0; i < 2; i++) {
    await page.reload();
    await visible(control('select-outer'));
    assert.equal(await control('select-outer').getAttribute('aria-pressed'), 'true');
    assert.equal(await page.locator('.map-cell').first().getAttribute('data-node-id'), 'outer');
    assert.ok(await control('select-outer').evaluate(el => document.activeElement === el));
  }

  // A fresh document must reject a known-stale first response before rendering.
  const old = taskTree;
  taskTree = { ...old, detail_revision: 1, nodes: old.nodes.map(n => ({ ...n, detail: null })) };
  await page.locator('#task-refresh').press('Enter');
  await page.waitForFunction(() => history.state?.treeFloor?.detailRevision === 1);
  const current = taskTree;
  taskTree = old;
  await page.reload();
  await visible(page.getByText(/收到过期的优化树/));
  assert.equal(await page.locator('.map-cell').count(), 0);
  taskTree = current;
  await page.getByRole('button', { name: '重试分支' }).click();
  await visible(control('select-outer'));
  assert.doesNotMatch(await page.locator('#view').innerText(), /SAMPLE_POINT/);
  assert.equal(await page.evaluate(() => history.length), entries);
  taskTree = null;
  await page.goBack();
  await visible(subject);
  assert.ok(await subject.evaluate(element => document.activeElement === element));
  check('reload keeps only validated tree position, refreshes details and rejects changed parents');
  await page.locator('#q').fill('R1');
  await page.locator('#status').selectOption('cancelled');
  await page.getByRole('button', { name: '筛选', exact: true }).click();
  await visible(run('R1'));
  assert.equal(await page.locator('.group-table > tbody > tr').count(), 1);
  for (let step = 0; step < 10; step += 1) {
    await page.keyboard.press('Tab');
    if (await task('视觉吞吐试验').evaluate((node) => document.activeElement === node)) break;
  }
  assert.match(await task('视觉吞吐试验').evaluate((node) => getComputedStyle(node).outlineStyle), /solid/);
  await page.keyboard.press('Enter');
  const rounds = page.locator('#task-rounds');
  await visible(run('R4', rounds));
  await checkTimeCellSpacing(rounds.locator('.round-table'), 'expanded rounds');
  assert.equal(await task('视觉吞吐试验').getAttribute('aria-expanded'), 'true');
  assert.match(await rounds.innerText(), /含未匹配轮次/);
  assert.match(requests.find((url) => url.endsWith('task_id=vision-fixture')), /q=&type=&status=&freshness=/);
  await page.locator('#round-next-page').click();
  await visible(run('R1', rounds));
  const deep = page.url();
  await page.reload();
  await visible(run('R1', rounds));
  assert.equal(page.url(), deep);
  await run('R1', rounds).press('Enter');
  await heading('R1');
  await text(page.locator('#event-content'), '本次运行未记录推理指标');
  await page.locator('#back-link').press('Enter');
  await visible(run('R1', rounds));
  await page.waitForFunction(() => document.activeElement.closest('#task-rounds') && document.activeElement.dataset.runId === 'R1');
  await rounds.getByRole('button', { name: '上一页' }).click();
  await visible(run('R4', rounds));
  await task('视觉吞吐试验').press('Space');
  await task('视觉吞吐试验').waitFor();
  assert.equal(await task('视觉吞吐试验').getAttribute('aria-expanded'), 'false');
  await page.getByRole('button', { name: '清除', exact: true }).click();
  await visible(task('视觉吞吐试验'));
  await page.locator('#next-page').click();
  await text(page.locator('.paging'), '第 2 页 / 末页');
  const groupPage = page.url();
  await page.reload();
  await text(page.locator('.paging'), '第 2 页 / 末页');
  assert.equal(page.url(), groupPage);
  await page.locator('#previous-page').click();
  await visible(task('视觉吞吐试验'));
  await page.getByRole('link', { name: '最近更新，改为从旧到新' }).click();
  await page.locator('th[aria-sort="ascending"]').waitFor();
  await goto('?view=runs');
  await visible(run('R7'));
  await checkTimeCellSpacing(page.locator('.run-table'), 'ungrouped runs');
  check('date and seconds are complete, contained, and at least 8px from same-line neighboring text in all three tables at 10 widths');
  assert.equal(await page.locator('.task-toggle').count(), 0);
  assert.ok(requests.some((url) => url === '/api/v1/runs?q=&type=&status=&freshness=&sort=-updated_at&cursor=&limit=50'));
  check('grouped, filtered representative, all rounds, keyboard, sort, both cursors, deep links, return focus, legacy GET');

  await goto();
  await visible(task('视觉吞吐试验'));
  failure = (url) => url.searchParams.get('task_id') === 'vision-fixture';
  await task('视觉吞吐试验').click();
  await text(page.locator('#task-rounds'), '轮次读取失败');
  failure = null;
  await page.getByRole('button', { name: '重试轮次' }).click();
  await visible(run('R4', rounds));
  heldRounds = true;
  await task('视觉吞吐试验').click();
  await task('视觉吞吐试验').click();
  await visible(page.locator('#task-rounds .skeleton'));
  await page.locator('.task-toggle').filter({ hasText: 'GRPO 训练' }).first().click();
  await visible(run('R7', rounds));
  await delay(1050);
  assert.equal(await run('R4', rounds).count(), 0);
  heldRounds = false;
  await page.locator('#source-select').selectOption('replay');
  await text(page.locator('#source-status'), '本地回放 / 回放数据');
  assert.equal(await page.locator('#task-rounds').count(), 0);
  await visible(run('R7'));
  await run('R7').click();
  await text(page.locator('#event-status'), '已读完封存尾页');
  assert.equal(await page.locator('#raw-events summary').innerText(), '原始事件（20）');
  await page.locator('#source-select').selectOption('demo');
  await text(page.locator('#source-status'), '本地模拟 / 模拟数据');
  await visible(run('R7'));
  await run('R7').click();
  await text(page.locator('#event-status'), '正在订阅增量事件');
  check('rounds retry and stale task response; same run ID stays isolated between simulated and replay sources');

  await visible(page.locator('#point-loss-train-0'));
  await page.locator('#point-loss-train-0').focus();
  await page.keyboard.press('Home');
  for (const [title, value] of [['训练损失（无量纲）', '0.62'], ['评估损失（无量纲）', '0.71'], ['学习率（无量纲）', '0.000012']]) {
    const chart = page.locator('.chart').filter({ has: page.getByRole('heading', { name: title, exact: true }) });
    assert.equal(await chart.locator('.reading-value').innerText(), value);
  }
  await page.keyboard.press('ArrowRight');
  await text(page.locator('.chart').first().locator('.point-reading'), '未采集');
  await page.locator('#point-throughput-0').selectOption('11');
  assert.equal(await page.locator('.chart').last().locator('.reading-value').innerText(), '0 samples/s');
  const rawEvents = page.locator('#raw-events');
  await rawEvents.locator('summary').click();
  const rawLoss = rawEvents.getByRole('row').filter({ has: page.getByRole('rowheader', { name: '2', exact: true }) });
  assert.equal(await rawLoss.getByRole('cell').nth(7).innerText(), '1');
  await rawEvents.locator('summary').click();
  await page.locator('#point-loss-train-0').selectOption('2');
  await shot('03-training-demo.png', true);
  await noOverflow('training detail');
  await page.setViewportSize({ width: 375, height: 900 });
  await shot('04-narrow-training-demo.png', true);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.locator('#attempt-select').focus();
  await page.keyboard.press('ArrowRight');
  await page.waitForFunction(() => document.querySelector('#attempt-select')?.value === 'A1');
  await text(page.locator('.detail-header'), '写入检查点后进程退出');
  await text(page.locator('#event-status'), '已读完封存尾页');
  assert.equal(await page.locator('#raw-events summary').innerText(), '原始事件（4）');
  await page.locator('#attempt-select').selectOption('A2');
  await text(page.locator('#event-status'), '正在订阅增量事件');
  check('dimensionless chart titles and values, original unit in raw events, dimensional throughput, keyboard selection, missing and resumed samples');

  oldEvents = true;
  await goto('?run=R7');
  await visible(page.locator('#attempt-select'));
  await page.locator('#attempt-select').selectOption('A1');
  await text(page.locator('#event-status'), '已读完封存尾页');
  await delay(1050);
  assert.equal(await page.locator('#raw-events summary').innerText(), '原始事件（4）');
  oldEvents = false;
  await goto('?run=R9');
  await text(page.locator('#event-status'), '已读完封存尾页');
  await text(page.locator('#event-note'), '1–3 已不可补读');
  assert.deepEqual(requests.filter((url) => url.includes('/G1/events')).slice(-3).map((url) =>
    Number(new URL(url, origin).searchParams.get('after_seq'))), [0, 3, 4]);
  await page.locator('#raw-events summary').click();
  assert.deepEqual(await page.locator('.event-table tbody th .cell-value').allTextContents(), ['4', '5']);
  await shot('06-expired-cursor-rebuilt-same-origin-simulated.png');
  invalidBounds = true;
  await goto('?run=R9');
  await text(page.locator('#event-status'), '没有提供有效的补读边界');
  const count = requests.filter((url) => url.includes('/G1/events')).length;
  await delay(4250);
  assert.equal(requests.filter((url) => url.includes('/G1/events')).length, count);
  invalidBounds = false;
  await goto('?run=R8');
  await text(page.locator('#event-status'), '同键冲突');
  assert.equal(await page.locator('#raw-events summary').innerText(), '原始事件（1）');
  check('late A2 response ignored; 410 bounds 4–5 request 0/3/4, retained gap, invalid 410 stops; conflict keeps trusted data');
  failure = (url) => url.pathname.endsWith('/A2/events');
  await goto('?run=R7');
  await text(page.locator('#event-status'), '连接中断，正在重连');
  const beforeSwitch = requests.filter((url) => url.includes('/A2/events')).length;
  await page.locator('#source-select').selectOption('replay');
  await visible(run('R7'));
  await run('R7').click();
  await text(page.locator('#event-status'), '已读完封存尾页');
  await delay(4250);
  assert.equal(requests.filter((url) => url.includes('/A2/events')).length, beforeSwitch);
  failure = null;
  check('old API reconnection timer cannot restart after replacing the active source');

  await goto('?run=R6');
  await text(page.locator('#event-content'), '首 token 延迟');
  await text(page.locator('#event-content'), '未采集');
  assert.doesNotMatch(await page.locator('#event-content').innerText(), /请求延迟/);
  await goto('?run=R5');
  await text(page.locator('#event-content'), '端到端');
  assert.match(await page.locator('.metric-table tbody').first().innerText(), /超时请求数[\s\S]*0/);
  await shot('02-inference-same-origin-simulated.png', true);
  await noOverflow('inference detail');
  await goto('?run=R4');
  await text(page.locator('#event-content'), 'GPU 前向');
  verdictShape = { optimization_result: 'failed', verdict: 'LEGACY' };
  await goto('?run=R6');
  await text(page.locator('.detail-header'), 'LEGACY');
  for (const raw_verdict of ['LEGACY', 'OTHER']) {
    verdictShape = { optimization_result: 'failed', verdict: 'LEGACY', raw_verdict };
    await goto('?run=R6');
    await text(page.locator('.detail-header'), 'LEGACY');
    assert.match(await page.locator('.detail-header').innerText(), /执行成功[\s\S]*优化未通过/);
    assert.equal((await page.locator('.detail-header').innerText()).includes('来源判定冲突'), raw_verdict === 'OTHER');
  }
  verdictShape = undefined;
  check('batch TTFT missing, online zero and distinct scopes, vision scope, verdict same/legacy/conflict remain authoritative');

  await goto('?run=R2');
  await text(page.locator('.detail-header'), '采集中断');
  await text(page.locator('#event-content'), '72.1');
  await context.setOffline(true);
  await text(page.locator('#network-status'), '浏览器已离线');
  await page.getByRole('button', { name: '重试读取', exact: true }).click();
  await text(page.locator('#event-status'), '连接中断，正在重连');
  assert.match(await page.locator('#event-content').innerText(), /72.1/);
  await shot('05-reconnecting-same-origin-simulated.png');
  await context.setOffline(false);
  await text(page.locator('#event-status'), '正在订阅增量事件');
  await goto('', unavailable);
  await text(page.locator('#run-results'), '运行列表读取失败');
  assert.equal(await page.locator('table').count(), 0);
  assert.doesNotMatch(await page.locator('#source-status').innerText(), /模拟/);
  await shot('07-default-no-api.png');
  await page.locator('#source-select').selectOption('demo');
  await visible(run('R7'));
  await goto('?source=demo&case=empty');
  await text(page.locator('#run-results'), '暂无运行记录');
  await goto('?source=demo&q=DOES-NOT-EXIST');
  await text(page.locator('#run-results'), '没有匹配的运行');
  await page.getByRole('button', { name: '清除筛选' }).click();
  await visible(run('R7'));
  await goto('?source=demo&cursor=expired&page=2');
  await text(page.locator('.inline-status'), '首页');
  fixtureKind = 'live';
  await goto();
  await text(page.locator('#source-status'), '现场数据');
  fixtureKind = 'replay';
  await run('R7').click();
  await text(page.locator('#run-header'), '数据来源不一致');
  assert.equal(await page.locator('#event-content').count(), 0);
  check('offline/reconnect retains data; default no fallback; separate empty states; cursor reset; live/replay mismatch rejected');
  fixtureKind = 'simulated';
  opaqueIds = true;
  await goto();
  await visible(run(longRun));
  assert.match(await run(longRun).getAttribute('href'), /%2F.*%3F/);
  assert.ok((await page.locator('.run-table').innerText()).includes('<b>文字模型</b>'));
  await noOverflow('opaque run and task identifiers');
  const touch = await browser.newContext({
    viewport: { width: 375, height: 900 }, isMobile: true, hasTouch: true, deviceScaleFactor: 1, reducedMotion: 'reduce',
  });
  await touch.route('**/*', (route) => new URL(route.request().url()).origin === origin ? route.continue() : route.abort());
  const mobile = await touch.newPage();
  await mobile.goto(origin + '/web/monitor/?source=demo&run=R7');
  await text(mobile.locator('#event-status'), '正在订阅增量事件');
  const mobileChart = mobile.locator('.chart').first();
  await mobileChart.locator('.trace-point').last().tap();
  assert.equal(await mobileChart.locator('.reading-value').innerText(), '0.43');
  const touchHeight = await mobile.locator('#attempt-select').evaluate((node) => node.getBoundingClientRect().height);
  assert.ok(touchHeight >= 48);
  if (output) await mobile.screenshot({ path: join(output, '04-narrow-training-demo.png'), fullPage: true });
  await touch.close();
  check('coarse pointer tap selects raw value; attempt selector is at least 48 CSS px');
  assert.deepEqual(errors, []);
  assert.deepEqual(forbidden, []);
  check('loopback only, zero page exceptions, accessibility tree and eight responsive widths');
} finally {
  await browser.close();
  await Promise.all([service, emptyService].map((server) => new Promise((resolve) => server.close(resolve))));
}
