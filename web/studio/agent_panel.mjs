import { $, esc, icon, badge, labels, request, empty, clock, setFilter } from './api.mjs';

function details(d) {
  const json = (value) => esc(JSON.stringify(value, null, 2));
  const edits = Object.entries(d.file_edits ?? (d.edits ? { [d.target_file]: d.edits } : {}));
  const diffs = edits
    .map(
      ([file, changes]) =>
        `<p>${esc(file)}</p>${Array.isArray(changes) ? changes.map((c) => `<pre class="old">− ${esc(c?.old)}</pre><pre class="new">+ ${esc(c?.new)}</pre>`).join('') : ''}`,
    )
    .join('');
  const reads = d.requests || d.windows;
  return `${d.branches ? '<b>分支规划</b>' : reads ? '<b>读取窗口</b>' : ''}${diffs}<details open><summary>原始 JSON（已脱敏）</summary><pre>${json(d)}</pre></details>`;
}

export function agentHistory(turns, params) {
  let role = params.get('role') || '';
  const roles = ['', 'director', 'optimizer', 'verdict', 'user'];
  const panel = $('#history');
  function draw() {
    const shown = turns.filter((t) => !role || role === t.role);
    panel.innerHTML = `<div class="heading"><h2>Agent 对话历史 <small>${shown.length}</small></h2><div class="controls chips">
      ${roles.map((r) => `<button data-role="${r}" aria-pressed="${role === r}">${labels[r] || '全部'}</button>`).join('')}</div></div>
      <div class="turns">${
        shown
          .map(
            (t, i) => `<details data-turn="${esc(t.id)}"><summary>
        ${badge(t.role)}<time>${clock(t.ts)}</time><code>${t.round ? 'R' + esc(t.round) : ''} ${esc(t.node_id || '')}</code>
        <b>${esc(t.summary)}</b><small>${esc(t.response_model || t.model || labels[t.status] || t.status || '')} ${t.latency_ms ? Math.round(t.latency_ms) + ' ms' : ''}</small>${icon('next')}</summary>
        <div class="full"><p>轮内调用 ${esc(t.turn)}　${esc(t.status || '')}　${esc(t.model || '')}　${t.tokens ? esc(t.tokens) + ' tokens / 推理 ' + esc(t.reasoning_tokens) : ''}</p><div data-index="${i}"></div></div></details>`,
          )
          .join('') || empty('此角色暂无记录')
      }</div>`;
    for (const el of panel.querySelectorAll('[data-turn]'))
      el.ontoggle = () => {
        const box = el.querySelector('[data-index]');
        if (el.open && !box.hasChildNodes()) box.innerHTML = details(shown[box.dataset.index].details);
      };
    for (const el of panel.querySelectorAll('[data-role]'))
      el.onclick = () => {
        role = el.dataset.role;
        setFilter('role', role);
        draw();
        panel.querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
      };
  }
  draw();
}

function renderMessages(messages) {
  const box = $('#messages');
  const bottom = box.scrollHeight - box.scrollTop - box.clientHeight < 50;
  box.innerHTML =
    messages
      .map(
        (m) => `<div class="bubble ${m.role}">
    <div><b>${m.role === 'director' ? '总控' : '我'}</b><time>${clock(m.ts)}</time></div>
    <p>${esc(m.text)}</p>
    ${badge(m.status, m.status === 'applied' && m.applied_round != null ? '已在第 ' + m.applied_round + ' 轮生效' : labels[m.status])}</div>`,
      )
      .join('') || empty('向总控提问，或为下一轮发送建议。');
  if (bottom) box.scrollTop = box.scrollHeight;
}

export function mountChat(id, chat, refresh) {
  const drawer = $('#drawer');
  $('#toggle').onclick = () => {
    drawer.showModal();
    $('#messages').scrollTop = $('#messages').scrollHeight;
    $('#input').focus();
  };
  if (drawer.dataset.task === id) {
    renderMessages(chat);
    return;
  }
  drawer.close();
  drawer.dataset.task = id;
  drawer.innerHTML = `<div class="heading"><h2 id="chat-title">总控对话 / ${esc(id)}</h2><button id="close" aria-label="关闭对话">${icon('close')}</button></div>
    <div id="messages" role="log" aria-live="polite"></div>
    <form><div class="controls chips">${['优先降低显存', '复验最佳节点', '检查基线漂移'].map((label) => `<button type="button" class="quick">${label}</button>`).join('')}</div>
    <label for="input">发给总控</label>
    <textarea id="input" maxlength="2000" rows="4" placeholder="Enter 发送，Shift+Enter 换行" required></textarea>
    <div id="chatError" role="alert"></div>
    <div class="heading"><select id="mode" aria-label="发送模式"><option value="guidance">建议入队</option><option value="ask">仅提问</option></select>
    <button class="primary" type="submit">${icon('send')}发送</button></div></form>`;
  $('#close').onclick = () => drawer.close();
  drawer.onclick = (e) => {
    if (e.target === drawer && e.clientX < drawer.getBoundingClientRect().left) drawer.close();
  };
  const input = $('#input'),
    form = drawer.querySelector('form'),
    error = $('#chatError');
  for (const el of drawer.querySelectorAll('.quick'))
    el.onclick = () => {
      input.value = el.textContent;
      input.focus();
      $('#mode').value = 'guidance';
    };
  input.onkeydown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      form.requestSubmit();
    }
  };
  form.onsubmit = async (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text || input.readOnly) return;
    const button = form.querySelector('[type=submit]');
    input.readOnly = button.disabled = true;
    error.textContent = '';
    try {
      const data = await request('tasks/' + encodeURIComponent(id) + '/chat', {
        text,
        mode: $('#mode').value,
      });
      input.value = '';
      if (input.isConnected) {
        renderMessages(data.chat);
        $('#messages').scrollTop = $('#messages').scrollHeight;
        refresh();
      }
    } catch {
      error.textContent = '发送未确认，请刷新对话后重试。';
    } finally {
      input.readOnly = button.disabled = false;
      input.focus();
    }
  };
  renderMessages(chat);
}
