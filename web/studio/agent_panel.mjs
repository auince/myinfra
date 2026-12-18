import { $, esc, icon, badge, labels, request, taskScope, empty, clock, chips, bindChips } from './api.mjs';

function diffLines(text, sign) {
  if (typeof text !== 'string' || !text) return '';
  return text
    .replace(/\r?\n$/, '')
    .split(/\r?\n/)
    .map((line) => `<span class="${sign === '+' ? 'new' : 'old'}">${sign} ${esc(line)}</span>`)
    .join('');
}

function edits(d) {
  const files = Array.isArray(d.file_edits)
    ? d.file_edits.map((f) => [f?.file ?? f?.path, f?.edits])
    : Object.entries(d.file_edits ?? {});
  if (Array.isArray(d.edits)) files.push([d.target_file ?? d.file, d.edits]);
  return files
    .map(([file, changes]) => {
      if (!Array.isArray(changes)) return '';
      const code = changes
        .map((c) => diffLines(c?.old, '-') + diffLines(c?.new, '+'))
        .filter(Boolean)
        .join('<span class="hunk">@@</span>');
      return code
        ? `<div class="patch"><code>${icon('file')}${esc(file)}</code><pre>${code}</pre></div>`
        : '';
    })
    .join('');
}

export function guidanceBranches(refs) {
  if (!Array.isArray(refs)) return '';
  const valid = refs.filter((ref) => typeof ref?.node_id === 'string' && Number.isInteger(ref.round)
    && ['adopted', 'executed', 'verified'].includes(ref.status));
  if (!valid.length) return '';
  const results = { PASS: '通过', REJECT: '未通过', INVALID: '无效' };
  const branches = valid.map((branch) => {
    const result = branch.confirmation
      ? '复验' + (results[branch.confirmation] ?? '状态未知')
      : branch.screen
        ? '初筛' + (results[branch.screen] ?? '状态未知')
        : '';
    const label = [branch.node_id, `第 ${branch.round} 轮`, labels[branch.status], result].filter(Boolean).join(' ');
    return `<li>${esc(label)}</li>`;
  });
  return `<ul class="guidance-branches" aria-label="各分支的建议处理记录">${branches.join('')}</ul>`;
}

export function details(turn) {
  const d = turn.details || {};
  const reads = d.requests ?? d.windows ?? (d.action === 'read' ? [d] : []);
  const windows = Array.isArray(reads)
    ? reads
        .map((w) =>
          badge(
            'layer',
            `${w?.file ?? w?.path ?? w?.target_file ?? d.file ?? '—'}  L${w?.start_line ?? '—'}–${w?.end_line ?? '—'}`,
          ),
        )
        .join('')
    : '';
  const branches = Array.isArray(d.branches) ? d.branches : d.branch ? [d.branch] : [];
  const plan = branches
    .map(
      (b, i) =>
        `<li><b>${esc(b?.focus || '分支 ' + (i + 1))}</b><p>${esc(b?.hypothesis)}</p><p>${esc(b?.instructions || '')}</p></li>`,
    )
    .join('');
  return `<div class="turnBody"><p>${esc(turn.summary)}</p>
    <div class="result">${turn.status ? badge(turn.status) : ''}
    ${turn.model ? badge('', '请求模型 ' + turn.model) : ''}
    ${turn.reasoning_tokens != null ? badge('', '推理 ' + turn.reasoning_tokens + ' tokens') : ''}
    ${turn.output_tokens != null ? badge('', '输出 ' + turn.output_tokens + ' tokens') : ''}</div>
    ${guidanceBranches(d.guidance_branches)}
    ${plan ? `<b>总控分支规划　Wave ${esc(d.wave ?? turn.round)}　父节点 ${esc(d.parent_id)}</b><ol class="plan">${plan}</ol>` : ''}
    ${windows ? `<div class="result windows"><b>读取窗口</b>${windows}</div>` : ''}
    ${edits(d)}
    ${(d.error_kind || d.http_status || d.error) ? `<div class="error-box" role="status">${d.error_kind ? badge('failed', d.error_kind) : ''}${d.http_status ? badge('failed', 'HTTP ' + d.http_status) : ''}${d.error ? `<p>${esc(d.error)}</p>` : ''}</div>` : ''}
    <div class="raw"><details ${!plan && !windows && !d.edits && !d.file_edits ? 'open' : ''}><summary>原始 JSON（已脱敏）</summary><pre>${esc(JSON.stringify(d, null, 2))}</pre></details>
    <button type="button" class="copy">${icon('copy')}复制 JSON</button></div></div>`;
}

let toastTimer;
async function copyJSON(button) {
  const pre = button.parentElement.querySelector('pre');
  const toast = $('#toast');
  try {
    await navigator.clipboard.writeText(pre.textContent);
    toast.textContent = 'JSON 已复制';
    button.innerHTML = icon('check') + '已复制';
    setTimeout(() => (button.innerHTML = icon('copy') + '复制 JSON'), 2300);
  } catch {
    pre.parentElement.open = true;
    const range = document.createRange();
    range.selectNodeContents(pre);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    toast.textContent = '剪贴板不可用，已选中 JSON，请手动复制';
  }
  clearTimeout(toastTimer);
  toast.hidden = false;
  toastTimer = setTimeout(() => (toast.hidden = true), 3000);
}

function telemetry(t) {
  const parts = [
    t.node_id,
    t.round != null ? 'R' + t.round : null,
    t.turn != null ? 'T' + t.turn : null,
    t.latency_ms != null ? Math.round(t.latency_ms) + ' ms' : null,
    t.tokens != null ? t.tokens.toLocaleString() + ' tokens' : null,
    t.response_model || t.model || labels[t.status] || t.status,
  ];
  return esc(parts.filter(Boolean).join(' · '));
}

export function agentHistory(turns, params) {
  const roles = ['', 'director', 'optimizer', 'verdict', 'user'];
  const panel = $('#history');
  panel.innerHTML = `<div class="heading"><h2>Agent 对话历史 <small id="shown"></small></h2>
    ${chips(
      'role',
      '对话角色',
      roles.map((r) => [r, labels[r] || '全部']),
      params.get('role') || '',
    )}</div>
    <div class="turns"></div>`;
  const list = $('.turns');
  function draw() {
    const role = params.get('role');
    const shown = turns.filter((t) => !role || role === t.role);
    $('#shown').textContent = shown.length;
    list.innerHTML =
      shown
        .map(
          (t, i) => `<details data-turn="${esc(t.id)}"><summary>
      ${badge(t.role)}<time>${clock(t.ts)}</time><b>${esc(t.summary)}</b>
      <code title="${telemetry(t)}">${telemetry(t)}</code>${icon('next')}</summary>
      <div class="full" data-index="${i}"></div></details>`,
        )
        .join('') || empty('此角色暂无记录');
    list.scrollTop = 0;
    for (const el of list.children) {
      el.ontoggle = () => {
        const box = el.querySelector('[data-index]');
        if (el.open && !box.hasChildNodes()) box.innerHTML = details(shown[box.dataset.index]);
      };
    }
  }
  list.onclick = (e) => {
    const button = e.target.closest('.copy');
    if (button) copyJSON(button);
  };
  bindChips(panel, params, draw);
  draw();
}

function renderMessages(messages) {
  const box = $('#messages');
  const bottom = box.scrollHeight - box.scrollTop - box.clientHeight < 50;
  box.innerHTML =
    messages
      .map(
        (m) => `<div class="bubble ${esc(m.role)}">
    <div><b>${m.role === 'director' ? '总控' : '我'}</b><time>${clock(m.ts)}</time></div>
    <p>${esc(m.text)}</p>
    ${badge(m.status, ['delivered', 'applied'].includes(m.status) && m.applied_round != null ? '已投递至第 ' + m.applied_round + ' 轮' : labels[m.status])}
    ${guidanceBranches(m.guidance_branches)}</div>`,
      )
      .join('') || empty('向总控提问，或为下一轮发送建议。');
  if (bottom) box.scrollTop = box.scrollHeight;
}

export function mountChat(id, chat, refresh, kind) {
  const drawer = $('#drawer');
  const toggle = $('#toggle');
  toggle.setAttribute('aria-expanded', drawer.open);
  drawer.onclose = () => {
    if (drawer.open) return;
    document.body.classList.remove('chat-open');
    toggle.setAttribute('aria-expanded', 'false');
  };
  toggle.onclick = () => {
    if (drawer.open) {
      drawer.close();
      return;
    }
    if (matchMedia('(min-width: 78rem)').matches) {
      drawer.show();
      document.body.classList.add('chat-open');
    } else drawer.showModal();
    toggle.setAttribute('aria-expanded', 'true');
    $('#messages').scrollTop = $('#messages').scrollHeight;
    $('#input').focus();
  };
  if (drawer.dataset.task === id) {
    renderMessages(chat);
    return;
  }
  drawer.close();
  drawer.dataset.task = id;
  drawer.innerHTML = `<div class="heading"><h2 id="chat-title">总控对话 / ${esc(id)}</h2><button type="button" id="close" aria-label="关闭对话">${icon('close')}</button></div>
    <div id="messages" role="log" aria-live="polite"></div>
    <form><div class="controls chips">${['优先降低显存', '复验最佳节点', '检查基线漂移'].map((label) => `<button type="button" class="quick">${label}</button>`).join('')}</div>
    <label for="input">发给总控</label>
    <textarea id="input" name="message" autocomplete="off" maxlength="2000" rows="4" placeholder="Enter 发送，Shift+Enter 换行" required></textarea>
    <div id="chatError" role="alert"></div>
    <div class="heading"><select id="mode" aria-label="发送模式"><option value="guidance">建议入队</option><option value="ask">仅提问</option></select>
    <button class="primary" type="submit">${icon('send')}发送</button></div></form>`;
  if (kind === 'ssh') $('#mode option[value=ask]').remove();
  $('#close').onclick = () => {
    drawer.close();
    $('#toggle')?.focus({ preventScroll: true });
  };
  drawer.onkeydown = (e) => {
    if (e.key === 'Escape' && !e.isComposing) {
      e.preventDefault();
      $('#close').click();
    }
  };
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
      const data = await request('tasks/' + encodeURIComponent(id) + '/chat' + taskScope(id), {
        text,
        mode: $('#mode').value,
      });
      input.value = '';
      if (input.isConnected && $('#toggle')) {
        renderMessages(data.chat);
        $('#messages').scrollTop = $('#messages').scrollHeight;
        refresh();
      }
    } catch {
      error.textContent = '发送未确认，请刷新对话后重试。';
    } finally {
      input.readOnly = button.disabled = false;
      if (drawer.open) input.focus();
    }
  };
  renderMessages(chat);
}
