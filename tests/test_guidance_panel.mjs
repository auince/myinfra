import assert from 'node:assert/strict';
import test from 'node:test';
import { guidanceBranches } from '../web/studio/agent_panel.mjs';
import { labels } from '../web/studio/api.mjs';

test('legacy acknowledgments and delivered messages make no adoption claim', () => {
  assert.equal(labels.applied, '已投递');
  assert.equal(labels.delivered, '已投递');
  assert.equal(guidanceBranches(), '');
  assert.equal(guidanceBranches([]), '');
  assert.equal(guidanceBranches([null, {}, { status: 'verified' }]), '');
});

test('the same suggestion can have different outcomes across sibling branches', () => {
  const output = guidanceBranches([
    { node_id: 'A1', round: 1, status: 'adopted' },
    { node_id: 'A2', round: 2, status: 'executed', screen: 'REJECT' },
    { node_id: 'A3', round: 3, status: 'verified', confirmation: 'PASS' },
    { node_id: '<invalid>', round: 4, status: 'executed', confirmation: 'INVALID' },
  ]);
  assert.match(output, /A1 第 1 轮 已采纳/);
  assert.match(output, /A2 第 2 轮 已执行 初筛未通过/);
  assert.match(output, /A3 第 3 轮 已验证 复验通过/);
  assert.match(output, /&lt;invalid&gt; 第 4 轮 已执行 复验无效/);
  assert.ok(!output.includes('<invalid>'));
});
