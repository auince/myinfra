# 检查总控每小时获得的有效判决

独立查看正确性、吞吐量、延迟与补测来源时，请使用[三维验收报告](DIMENSIONS.md)。这里保留原版裁判的统计口径。

从项目根目录执行。仅查看计划、设备和判决数量时，可以省略所有站点。要追踪请求一致性异常的具体阶段，请提供这次运行使用的原始站点。

```sh
python -B -m agent_framework.pilots.kernel_loop.quality "$PRIVATE_RUNS/C7"
python -B -m agent_framework.pilots.kernel_loop.quality "$PRIVATE_RUNS/C7" \
  --site "$SITE_A" --site "$SITE_B"
```

工具只读总控、节点和站点的本地证据。JSON 仅包含固定字段、计数和时间，不输出设备标识、路径、任务标识、提示词及请求内容。不会发起模型调用、运行候选或重新执行裁判。原始判决保持不变。

## 如何解读

| 字段 | 含义 |
|---|---|
| `state`、`elapsed_s` | 从总控根日志的第一条事件起算，至 `director.finished` 截止。未封存时取查询时间，异常退出可能使时长偏大。 |
| `nodes.completed`、`nodes.valid_per_hour` | 已记录 `node.finished` 的节点总数，以及每小时 PASS 和 REJECT 的合计数。仅 PASS 计入 `passed`。同一节点只计一次。 |
| `devices.completed`、`resolved`、`invalid_pct` | 已配对的设备作业数，其中已有结论的数量，以及已有结论的设备作业中 INVALID 的占比。构建拒绝和调用失败通常未占卡，单独统计。 |
| `api.provider_failed`、`capacity_timeout` | 可从优化者的无效结论及总控的补充派工跳过记录确认的传输失败和容量等待超时。无需重试或读取响应。 |
| `api.tail_idle_s` | 最后一次调用结束至窗口末尾的空档。没有调用、调用仍在途或缺少配对记录时为 null。 |
| `budget.valid_at_limit` | 全部提案名额首次预留完毕时已有的有效结论数。预算取自首次总控快照及封存摘要，未达限额或预算未知时为 null。预留后被取消的名额仍计入当时的分配。 |
| `request_conservation` | `affected` 为原判请求一致性失效的节点数。仅在提供站点时对三个阶段分别调用 `inspect_baseline`。只有完整且唯一的原卡记录计入 `attributed`。 |

`phases` 的 prior、candidate、rollback 分别表示前对照、候选和原版回滚。同一个作业可以发生多项异常。例如 `combinations["prior+candidate"]` 表示只有前对照和候选同时失效的作业数量。阶段合计可能大于受影响作业数。未提供站点时 `attributed` 为零，不能据此推断某阶段正常。

如 `issues` 非空，请先核对对应记录，尤其是缺失的失败原因、预算或设备时间段。有缺失时分项计数可能偏低。本工具统计日志中的判决，不认证证据真伪或推断失败原因。结合 [执行器与设备利用率](README.md) 观察采样和阶段耗时。
