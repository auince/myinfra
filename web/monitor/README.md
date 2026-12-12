# myInfra 任务监控

中文只读工作台。首页按任务浏览，展开任务查看各轮运行，再进入该轮详情选择执行尝试。面向支持 ES 模块、`Map.groupBy` 和 `AbortSignal.any` 的现代浏览器。

## 本地启动

在仓库根目录使用 Node.js 22 或更新版本运行。页面无第三方运行依赖，测试服务仅监听 `127.0.0.1`。

```sh
node web/monitor/serve.mjs 8765
```

| 页面 | 地址 |
| --- | --- |
| 默认同源接口 | http://127.0.0.1:8765/ |
| 显式模拟 | http://127.0.0.1:8765/?source=demo |
| 模拟训练 R7 | http://127.0.0.1:8765/?source=demo&run=R7 |
| 模拟在线推理 | http://127.0.0.1:8765/?source=demo&run=R5 |
| 显式样例回放 | http://127.0.0.1:8765/?source=replay |
| 模拟空站 | http://127.0.0.1:8765/?source=demo&case=empty |
| 原按运行视图 | http://127.0.0.1:8765/?source=demo&view=runs |

静态模式下默认入口会显示同源接口读取失败，可重试或手动切换数据入口。若要用同一个浏览器入口联调本机模拟响应，单独启动另一个监听端口。

```sh
node web/monitor/serve.mjs 8766 --fixture-api
```

打开 `http://127.0.0.1:8766/`。这时通过 HTTP 接口获取 `simulated`，来源条显示“同源接口 / 模拟数据（非实测）”。显式回放样例使用封存事件并标记 `replay`。两种数据都不能用于正式验收。

## 同源集成

用任意静态服务提供 `index.html`、`monitor.css`、`mark.svg` 和 `{monitor,data,view,charts,tree,fixtures}.mjs`。资源相对于 `index.html`，可放到同源子路径，例如 `/web/monitor/`。用 HTTP(S) 打开页面，以便浏览器加载 ES 模块。

| 用途 | 同源 GET |
| --- | --- |
| 首页任务及最近匹配轮 | `/api/v1/tasks` |
| 旧服务的任务分组 | `/api/v1/runs?group_by=task` |
| 指定任务的全部轮次 | `/api/v1/runs?task_id=…` |
| 展开任务的优化分支 | `/api/v1/tasks/{task_id}/optimization-tree` |
| 原按运行视图 | `/api/v1/runs` |
| 运行与尝试详情 | `/api/v1/runs/{run_id}?attempt_id=…` |
| 尝试增量事件 | `/api/v1/runs/{run_id}/attempts/{attempt_id}/events?after_seq=…&limit=200` |

列表请求使用 v0 筛选、排序、游标和 `limit=50`。任务页沿用服务的顺序、更新时间、真实总轮数和最近匹配轮。按任务名、任务 ID、运行 ID 或模型搜索。仅登记树的任务显示零轮，按运行类型或状态筛选时由服务排除。展开请求不带任务表筛选，独立翻页。任务集合、运行和轮次的页面链接分别使用 `task_cursor`、`cursor` 和 `round_cursor`。

展开有树的任务时，客户端将列表的完整任务标识编码为单个路径段。零轮任务不请求轮次。只有任务集合明确返回 v0 的 `404 route_not_found` 时才回退到旧服务的运行分组。旧服务没有树标记，展开时按任务查询树。没有树或不支持树查询时仍显示原有轮次。

优化分支按来源、任务、版本和树标识隔离。用 `snapshot_cursor` 比较完整快照，不拼接事件页。服务每次读取时重新核实运行与尝试绑定，同一快照也能补上已确认的详情入口。用键盘展开“节点依据”可查看完整标识和分析建议，按回车访问已绑定的尝试，返回时恢复展开状态和焦点。变化量仅将服务给出的比值变化换算为百分比，试跑最佳与分析建议均不代表正式采用。

同源客户端确认首个有效响应的 `data_kind`。后续响应若来源不同会显示错误，重新载入页面才会确认新来源。模拟和回放使用独立客户端、游标和尝试记录。回放、模拟或标记 `acceptance_eligible: false` 的响应均不会作为正式验收。

事件只推进到最后连续序号。若 HTTP 410 的错误体顶层包含有效的 `first_available_seq`、`last_seq`，以新保留范围重建并留下缺口提示。同键冲突保留此前可信值。终止条件是读完封存尾页。

## 复跑检查

```sh
node --test web/monitor/data.test.mjs
CHROME_PATH=/path/to/chromium MONITOR_EVIDENCE=/absolute/evidence \
  node web/monitor/browser.test.mjs
```

浏览器测试使用已有 Playwright，必要时以 `PLAYWRIGHT_MODULE` 指定本机模块路径。测试会启动临时回环服务，包含筛选、分页、URL 恢复、键盘操作、原始值、延迟响应和重连检查。设置 `MONITOR_EVIDENCE` 后会保存实际渲染 PNG。

Hallmark 渲染检查在测试服务运行后执行。若需保留截图，请在仓库外证据目录执行并使用前端目录的绝对路径。

```sh
node /path/to/hallmark/scripts/sloplint.mjs /path/to/repo/web/monitor \
  --scope app --render \
  --url 'http://127.0.0.1:8765/?source=demo' \
  --url 'http://127.0.0.1:8765/?source=demo&run=R5' \
  --url 'http://127.0.0.1:8765/?source=demo&run=R7'
```
