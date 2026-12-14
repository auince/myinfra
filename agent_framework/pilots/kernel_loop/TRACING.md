# 私有 API 轨迹

适用于 MyInfra 的 Python Responses 传输器，包括总控和优化者。控制器保留本地请求正文和完成的可见答复。输入可能包含源码，输出可能包含补丁。仅在受信主机启用，禁止把私有目录挂载到试验沙箱、加入 Git 或上传到 PR。

## 启用并核对

在已有的私有 Astra 配置目录设置一次标记。运行前使用与配置文件相同的账号。

```sh
umask 077
printf '%s\n' private-v1 > "$PRIVATE_CONFIG/api-trace.enabled"
chmod 600 "$PRIVATE_CONFIG/api-trace.enabled"
M=agent_framework.pilots.kernel_loop
VAULT="$HOME/.local/state/myinfra/api-traces"
```

在 [总控命令](OPERATIONS.md)中加 `--trace-archive "$VAULT"`，结束时只归档该树，即便主总控以 `director_failed` 结束。缺标记时此参数会在发请求前报错。原始记录按调用在本地即时写入。进程异常中断后仍可离线增量归档。要停用详细跟踪，先等在途请求结束，移除该标记和归档参数。已有记录保留。

```sh
python -B -m "$M.trace_archive" --output "$VAULT" "$PRIVATE_RUNS"
python -B -m "$M.trace_report" "$VAULT" --run C91
python -B -m "$M.trace_report" "$VAULT"
```

归档源使用运行目录的父目录，支持多个互不重名的来源。使用真实路径，归档目录和源目录互不包含。目录权限为 0700，文件权限为 0600。归档只读白名单回执，拒绝软链接和同名不同内容的覆盖。事件流允许按已存前缀增长。重复执行时按路径和摘要去重，索引取同一路径的最后一条，不能按行数计算调用次数。

| 位置 | 可用于回答的问题 |
| --- | --- |
| `requests/<来源>/<运行>/<请求>/role.json`、`memory.json` | 哪个角色、哪个技能版本和哪份历史参与了这次调用 |
| `request.json`、`api-trace/input.json` | 请求摘要、模型、服务档位、指令、实际输入各是什么 |
| `api-trace/events.jsonl` | 收到响应头、首个事件、首个文字增量和终态的先后顺序。每个事件带单调相对时间，流中记录类别与长度 |
| `proposal.json` 或 `transport.json` | 返回的完整可见答复或安全错误分类。失败的部分输出不作为可执行补丁 |
| `api-trace/summary.json` | 起止时间、HTTP 状态、事件摘要、服务报告的 token 用量。缺少用量不补零 |
| `index.jsonl` | 关联总控批次、优化节点、起止事件和节点结果。文件摘要用于识别记录漂移 |

不记录 API 密钥、鉴权头、隐藏推理、任意错误正文或未完成的增量原文。服务返回的推理 token 数量属于计数。历史只有回执的请求标为 `legacy`，进行中和缺少终态的请求单列。失败费用未确认，不能用 token 数推断实际账单。汇总工具复核归档摘要，列出损坏记录并将其从时延、错误率和用量统计中排除。
