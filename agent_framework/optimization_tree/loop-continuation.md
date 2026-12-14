# continuous-v1 兼容增量 · 同一领取多次模型传输

仅影响同一领取中确实发生多次模型传输的情形。原单次调用、五工具、权限、claim、event 和版本号不变。适用于 planning 和 analysis。

- 首次非空领取已经原子预留第 1 次模型请求，无须额外调用。模型调用 source_read / source_list 后，API 仅在确知上次模型已返回且即将再次发送时，先调用 tree_claim_analysis({"request_id":"reserve2","continue_id":"planning.1","call_index":2})。continue_id 为原 planning_id 或 analysis_id，call_index 从 2 连续递增、至多 2^53-1。请求号沿用原幂等策略，API 持久记录与下一次模型 request_id 的对应关系。禁止把此调用提供给模型。来源不确定不能预约下一次。
- 返回 data 含 version、task_id、tree_id、claim:null 和 continuation={continue_id,call_index,granted,expires_at}。expires_at 为原有效期。仅 granted=true 且复核权限、树运行中、租约有效才允许本次传输。原子核销上一请求并预留下一请求，不重新领取、延长租约或更换父版、原始摘要和上下文。后续模型请求应读取实时余额。无空余额时 granted=false，原领取已核销并关闭，不得再发送或提交，请刷新状态。过期、错位、跨领取为 stale_lease，停树 stopped。重放同一有效请求不重复计费。客户端自身保留已发送意图，不能把重放当成新传输。
- 当有第二次及以后传输时，最终 tree_propose 或 tree_submit_analysis 额外传 call_index（整数，等于最后一次 granted=true 的序号），正常提交及空回应、可归因错误均同。单次传输不传该字段，默认 1。旧序号拒绝 stale_lease。摘要仍为首领摘要，不随传输计数变化。tree.unresolved() 在持续模式的模型领取额外含 call_index，只有最后一次预留需要对账，先前已核销。宿主确认最后一次未发出才可退款。原父版和读取版本一致性由 API 与源码宿主双重校验。
