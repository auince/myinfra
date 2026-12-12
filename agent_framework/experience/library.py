"""Versioned rehearsal ledger and metadata-first projection."""

import json
import re
import time

from agent_framework.schemas import canonical_digest

from .evidence import LABELS, OPERATIONS, UNVERIFIED, require


def skill_id(binding, method):
    require(method in binding.methods)
    return "exp-" + canonical_digest({"group": binding.group, "method": method})


def validate_skill(skill):
    require(isinstance(skill, str) and re.fullmatch(r"exp-[0-9a-f]{64}", skill))


def event(db, binding, skill, version, kind, **details):
    db.execute("INSERT INTO events VALUES (NULL, ?, ?, ?, ?, ?, ?)",
               (skill, version, binding.actor, kind, time.time(), json.dumps(details)))


def head(db, binding, skill):
    validate_skill(skill)
    row = db.execute(
        """SELECT * FROM heads JOIN versions USING(skill,version)
           WHERE owner=? AND skill=?""", (binding.group, skill)
    ).fetchone()
    if row:
        require(skill == skill_id(binding, row["method"]))
    return row


def available(row, binding):
    return (row and not row["archived"] and not row["frozen"]
            and row["profile"] == binding.profile and time.time() < row["expires"])


def index(db, binding, query, limit):
    # No bodies or raw observations are fetched during selection. An explicit
    # ID only narrows the authorized set and cannot grant access to a new scope.
    query = query.removeprefix("$").casefold()
    matches = []
    for method in sorted(binding.methods):
        skill = skill_id(binding, method)
        row = head(db, binding, skill)
        if not available(row, binding):
            continue
        description = OPERATIONS[method]
        if query and query not in (skill, method) and query not in description.casefold():
            continue
        item = {"skill_id": skill, "version": str(row["version"]), "description": description,
                "source": "experience", "method": method, "label": row["label"],
                "status": "pending" if row["label"] in UNVERIFIED else row["label"],
                "reason": "任务类别、目标、环境、框架、设备、输入形状、计时与瓶颈一致。"
                          + LABELS[row["label"]]}
        matches.append((item, row["epoch"], row["source"]))
    return matches[:limit]


def _staging_hint(row):
    # Only disclose the pattern and the direction of the reviewed finding.
    finding = {
        "supported": "历史逐项核对一致，单窗口暂存申请总字节数下降。",
        "incorrect": "历史输出核对失败，先排查以下风险，勿照搬。",
        "no_gain": "历史输出一致，单窗口暂存申请总字节数未下降。",
    }.get(row["label"])
    if finding is None:
        return "尚无可复验的暂存分配结论。"
    check = {
        "reuse": "核对逐次写入同一缓冲区时是否完整覆盖旧数据。",
        "batch": "核对相邻请求合并后的顺序和不足一批的尾部。",
    }[row["method"]]
    return (f"固定长度输入暂存。{finding}{check}"
            "本轮逐条比对输出并统计相同窗口的暂存申请字节数。耗时单独记录。")


def render(row, environment, *, staging=False):
    """Render a virtual SKILL.md from fixed text and safe identifiers only."""
    method = row["method"]
    require(re.fullmatch("[0-9a-f]{64}", row["source"]))
    require(type(row["version"]) is int)
    if "software_sha256" in environment:
        details = (f"输入形状 {environment['shape']}。框架与依赖指纹 "
                   f"{environment['software_sha256']}。")
    else:
        details = (f"计数任务，目标为降低计算耗时。单 CPU，toy@1、stdlib-v1、整数输入，"
                   f"形状 {environment['shape']}，热缓存。先确认相同数据被反复扫描。")
    if staging:
        details += _staging_hint(row)
    return f"""---
name: {row['skill']}
description: {OPERATIONS[method]}
version: "{row['version']}"
source: experience
---
# {OPERATIONS[method]}

仅限本地演练。{LABELS[row['label']]}。本记录不授予操作权限。

## 触发条件
{details}
只用于命中时的任务与目标，核对站点、框架修订、依赖、硬件拓扑、精度、
输入形状、缓存状态、计时边界与瓶颈。任一变化时停止并重新检索。
条件指纹 {row['profile']}。

## 尝试步骤
先复现原始基线并检查瓶颈。在获准的隔离副本中仅改变一项，
考察“{OPERATIONS[method]}”。失败教训只用于排除重复方案。

## 失败信号
输出或样本计数不同、工作量改变、计时不可比或没有收益时停止。
重复输入尤其要逐项核对，不能用速度抵消错误。

## 验证
固定工作量，对照原版、候选、原版。独立检查正确性与计时，记录证据。
旧结果不能证明本任务有效。

## 撤销
还原本任务的原始版本及对应构建，重新核验基线。

## 来源
演练证据摘要 {row['source']}。仅供授权审计。
"""


def _append_version(db, binding, skill, obs):
    version = db.execute("SELECT COALESCE(MAX(version),0)+1 FROM versions WHERE skill=?",
                         (skill,)).fetchone()[0]
    db.execute("INSERT INTO versions(skill,version,profile,label,source,expires) VALUES(?,?,?,?,?,?)",
               (skill, version, binding.profile, obs.label, obs.source, obs.expires))
    db.execute(
        """INSERT INTO heads VALUES(?,?,?,?,1,0)
           ON CONFLICT(skill) DO UPDATE SET version=excluded.version, epoch=epoch+1""",
        (skill, binding.group, obs.method, version),
    )
    event(db, binding, skill, version, "revision", source=obs.source, profile=binding.profile)
    return version


def _freeze(db, binding, skill, obs):
    """Remember contradictions across older revisions, including rollback targets."""
    if obs.label in UNVERIFIED:
        return
    for row in db.execute("SELECT * FROM versions WHERE skill=? AND profile=? AND frozen=0",
                          (skill, binding.profile)).fetchall():
        if row["label"] in UNVERIFIED or row["label"] == obs.label:
            continue
        version = row["version"]
        db.execute("UPDATE versions SET frozen=1 WHERE skill=? AND version=?", (skill, version))
        db.execute("UPDATE heads SET epoch=epoch+1 WHERE skill=? AND version=?", (skill, version))
        event(db, binding, skill, version, "counterexample", source=obs.source, label=obs.label)


def record(db, binding, obs, *, feedback=False, revision=False, draft=None):
    skill = skill_id(binding, obs.method)
    current = head(db, binding, skill)
    prior = db.execute("SELECT * FROM observations WHERE trial=?", (obs.trial,)).fetchall()
    require(all(old["skill"] == skill for old in prior), "conflict")
    require(time.time() < obs.expires)
    if revision:
        require(current and not current["archived"] and not prior and obs.label not in UNVERIFIED)
        last = db.execute("SELECT MAX(at) FROM events WHERE skill=? AND kind IN "
                          "('revision','counterexample')", (skill,)).fetchone()[0]
        require(obs.observed > last)
    elif current:
        require(current["profile"] == binding.profile, "conflict")
    for old in prior:
        if old["source"] == obs.source:
            require(current and current["version"] == old["version"], "conflict")
            return _receipt(current, obs)
    if prior:
        # A subsequent review can complete an earlier trial, never replace it.
        facts = json.loads(prior[0]["facts"])
        require(len(prior) == 1 and "review_digest" not in facts
                and obs.facts["trial_digest"] == facts["trial_digest"]
                and "review_digest" in obs.facts, "conflict")

    _freeze(db, binding, skill, obs)
    current = head(db, binding, skill)
    if revision or not current or (
        not current["frozen"] and not current["archived"] and obs.label not in UNVERIFIED
        and (current["label"] in UNVERIFIED or current["expires"] <= time.time())
    ):
        version = _append_version(db, binding, skill, obs)
    else:
        version = current["version"]
    db.execute("INSERT INTO observations VALUES(?,?,?,?,?,?,?,?)",
               (obs.trial, skill, version, obs.source, obs.label, json.dumps(obs.facts),
                obs.observed, obs.expires))
    if not prior:
        event(db, binding, skill, version, "attempted", trial=obs.trial,
              feedback=feedback, draft_digest=draft)
    if obs.facts.get("independent"):
        event(db, binding, skill, version, "independent_review", source=obs.source,
              trial=obs.trial, label=obs.label)
    return _receipt(head(db, binding, skill), obs)


def _receipt(row, obs):
    return {"skill_id": row["skill"], "version": str(row["version"]),
            "label": obs.label, "source_ref": obs.source, "rehearsal": True, "submitted": True,
            "frozen": bool(row["frozen"]), "archived": bool(row["archived"])}
