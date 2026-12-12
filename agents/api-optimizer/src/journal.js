import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readFileSync, renameSync,
  rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { randomUUID } from "node:crypto";
import { Fault, requireThat } from "./policy.js";

function atomic(dir, file, text) {
  const tmp = join(dir, "." + file + "." + randomUUID());
  const fd = openSync(tmp, "wx", 0o600);
  try {
    writeFileSync(fd, text);
    fsyncSync(fd);
  } finally {
    closeSync(fd);
  }
  renameSync(tmp, join(dir, file));
  const dirFd = openSync(dir, "r");
  try { fsyncSync(dirFd); } finally { closeSync(dirFd); }
}

export function report(state) {
  const { privateState, ...output } = state;
  return structuredClone(output);
}

function workLog(state) {
  const lines = ["# API 优化记录", "", "外部终审及真实流程验证均待验。", "",
    "原始计时证据 " + (state.original?.bench?.evidence_id ?? "待测"), ""];
  for (const round of state.rounds) {
    lines.push("## 第 " + round.number + " 轮", "",
      "剖析版本 " + round.start.revision_id, "",
      "~~~json", JSON.stringify(round, null, 2), "~~~", "");
  }
  return lines.join("\n");
}

// Keep the OS-released SQLite writer lock separate from atomic checkpoints.
// Readers and stop requests do not need to wait for a model or a build.
export class Journal {
  constructor(stateDir, emit = () => {}) {
    this.dir = resolve(stateDir, "api-optimizer");
    this.file = join(this.dir, "checkpoint.json");
    this.stopFile = join(this.dir, "stop");
    this.emit = emit;
  }

  lock() {
    mkdirSync(this.dir, { recursive: true, mode: 0o700 });
    this.lockDb = new DatabaseSync(join(this.dir, "owner.sqlite"));
    try {
      this.lockDb.exec("BEGIN IMMEDIATE");
    } catch {
      this.lockDb.close();
      throw new Fault("busy");
    }
  }
  unlock() { this.lockDb.close(); }

  read() {
    return existsSync(this.file) ? JSON.parse(readFileSync(this.file, "utf8")) : null;
  }

  status() {
    const state = this.read();
    requireThat(state, "not_found");
    return report(state);
  }

  stop() {
    const status = this.status();
    if (status.status === "running") atomic(this.dir, "stop", "stop\n");
    return { status: status.status, stop_requested: this.stopping() };
  }
  stopping() { return existsSync(this.stopFile); }
  resetStop() { rmSync(this.stopFile, { force: true }); }

  save(state) {
    state.updated_at = Date.now();
    atomic(this.dir, "checkpoint.json", JSON.stringify(state) + "\n");
    if (state.status !== "running" || ["round", "rollback"].includes(state.phase)) this.publish(state);
    try {
      this.emit({ status: state.status, phase: state.phase, round: state.rounds.length,
        request_id: state.pending?.request_id, reason: state.reason });
    } catch { /* A disconnected event sink must not roll back a saved receipt. */ }
  }

  publish(state) {
    atomic(this.dir, "WORK_LOG.md", workLog(state));
    atomic(this.dir, "FINAL.json", JSON.stringify(report(state), null, 2) + "\n");
  }
}
