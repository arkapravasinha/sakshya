"""Live training dashboard. Reads checkpoints/*/progress.jsonl; can resume a stopped run.

uv run python -m eval.dashboard            # http://localhost:8765
"""

import argparse
import json
import os
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path("checkpoints")


def _records(run: Path) -> list[dict]:
    f = run / "progress.jsonl"
    out = []
    for line in f.read_text().splitlines() if f.exists() else []:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # a line being written right now
            pass
    return out


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def run_summary(run: Path) -> dict:
    recs = _records(run)
    starts = [r for r in recs if r["kind"] == "start"]
    last_start = starts[-1] if starts else {}
    after = recs[recs.index(last_start) + 1:] if starts else recs
    if any(r["kind"] == "done" for r in after):
        status = "finished"
    elif _alive(last_start.get("pid")) and not any(r["kind"] == "stopped" for r in after):
        status = "running"
    else:
        status = "stopped"
    train = [r for r in recs if r["kind"] == "train"]
    val = [r for r in recs if r["kind"] == "val"]
    total = last_start.get("total_steps") or (train[-1].get("total_steps") if train else None)
    step = max([r.get("step", 0) for r in recs] or [0])
    recent = train[-10:]
    sps = None
    if len(recent) >= 2 and recent[-1]["step"] > recent[0]["step"]:
        sps = (recent[-1]["elapsed"] - recent[0]["elapsed"]) / (recent[-1]["step"] - recent[0]["step"])
    elif len(train) == 1 and train[0]["step"] > last_start.get("step", 0):
        sps = (train[0]["elapsed"]) / (train[0]["step"])
    eta = round(sps * (total - step)) if sps and total and status == "running" else None
    return {
        "name": run.name, "status": status, "step": step, "total_steps": total,
        "pct": round(100 * step / total, 2) if total else None,
        "sec_per_step": round(sps, 3) if sps else None, "eta_s": eta,
        "last_loss": train[-1]["loss"] if train else None,
        "best_val": min((r["val"] for r in val), default=None),
        "elapsed_s": train[-1]["elapsed"] if train else 0,
        "resumes": sum(r["kind"] == "resume" for r in recs),
        "started": starts[0]["time"] if starts else None, "updated": recs[-1]["time"] if recs else None,
        "train": [[r["step"], r["loss"]] for r in train], "val": [[r["step"], r["val"]] for r in val],
        "config": last_start.get("config", {}),
    }


def resume_command(run: Path) -> tuple[list[str], str]:
    start = [r for r in _records(run) if r["kind"] == "start"][-1]
    argv = start["argv"]
    module = "er.train.run" if argv and argv[0].endswith("run.py") else None
    cmd = ["uv", "run", "python"] + (["-m", module] + argv[1:] if module else argv)
    return cmd, start.get("cwd", os.getcwd())


def resume(run: Path) -> dict:
    s = run_summary(run)
    if s["status"] == "running":
        return {"ok": False, "error": "already running"}
    if s["status"] == "finished":
        return {"ok": False, "error": "already finished"}
    cmd, cwd = resume_command(run)
    log = open(Path(cwd) / run.parent / f"{run.name}.log", "a")
    subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return {"ok": True, "cmd": " ".join(cmd)}


def runs() -> list[dict]:
    return [run_summary(d) for d in sorted(ROOT.glob("*")) if (d / "progress.jsonl").exists()]


class Handler(BaseHTTPRequestHandler):
    def _send(self, body: bytes, ctype: str, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/runs"):
            return self._send(json.dumps(runs()).encode(), "application/json")
        if self.path in ("/", "/index.html"):
            return self._send((Path(__file__).parent / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
        self._send(b"not found", "text/plain", 404)

    def do_POST(self):
        if self.path.startswith("/api/resume/"):
            name = self.path.rsplit("/", 1)[-1]
            run = ROOT / name
            if "/" in name or name.startswith(".") or not (run / "progress.jsonl").exists():
                return self._send(b'{"ok":false,"error":"unknown run"}', "application/json", 404)
            return self._send(json.dumps(resume(run)).encode(), "application/json")
        self._send(b"not found", "text/plain", 404)

    def log_message(self, *a):
        pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    print(f"dashboard on http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
