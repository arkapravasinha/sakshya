import json
import os
import time

from eval.dashboard import resume_command, run_summary


def write(d, recs):
    d.mkdir(parents=True, exist_ok=True)
    (d / "progress.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def test_summary_running_with_eta(tmp_path):
    now = time.time()
    write(tmp_path / "r", [
        {"kind": "start", "time": now - 100, "pid": os.getpid(), "step": 0, "total_steps": 1000,
         "argv": ["-m", "er.train.run", "--model", "race"], "cwd": "/x"},
        {"kind": "train", "time": now - 50, "step": 50, "loss": 2.0, "elapsed": 50, "total_steps": 1000},
        {"kind": "train", "time": now, "step": 100, "loss": 1.5, "elapsed": 100, "total_steps": 1000},
        {"kind": "val", "time": now, "step": 100, "val": 1.4, "best": 1.4}])
    s = run_summary(tmp_path / "r")
    assert s["status"] == "running" and s["step"] == 100 and s["total_steps"] == 1000
    assert s["sec_per_step"] == 1.0 and s["eta_s"] == 900 and s["best_val"] == 1.4
    assert s["train"] == [[50, 2.0], [100, 1.5]] and s["val"] == [[100, 1.4]]


def test_summary_stopped_when_pid_dead_and_done_when_finished(tmp_path):
    write(tmp_path / "s", [{"kind": "start", "time": 0, "pid": 999999, "step": 0, "total_steps": 10}])
    assert run_summary(tmp_path / "s")["status"] == "stopped"
    write(tmp_path / "d", [{"kind": "start", "time": 0, "pid": 999999, "step": 0, "total_steps": 10},
                           {"kind": "done", "time": 1, "step": 10, "best": 0.5}])
    assert run_summary(tmp_path / "d")["status"] == "finished"


def test_sec_per_step_ignores_gap_across_resume(tmp_path):
    write(tmp_path / "r", [
        {"kind": "start", "time": 0, "pid": 999999, "step": 0, "total_steps": 100},
        {"kind": "train", "time": 10, "step": 10, "loss": 1, "elapsed": 10},
        {"kind": "start", "time": 5000, "pid": 999999, "step": 10, "total_steps": 100},
        {"kind": "train", "time": 5020, "step": 20, "loss": 1, "elapsed": 30}])
    assert run_summary(tmp_path / "r")["sec_per_step"] == 2.0


def test_resume_command_reuses_original_argv(tmp_path):
    write(tmp_path / "r", [{"kind": "start", "time": 0, "pid": 1, "step": 0, "total_steps": 1,
                            "argv": ["/a/er/train/run.py", "--model", "baseline", "--out", "checkpoints/baseline"],
                            "cwd": "/proj"}])
    cmd, cwd = resume_command(tmp_path / "r")
    assert cmd[-6:] == ["-m", "er.train.run", "--model", "baseline", "--out", "checkpoints/baseline"]
    assert cwd == "/proj"


def test_sec_per_step_from_single_record(tmp_path):
    write(tmp_path / "r", [{"kind": "start", "time": 0, "pid": os.getpid(), "step": 0, "total_steps": 100},
                           {"kind": "train", "time": 1, "step": 50, "loss": 1, "elapsed": 200}])
    s = run_summary(tmp_path / "r")
    assert s["sec_per_step"] == 4.0 and s["eta_s"] == 200
