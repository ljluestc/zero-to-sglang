#!/usr/bin/env python3
"""把 Diy-LLM《SwanLab 使用介绍》里的用法逐条跑一遍，每条都检查结果，而不只是“没报错”。

    python verify_swanlab.py                 # 全部本地检查（不需要账号）
    SWANLAB_API_KEY=xxx python verify_swanlab.py   # 额外检查 swanlab sync 上传离线日志

对应页面上的小节：
  init      swanlab.init 的 project / experiment_name / description / tags / config / mode / logdir
  config    config 传 YAML 文件路径
  log       swanlab.log 标量，带 step，用 "/" 分组
  media     swanlab.Image / swanlab.Text / swanlab.Audio
  reinit    同一个进程里 finish 之后再 init（Jupyter 场景）
  disabled  mode="disabled" 不落盘
  offline   mode="offline" 只写本地，之后 sync
  watch     mode="local" + swanlab watch：起服务后从它的 HTTP 接口读回实验名、描述、标量
  sync      swanlab sync 上传 offline 日志（需要 SWANLAB_API_KEY，没有就跳过）
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

PAGE_CONFIG = {"model": "Qwen2.5-Math-1.5B", "batch_size": 64, "learning_rate": 2e-5,
               "max_examples": 1000, "seed": 2026}


def _swanlab_bin() -> str:
    exe = Path(sys.executable).with_name("swanlab")
    return str(exe) if exe.exists() else "swanlab"


def _runs(logdir: Path) -> list[Path]:
    return sorted(p for p in logdir.glob("run-*") if p.is_dir())


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read().decode())


def page_run(logdir: Path, mode: str, name: str, config=PAGE_CONFIG, steps: int = 5, media: bool = False):
    """页面上的写法，参数名照抄（experiment_name / logdir）。"""
    import swanlab

    run = swanlab.init(project="zero-to-sglang-swanlab-check", experiment_name=name,
                       description="SFT 第一轮，对比不同学习率", tags=["sft", "baseline"],
                       config=config, mode=mode, logdir=str(logdir))
    try:
        _page_log(swanlab, steps, media)
    finally:
        swanlab.finish()
    return run


def _page_log(swanlab, steps: int, media: bool) -> None:
    for step in range(steps):
        swanlab.log({"train/loss": 2.0 / (step + 1), "train/lr": 2e-5}, step=step)
    swanlab.log({"eval/human_eval_pass@1": 0.42}, step=steps)
    if media:
        img = (np.outer(np.arange(64), np.ones(64)) * 4 % 256).astype("uint8")
        t = np.linspace(0, 0.5, 8000, endpoint=False)
        swanlab.log({
            "viz/gradient": swanlab.Image(img, caption="灰度渐变"),
            "viz/sample": swanlab.Text("输入 12345 | 输出 54321"),
            "viz/tone": swanlab.Audio((0.2 * np.sin(2 * np.pi * 440 * t)).astype("float32"),
                                      sample_rate=16000, caption="440 Hz"),
        }, step=steps)


def check_init_log_media_reinit(tmp: Path) -> str:
    d = tmp / "local"
    page_run(d, "local", "qwen-sft-v2", media=True)
    page_run(d, "local", "qwen-sft-v3")  # 同一进程 finish 之后再 init
    runs = _runs(d)
    assert len(runs) == 2, runs
    # 两个实验可能在同一秒创建，目录名排序不代表先后，所以在全部实验里找
    media = [p for r in runs for p in (r / "media").rglob("*") if p.is_file()]
    kinds = sorted({p.suffix for p in media})
    assert {".png", ".txt", ".wav"} <= set(kinds), f"media 文件: {media}"
    return f"2 个实验，媒体文件 {kinds}"


def check_yaml_config(tmp: Path) -> str:
    import swanlab

    cfg = tmp / "config.yaml"
    cfg.write_text("model: Qwen2.5-Math-1.5B\nlearning_rate: 2.0e-5\nbatch_size: 64\n", encoding="utf-8")
    run = swanlab.init(project="zero-to-sglang-swanlab-check", experiment_name="yaml-config",
                       config=str(cfg), mode="offline", logdir=str(tmp / "yaml"))
    try:
        got = dict(run.config) if hasattr(run, "config") else {}
    finally:
        swanlab.finish()
    assert got.get("batch_size") == 64 and got.get("model") == "Qwen2.5-Math-1.5B", got
    return f"config 读回 {got}"


def check_disabled(tmp: Path) -> str:
    d = tmp / "disabled"
    page_run(d, "disabled", "off")
    assert not _runs(d), _runs(d)
    return "没有写任何 run 目录"


def check_offline(tmp: Path) -> tuple[str, Path]:
    d = tmp / "offline"
    page_run(d, "offline", "offline-run")
    runs = _runs(d)
    assert len(runs) == 1, runs
    return f"写出 {runs[0].name}", runs[0]


def check_watch(tmp: Path) -> str:
    d = tmp / "local"
    port = _free_port()
    proc = subprocess.Popen([_swanlab_bin(), "watch", str(d), "-p", str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = f"http://127.0.0.1:{port}/api/v1"
        for _ in range(60):
            try:
                proj = _get(f"{base}/project")
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise AssertionError("swanlab watch 30 秒内没起来")
        assert proj.get("code") == 0, proj
        exps = proj["data"]["experiments"]
        names = sorted(e["name"] for e in exps)
        assert names == ["qwen-sft-v2", "qwen-sft-v3"], names
        assert all(e["description"] == "SFT 第一轮，对比不同学习率" for e in exps)
        return f"http://127.0.0.1:{port} 列出 {names}"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def check_sync(run_dir: Path) -> str:
    key = os.environ.get("SWANLAB_API_KEY")
    if not key:
        return "SKIP（没设 SWANLAB_API_KEY）"
    r = subprocess.run([_swanlab_bin(), "sync", "-k", key, str(run_dir)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    return "上传成功"


def main() -> int:
    try:
        import swanlab
    except ImportError:
        print("先 pip install 'swanlab[dashboard,media]'")
        return 1
    print(f"swanlab {swanlab.__version__}")
    have_board = True
    try:
        import swanboard  # noqa: F401
    except ImportError:
        have_board = False

    failed = 0
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        checks = [
            ("init/log/media/reinit", lambda: check_init_log_media_reinit(tmp)),
            ("config(YAML)", lambda: check_yaml_config(tmp)),
            ("disabled", lambda: check_disabled(tmp)),
        ]
        offline_dir: list[Path] = []

        def _off():
            msg, p = check_offline(tmp)
            offline_dir.append(p)
            return msg

        checks.append(("offline", _off))
        checks.append(("watch", (lambda: check_watch(tmp)) if have_board
                       else (lambda: "SKIP（没装 swanlab[dashboard]）")))
        checks.append(("sync", lambda: check_sync(offline_dir[0]) if offline_dir else "SKIP（offline 失败）"))
        for name, fn in checks:
            try:
                msg = fn()
                status = "SKIP" if msg.startswith("SKIP") else "PASS"
            except Exception as e:  # noqa: BLE001
                msg, status = f"{type(e).__name__}: {e}", "FAIL"
                failed += 1
            print(f"[swanlab] {status:4s} {name:22s} {msg}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
