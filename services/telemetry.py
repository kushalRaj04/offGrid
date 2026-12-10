from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import psutil

APP_START_TIME = time.time()


def get_system_snapshot(workspace_dir: Path) -> dict[str, Any]:
    """Collect local host, Flask process, and OpenSet llama-server resource metrics."""
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(str(workspace_dir))
    cpu_percent = psutil.cpu_percent(interval=None)
    cpu_count_logical = psutil.cpu_count(logical=True) or 1
    cpu_count_physical = psutil.cpu_count(logical=False) or cpu_count_logical

    proc = psutil.Process(os.getpid())
    proc_mem = proc.memory_info()

    llm_proc_info = None
    for p in psutil.process_iter(["pid", "name", "cmdline", "memory_info"]):
        try:
            name = (p.info.get("name") or "").lower()
            cmdline = " ".join(p.info.get("cmdline") or []).lower()
            if "llama-server" in name or "llama-server" in cmdline:
                mem_rss = p.info["memory_info"].rss if p.info.get("memory_info") else 0
                llm_proc_info = {
                    "pid": p.info["pid"],
                    "rss_mb": round(mem_rss / (1024 * 1024), 1),
                    "cpu_percent": round(p.cpu_percent(interval=None), 1),
                }
                break
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    try:
        load_1, load_5, load_15 = os.getloadavg()
    except OSError:
        load_1 = load_5 = load_15 = 0.0

    return {
        "cpu_percent": round(cpu_percent, 1),
        "cpu_cores_logical": cpu_count_logical,
        "cpu_cores_physical": cpu_count_physical,
        "load_avg": [round(load_1, 2), round(load_5, 2), round(load_15, 2)],
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "ram_percent": round(vm.percent, 1),
        "disk_free_gb": round(disk.free / (1024**3), 1),
        "disk_percent": round(disk.percent, 1),
        "flask_rss_mb": round(proc_mem.rss / (1024 * 1024), 1),
        "llm_process": llm_proc_info,
        "uptime_seconds": int(time.time() - APP_START_TIME),
    }
