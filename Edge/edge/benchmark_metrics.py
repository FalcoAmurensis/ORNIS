"""Small, bounded Linux sampler for Jetson qualification and Edge benchmarks."""
import csv
import shutil
import subprocess
import threading
import time
from pathlib import Path


def memory_snapshot(proc=Path("/proc")):
    """Keep shared system memory, swap, process RSS and child processes distinct."""
    result = {}
    for name, keys in (("meminfo", ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")),
                       ("self/status", ("VmRSS", "VmHWM"))):
        try:
            lines = (proc / name).read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            key, _, value = line.partition(":")
            parts = value.split()
            if key in keys and len(parts) == 2 and parts[1] == "kB" and parts[0].isdigit():
                result[key] = int(parts[0])
    swap = None
    if "SwapTotal" in result and "SwapFree" in result:
        swap = result["SwapTotal"] - result["SwapFree"]
    return {"total_kib": result.get("MemTotal"), "available_kib": result.get("MemAvailable"),
            "swap_used_kib": swap, "rss_kib": result.get("VmRSS"), "hwm_kib": result.get("VmHWM")}


class ResourceMonitor:
    """Stream raw samples to disk when requested. Retain only phase extrema."""

    def __init__(self, output=None, interval=.2):
        self.output, self.interval = output, interval
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._phase = "startup"
        self._writer = self._file = self._tegra = self._log = None
        self._worker = threading.Thread(target=self._poll, daemon=True)
        self.report = {"interval_s": interval, "phases": {}, "tegrastats": None}

    def __enter__(self):
        self._start = time.monotonic()
        if self.output:
            self._file = (self.output / "memory.csv").open("x", newline="", encoding="utf-8")
            tool = shutil.which("tegrastats")
            if tool:
                self._log = (self.output / "tegrastats.log").open("xb")
                try:
                    self._tegra = subprocess.Popen([tool, "--interval", "1000"], stdout=self._log,
                                                   stderr=subprocess.STDOUT)
                except OSError as exc:
                    self.report["tegrastats_error"] = str(exc)
        self._sample()
        self._worker.start()
        return self

    def _poll(self):
        while not self._stop.wait(self.interval):
            with self._lock:
                self._sample()

    def phase(self, name):
        with self._lock:
            self._sample()
            self._phase = name
            self._sample()

    def _sample(self):
        point = memory_snapshot()
        elapsed = round(time.monotonic() - self._start, 4)
        if self._file:
            row = {"elapsed_s": elapsed, "phase": self._phase, **point}
            if self._writer is None:
                self._writer = csv.DictWriter(self._file, fieldnames=list(row))
                self._writer.writeheader()
            self._writer.writerow(row)
            self._file.flush()  # Preserve the last observation even on an OOM kill.
        self.report.setdefault("before", point)
        self.report["after"] = point
        for key in ("all", self._phase):
            stats = self.report["phases"].setdefault(key, {"samples": 0, "start_s": elapsed})
            stats["samples"] += 1
            stats["end_s"] = elapsed
            for field, fn in (("available_kib", min), ("rss_kib", max), ("swap_used_kib", max)):
                value = point[field]
                if value is not None:
                    metric = fn.__name__ + "_" + field
                    stats[metric] = fn(value, stats.get(metric, value))
            if point["swap_used_kib"] is not None:
                initial = stats.setdefault("start_swap_used_kib", point["swap_used_kib"])
                stats["peak_swap_growth_kib"] = stats["max_swap_used_kib"] - initial
                stats["swap_delta_kib"] = point["swap_used_kib"] - initial

    def __exit__(self, *_):
        self._stop.set()
        self._worker.join()
        try:
            self._sample()
        finally:
            if self._file:
                self._file.close()
            if self._tegra is not None:
                if self._tegra.poll() is None:
                    self._tegra.terminate()
                    try:
                        self._tegra.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self._tegra.kill()
                        self._tegra.wait()
                else:
                    self.report["tegrastats_error"] = f"early exit {self._tegra.returncode}"
                self.report["tegrastats"] = "tegrastats.log"
            if self._log:
                self._log.close()
