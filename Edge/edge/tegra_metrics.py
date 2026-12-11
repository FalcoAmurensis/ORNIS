"""Read R32 Tegra GPU load and the BSP's GPU thermal zone during heartbeat."""

import os
from pathlib import Path
import time


def _read(path):
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return ""


def _integer(path):
    try:
        return int(_read(path))
    except ValueError:
        return None


def _cpu_ticks(path):
    lines = _read(path).splitlines()
    fields = lines[0].split() if lines else []
    if len(fields) < 5 or fields[0] != "cpu":
        return None
    try:
        ticks = [int(value) for value in fields[1:9]]
    except ValueError:
        return None
    # Linux includes guest time in user/nice. Count the first eight fields once.
    return sum(ticks), sum(ticks[3:5])


def linux_resource_metrics(proc=Path("/proc")):
    """System CPU and memory for minimal Linux images without psutil."""
    values = {}
    memory = {}
    for row in _read(proc / "meminfo").splitlines():
        fields = row.split()
        if len(fields) == 3 and fields[0] in {"MemTotal:", "MemAvailable:"} and fields[1].isdigit():
            memory[fields[0]] = int(fields[1])
    total, available = memory.get("MemTotal:", 0), memory.get("MemAvailable:")
    if total > 0 and available is not None and 0 <= available <= total:
        values["memory_percent"] = round(100 * (total - available) / total, 1)
    before = _cpu_ticks(proc / "stat")
    if before is not None:
        time.sleep(.05)
        after = _cpu_ticks(proc / "stat")
        if after is not None:
            elapsed, idle = after[0] - before[0], after[1] - before[1]
            if elapsed > 0 and 0 <= idle <= elapsed:
                values["cpu_percent"] = round(100 * (elapsed - idle) / elapsed, 1)
    return values


def tegra_metrics(sysfs=Path("/sys")):
    dt = Path(os.getenv("BIRDCAM_DEVICE_TREE", sysfs / "firmware/devicetree/base"))
    compatible = _read(dt / "compatible").split("\0")
    if "nvidia,tegra210" in compatible:
        gpu_nodes = ("gpu.0", "platform/gpu.0")
    elif "nvidia,tegra186" in compatible:
        gpu_nodes = ("17000000.gp10b", "platform/host1x/17000000.gp10b")
    else:
        return {}

    values = {}
    for node in gpu_nodes:
        load = _integer(sysfs / "devices" / node / "load")
        if load is not None and 0 <= load <= 1000:
            values["gpu_percent"] = load / 10
            break

    for zone in (sysfs / "class/thermal").glob("thermal_zone*"):
        if _read(zone / "type").lower() == "gpu-therm":
            temp = _integer(zone / "temp")
            # Ignore unavailable/off-sensor sentinel values along with malformed readings.
            if temp is not None and -100_000 <= temp <= 200_000:
                values["gpu_thermal_zone_celsius"] = temp / 1000
                break
    return values
