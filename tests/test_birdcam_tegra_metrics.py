"""Heartbeat sysfs fixtures exercise R32 readings without a physical board."""

from birdcam.edge.tegra_metrics import linux_resource_metrics, tegra_metrics


def write_node(sysfs, path, value):
    node = sysfs / path
    node.parent.mkdir(parents=True, exist_ok=True)
    node.write_text(value, encoding="ascii")


def test_minimal_linux_heartbeat_reads_cpu_delta_and_available_memory(tmp_path, monkeypatch):
    write_node(tmp_path, "meminfo", "MemTotal: 2000 kB\nMemAvailable: 500 kB\n")
    write_node(tmp_path, "stat", "cpu 1 2 3 4 5 6 7 8 40 0\ncpu0 0\n")
    monkeypatch.setattr("birdcam.edge.tegra_metrics.time.sleep", lambda _: write_node(
        tmp_path, "stat", "cpu 3 2 3 12 5 6 7 8 41 0\n"))
    assert linux_resource_metrics(tmp_path) == {"memory_percent": 75.0, "cpu_percent": 20.0}
    assert linux_resource_metrics(tmp_path / "missing") == {}


def test_nano_load_and_zone_by_type(tmp_path):
    write_node(tmp_path, "firmware/devicetree/base/compatible", "nvidia,p3448\0nvidia,tegra210\0")
    write_node(tmp_path, "devices/gpu.0/load", "360\n")
    write_node(tmp_path, "class/thermal/thermal_zone1/type", "PLL-therm\n")
    write_node(tmp_path, "class/thermal/thermal_zone1/temp", "65000\n")
    write_node(tmp_path, "class/thermal/thermal_zone9/type", "GPU-therm\n")
    write_node(tmp_path, "class/thermal/thermal_zone9/temp", "37875\n")
    assert tegra_metrics(tmp_path) == {"gpu_percent": 36.0, "gpu_thermal_zone_celsius": 37.875}


def test_tx2_idle_off_and_missing_sensors(tmp_path):
    write_node(tmp_path, "firmware/devicetree/base/compatible", "nvidia,tegra186\0")
    write_node(tmp_path, "devices/17000000.gp10b/load", "0")
    write_node(tmp_path, "class/thermal/thermal_zone7/type", "GPU-therm")
    write_node(tmp_path, "class/thermal/thermal_zone7/temp", "-256000")
    assert tegra_metrics(tmp_path) == {"gpu_percent": 0.0}
    write_node(tmp_path, "devices/17000000.gp10b/load", "1001")
    assert tegra_metrics(tmp_path) == {}
    write_node(tmp_path, "devices/platform/host1x/17000000.gp10b/load", "1000")
    write_node(tmp_path, "class/thermal/thermal_zone7/temp", "EAGAIN")
    assert tegra_metrics(tmp_path) == {"gpu_percent": 100.0}
    write_node(tmp_path, "firmware/devicetree/base/compatible", "nvidia,tegra234\0")
    assert tegra_metrics(tmp_path) == {}
