#!/usr/bin/env python3
"""Low-rate host and NVML telemetry for a separate normal-performance run."""
import datetime
import json
import os
import sys
import time

import pynvml


def cpu_counters():
    with open("/proc/stat") as handle:
        values = list(map(int, handle.readline().split()[1:]))
    idle = values[3] + values[4]
    return sum(values), idle


def main():
    output = sys.argv[1]
    interval = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    pynvml.nvmlInit()
    handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
    old_total, old_idle = cpu_counters()
    deadline = time.monotonic()
    with open(output, "w", buffering=1) as stream:
        while True:
            now = time.monotonic()
            total, idle = cpu_counters()
            delta_total, delta_idle = total - old_total, idle - old_idle
            cpu_busy_pct = 100.0 * (delta_total - delta_idle) / delta_total if delta_total else None
            old_total, old_idle = total, idle
            gpus = []
            for index, handle in enumerate(handles):
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                gpus.append({
                    "index": index,
                    "graphics_clock_mhz": pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS),
                    "memory_clock_mhz": pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM),
                    "power_w": pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0,
                    "temperature_c": pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU),
                    "gpu_util_pct": util.gpu,
                    "memory_util_pct": util.memory,
                    "memory_used_bytes": memory.used,
                })
            stream.write(json.dumps({
                "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "monotonic_ns": time.monotonic_ns(),
                "cpu_busy_pct": cpu_busy_pct,
                "loadavg": os.getloadavg(),
                "gpus": gpus,
            }) + "\n")
            deadline += interval
            time.sleep(max(0.0, deadline - time.monotonic()))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
