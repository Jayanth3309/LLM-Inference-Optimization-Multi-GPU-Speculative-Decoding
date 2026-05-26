"""
Real-time GPU monitoring using NVML.
Tracks utilization, memory, temperature, and power draw per GPU.
Exposes metrics to Prometheus and logs alerts on threshold breaches.
"""

import asyncio
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

from loguru import logger

try:
    import pynvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False


@dataclass
class GPUSnapshot:
    gpu_id: int
    name: str
    utilization_pct: float
    memory_used_gb: float
    memory_total_gb: float
    memory_utilization_pct: float
    temperature_c: float
    power_draw_w: float
    power_limit_w: float
    timestamp: float


class GPUMonitor:
    """
    Polls NVML for per-GPU metrics at a configurable interval.
    Feeds Prometheus gauges and logs alerts when thresholds are breached.
    """

    UTIL_ALERT_THRESHOLD  = 95.0
    MEM_ALERT_THRESHOLD   = 95.0
    TEMP_ALERT_THRESHOLD  = 80.0

    def __init__(self, config: Dict[str, Any], util_gauge=None, mem_gauge=None):
        self.poll_interval_ms = config["monitoring"]["gpu_poll_interval_ms"]
        self.util_gauge = util_gauge
        self.mem_gauge  = mem_gauge
        self._running   = False
        self._task: Optional[asyncio.Task] = None
        self._snapshots: List[GPUSnapshot] = []
        self._num_gpus  = 0

        if NVML_AVAILABLE:
            pynvml.nvmlInit()
            self._num_gpus = pynvml.nvmlDeviceGetCount()
            logger.info(f"GPU Monitor initialized: {self._num_gpus} GPUs detected")
        else:
            logger.warning("pynvml not available. GPU Monitor running in mock mode.")

    def _read_gpu(self, gpu_id: int) -> GPUSnapshot:
        """Read one GPU's current metrics."""
        if not NVML_AVAILABLE:
            return GPUSnapshot(
                gpu_id=gpu_id, name=f"Mock-GPU-{gpu_id}",
                utilization_pct=float(70 + gpu_id * 5),
                memory_used_gb=float(40 + gpu_id * 2),
                memory_total_gb=80.0,
                memory_utilization_pct=float(50 + gpu_id * 2),
                temperature_c=float(65 + gpu_id),
                power_draw_w=300.0,
                power_limit_w=400.0,
                timestamp=time.time(),
            )

        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
        name   = pynvml.nvmlDeviceGetName(handle)
        util   = pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem    = pynvml.nvmlDeviceGetMemoryInfo(handle)
        temp   = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        try:
            power_draw  = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            power_limit = pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0
        except pynvml.NVMLError:
            power_draw = power_limit = 0.0

        mem_total_gb = mem.total / (1024 ** 3)
        mem_used_gb  = mem.used  / (1024 ** 3)

        return GPUSnapshot(
            gpu_id=gpu_id,
            name=name if isinstance(name, str) else name.decode(),
            utilization_pct=float(util.gpu),
            memory_used_gb=round(mem_used_gb, 2),
            memory_total_gb=round(mem_total_gb, 2),
            memory_utilization_pct=round(mem_used_gb / mem_total_gb * 100, 1),
            temperature_c=float(temp),
            power_draw_w=round(power_draw, 1),
            power_limit_w=round(power_limit, 1),
            timestamp=time.time(),
        )

    def _check_alerts(self, snapshot: GPUSnapshot):
        if snapshot.utilization_pct > self.UTIL_ALERT_THRESHOLD:
            logger.warning(f"GPU {snapshot.gpu_id}: HIGH UTILIZATION {snapshot.utilization_pct:.1f}%")
        if snapshot.memory_utilization_pct > self.MEM_ALERT_THRESHOLD:
            logger.warning(f"GPU {snapshot.gpu_id}: HIGH MEMORY {snapshot.memory_utilization_pct:.1f}%")
        if snapshot.temperature_c > self.TEMP_ALERT_THRESHOLD:
            logger.warning(f"GPU {snapshot.gpu_id}: HIGH TEMP {snapshot.temperature_c:.0f}°C")

    async def _poll_loop(self):
        while self._running:
            snapshots = []
            for gpu_id in range(max(self._num_gpus, 1)):
                snap = self._read_gpu(gpu_id)
                snapshots.append(snap)
                self._check_alerts(snap)

                if self.util_gauge:
                    self.util_gauge.labels(gpu_id=str(gpu_id)).set(snap.utilization_pct)
                if self.mem_gauge:
                    self.mem_gauge.labels(gpu_id=str(gpu_id)).set(snap.memory_used_gb)

            self._snapshots = snapshots
            await asyncio.sleep(self.poll_interval_ms / 1000)

    async def start(self):
        self._running = True
        self._task = asyncio.create_task(self._poll_loop())
        logger.info("GPU Monitor started")

    async def stop(self):
        self._running = False
        if self._task:
            self._task.cancel()
        if NVML_AVAILABLE:
            pynvml.nvmlShutdown()
        logger.info("GPU Monitor stopped")

    def current_snapshots(self) -> List[GPUSnapshot]:
        return self._snapshots

    def summary(self) -> Dict[str, Any]:
        if not self._snapshots:
            return {}
        return {
            f"gpu_{s.gpu_id}": {
                "name":           s.name,
                "utilization_pct": s.utilization_pct,
                "memory_used_gb":  s.memory_used_gb,
                "memory_total_gb": s.memory_total_gb,
                "temperature_c":   s.temperature_c,
                "power_draw_w":    s.power_draw_w,
            }
            for s in self._snapshots
        }
