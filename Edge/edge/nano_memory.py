"""Feedback for the Nano's shared RAM. No CUDA import or per-frame history."""
import logging
import time
from pathlib import Path

from .benchmark_metrics import memory_snapshot

LOG = logging.getLogger(__name__)
MIB = 1024 * 1024
NANO_CROP_BUDGET = 8 * MIB
RESERVE_KIB = 128 * 1024
RECOVER_KIB = 192 * 1024


def _cgroup_room(proc, mount):
    """v1 JetPack and v2 containers. Count inactive file cache as reclaimable."""
    try:
        groups = (proc / "self/cgroup").read_text().splitlines()
    except OSError:
        return None
    for group in groups:
        fields = group.split(":", 2)
        if len(fields) != 3:
            continue
        v2 = fields[:2] == ["0", ""]
        if not v2 and "memory" not in fields[1].split(","):
            continue
        root = mount if v2 else mount / "memory"
        relative = Path(fields[2].lstrip("/"))
        if ".." in relative.parts:
            continue
        folder = root / relative
        limit = "memory.max" if v2 else "memory.limit_in_bytes"
        usage = "memory.current" if v2 else "memory.usage_in_bytes"
        if not (folder / limit).is_file():
            folder = root
        try:
            cap = int((folder / limit).read_text())
            if cap <= 0 or cap >= 1 << 60:
                continue
            used = int((folder / usage).read_text())
        except (OSError, ValueError):
            continue
        inactive = 0
        try:
            stats = dict(row.split() for row in (folder / "memory.stat").read_text().splitlines())
            inactive = int(stats.get("total_inactive_file", stats.get("inactive_file", 0)))
        except (OSError, ValueError):
            pass
        return max(0, cap - used + min(max(0, inactive), used)) // 1024
    return None


def headroom(proc=Path("/proc"), mount=Path("/sys/fs/cgroup")):
    info = memory_snapshot(proc)
    system, container = info["available_kib"], _cgroup_room(proc, mount)
    # MemAvailable already reflects the board's shared memory. Summing process
    # RSS and device allocations would count some of the same pages twice.
    info["room_kib"] = min((x for x in (system, container) if x is not None), default=None)
    info["container_room_kib"] = container
    return info


def upload_limit(configured, room, busy):
    if room is not None and room < RESERVE_KIB // 2:
        return 0
    if busy or (room is not None and room < RECOVER_KIB):
        return 1
    return min(configured, 8)


class FrameBudget:
    """Shed optional work before lowering the live inference rate to 1 Hz."""

    def __init__(self, visits):
        self.visits = visits
        self.level = 0
        self.budget = None
        self.next_poll = self.next_log = 0
        self.last_swap = self.healthy_since = None
        self.swap_rises = 0
        self.slow = self.fast = 0
        self.overloaded = False
        self.fps = self.due = None
        self.skipped = self.processed = 0
        self.low = self.high_swap = None

    def _sample(self, now):
        point = headroom()
        room, swap = point["room_kib"], point["swap_used_kib"]
        if swap is not None:
            self.high_swap = max(swap, self.high_swap or 0)
        growing = self.last_swap is not None and swap is not None and swap > self.last_swap
        self.swap_rises = self.swap_rises + 1 if growing else 0
        self.last_swap = swap
        if room is not None:
            self.low = min(room, self.low) if self.low is not None else room
        if (room is not None and room < RESERVE_KIB) or self.swap_rises >= 3:
            self.level, self.healthy_since = 2, None
        elif room is not None and room < RECOVER_KIB:
            self.level, self.healthy_since = max(self.level, 1), None
        elif self.level:
            if growing or room is None:
                self.healthy_since = None
            elif self.healthy_since is None:
                self.healthy_since = now
            elif now - self.healthy_since >= 15:
                self.level = 0
        budget = (NANO_CROP_BUDGET, 2 * MIB, 0)[self.level]
        if budget != self.budget:
            try:
                self.visits.set_image_budget(budget)
                self.budget = budget
            except OSError as exc:
                # A transient spill error must not discard an in-memory visit.
                LOG.warning("Cannot reduce crop memory yet: %s", exc)
                self.budget = None
        self.next_poll = now + 1

    def accept(self, requested, *, now=None):
        now = time.monotonic() if now is None else now
        if now >= self.next_poll:
            self._sample(now)
        fps = min(1, requested) if self.level == 2 or self.overloaded else requested
        if fps != self.fps or now >= self.next_log:
            LOG.info("Nano live target=%g Hz pressure=%d crop_budget=%s min_room_kib=%s "
                     "max_swap_kib=%s processed=%d skipped=%d",
                     fps, self.level, self.budget, self.low, self.high_swap, self.processed, self.skipped)
            self.next_log = now + 60
        if fps != self.fps:
            self.due = None
            self.fps = fps
        if fps >= requested:
            self.due = None
            return True
        # Keep Argus warm, draining the single latest-frame slot. Do not reopen
        # the camera or change the persisted dashboard request during recovery.
        if self.due is not None and now + .1 < self.due:
            self.skipped += 1
            return False
        self.due = (now if self.due is None or now > self.due + .25 else self.due) + 1
        return True

    def completed(self, requested, seconds):
        self.processed += 1
        if requested <= 1:
            self.slow = self.fast = 0
            self.overloaded = False
            return
        self.slow = self.slow + 1 if seconds * requested > 1 else 0
        self.fast = self.fast + 1 if seconds * requested <= .85 else 0
        if self.slow >= 4:
            self.overloaded = True
        elif self.fast >= 15:
            self.overloaded = False
