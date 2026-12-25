import threading
import time


class RateLimiter:
    """Fixed one-minute windows, counted per client and route in this process."""

    def __init__(self) -> None:
        self._window = 0
        self._counts: dict[tuple[str, str], int] = {}
        self._lock = threading.Lock()

    def allow(self, ip: str, route: str, per_minute: int) -> bool:
        window = int(time.time()) // 60
        with self._lock:
            if window != self._window:
                # Dropping old windows also keeps memory bounded.
                self._window, self._counts = window, {}
            key = (ip, route)
            count = self._counts.get(key, 0)
            if count >= per_minute:
                return False
            self._counts[key] = count + 1
            return True
