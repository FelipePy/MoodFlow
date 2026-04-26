from __future__ import annotations

import threading
import time


class ChangeNotifier:
    def __init__(self, enabled: bool = True, min_interval_seconds: float = 0.8) -> None:
        self.enabled = enabled
        self.min_interval_seconds = min_interval_seconds
        self._last_beep_ts = 0.0

    def notify_change(self) -> None:
        if not self.enabled:
            return

        now = time.time()
        if (now - self._last_beep_ts) < self.min_interval_seconds:
            return
        self._last_beep_ts = now

        try:
            import winsound  # type: ignore

            winsound.Beep(880, 180)
            return
        except Exception:
            pass

        try:
            import numpy as np
            import sounddevice as sd

            t = np.linspace(0, 0.18, int(44100 * 0.18), endpoint=False)
            tone = (0.20 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)

            def _play() -> None:
                try:
                    sd.play(tone, 44100)
                    sd.wait()
                except Exception:
                    print("\a", end="", flush=True)

            threading.Thread(target=_play, daemon=True).start()
            return
        except Exception:
            pass

        print("\a", end="", flush=True)
