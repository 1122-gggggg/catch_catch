"""零依賴街機合成音效引擎 (純 numpy + wave + Windows winsound 非同步播放).

自動在暫存目錄合成柔和的復古街機音效 WAV，免額外音訊套件、不阻塞主迴圈：
- coin   : 投幣／開始新局叮噹聲
- drop   : 下爪啟動提示音
- grab   : 電磁鐵收爪喀噠音
- midair : 二收（空中收爪）清脆雙音
- stage2 : 切換二段弱爪低音提示
- pity   : 保夾啟動上升號角
- win    : 出貨慶祝勝利樂句！
- miss   : 未出貨輕微嘆息音
"""
from __future__ import annotations

import os
import tempfile
import wave
from typing import Dict, List, Tuple

import numpy as np

try:
    import winsound
except Exception:
    winsound = None


SR = 22050


def _synth_notes(notes: List[Tuple[float, float, float]], gain: float = 0.28) -> np.ndarray:
    """將 [(freq_hz, duration_s, gap_s), ...] 合成帶柔和泛音與淡出的 PCM 波形."""
    chunks: List[np.ndarray] = []
    for freq, dur, gap in notes:
        n = max(1, int(SR * dur))
        t = np.linspace(0.0, dur, n, endpoint=False)
        if freq <= 0.0:
            sig = np.zeros(n, dtype=np.float32)
        else:
            # 基頻 + 2/3 泛音 (柔和木琴/街機鐘聲感)
            sig = (
                0.70 * np.sin(2.0 * np.pi * freq * t)
                + 0.22 * np.sin(2.0 * np.pi * (freq * 2.0) * t)
                + 0.08 * np.sin(2.0 * np.pi * (freq * 3.0) * t)
            )
            attack = np.minimum(1.0, t / 0.008)
            decay = np.exp(-t * (4.2 / max(0.05, dur)))
            sig = sig * attack * decay
        chunks.append((sig * gain).astype(np.float32))
        if gap > 0:
            chunks.append(np.zeros(int(SR * gap), dtype=np.float32))
    if not chunks:
        return np.zeros(1, dtype=np.int16)
    arr = np.clip(np.concatenate(chunks), -1.0, 1.0)
    return (arr * 32767.0).astype(np.int16)


def _write_wav(path: str, pcm: np.ndarray) -> None:
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


class SoundEngine:
    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled) and (winsound is not None)
        self._files: Dict[str, str] = {}
        if winsound is not None:
            try:
                self._prepare_all()
            except Exception:
                self.enabled = False

    def _prepare_all(self) -> None:
        out_dir = os.path.join(tempfile.gettempdir(), "catch_catch_sfx_v1")
        os.makedirs(out_dir, exist_ok=True)
        recipes: Dict[str, List[Tuple[float, float, float]]] = {
            "coin": [(987.77, 0.07, 0.01), (1318.51, 0.18, 0.0)],
            "drop": [(523.25, 0.06, 0.01), (392.00, 0.09, 0.0)],
            "grab": [(260.0, 0.055, 0.0)],
            "midair": [(880.0, 0.055, 0.015), (1174.66, 0.09, 0.0)],
            "stage2": [(311.13, 0.06, 0.01), (246.94, 0.08, 0.0)],
            "pity": [
                (523.25, 0.07, 0.01),
                (659.25, 0.07, 0.01),
                (783.99, 0.07, 0.01),
                (1046.50, 0.22, 0.0),
            ],
            "win": [
                (523.25, 0.09, 0.015),
                (659.25, 0.09, 0.015),
                (783.99, 0.09, 0.015),
                (1046.50, 0.14, 0.02),
                (783.99, 0.08, 0.015),
                (1046.50, 0.34, 0.0),
            ],
            "miss": [(349.23, 0.11, 0.015), (277.18, 0.18, 0.0)],
        }
        for name, notes in recipes.items():
            p = os.path.join(out_dir, f"{name}.wav")
            if not os.path.exists(p):
                _write_wav(p, _synth_notes(notes))
            self._files[name] = p

    def play(self, name: str) -> None:
        if not self.enabled or winsound is None:
            return
        path = self._files.get(name)
        if not path or not os.path.exists(path):
            return
        try:
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        except Exception:
            pass
