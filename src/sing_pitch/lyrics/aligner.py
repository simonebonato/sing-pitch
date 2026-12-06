"""The CTC model that hears letters in a sung vocal: MMS forced aligner (wav2vec2, 315 M parameters, multilingual,
letters a-z and the apostrophe), run on CPU through transformers. Needs the import extra (torch, transformers); the
model (~1.2 GB) is downloaded on first use into the models folder, like the separator's.

Chosen over Whisper on 9 imported songs (docs/lyrics.md): line starts within 0.5 s of LRCLIB's in 83-100 % of the
lines where the lyrics matched the version, against 29-93 % for Whisper small; ~1/3 of the song's length on a laptop
CPU (Ryzen 5 5500U)."""
from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np

MODEL = "MahmoudAshraf/mms-300m-1130-forced-aligner"
SAMPLE_RATE = 16000
CHUNK_S = 30                 # the model sees the vocal 30 s at a time (memory); letters at a cut are rare and short


class MmsAligner:
    name = "mms-300m-1130-forced-aligner"
    blank = 0

    def __init__(self, models_dir: Path):
        self._cache = Path(models_dir) / "mms-aligner"
        self._model = None
        self._vocab: dict[str, int] | None = None

    def _load(self):
        if self._model is None:
            from transformers import AutoTokenizer, Wav2Vec2ForCTC

            self._model = Wav2Vec2ForCTC.from_pretrained(MODEL, cache_dir=self._cache).eval()
            self._vocab = AutoTokenizer.from_pretrained(MODEL, cache_dir=self._cache).get_vocab()
        return self._model

    @property
    def vocab(self) -> dict[str, int]:
        self._load()
        return self._vocab

    def logp(self, vocals: Path) -> np.ndarray:
        """(frames, letters) log-probabilities, one frame per 20 ms of the vocal."""
        import torch

        model = self._load()
        x = _mono_16k(vocals)
        parts = []
        with torch.inference_mode():
            for i in range(0, len(x), CHUNK_S * SAMPLE_RATE):
                seg = x[i:i + CHUNK_S * SAMPLE_RATE]
                if len(seg) < 400:                 # shorter than the model's receptive field: nothing to hear
                    break
                logits = model(torch.from_numpy(seg)[None]).logits[0]
                parts.append(torch.log_softmax(logits, -1).numpy().astype(np.float32))
        return np.concatenate(parts) if parts else np.zeros((0, len(self.vocab)), np.float32)


def _mono_16k(path: Path) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    g = gcd(SAMPLE_RATE, sr)
    return resample_poly(x, SAMPLE_RATE // g, sr // g).astype(np.float32)
