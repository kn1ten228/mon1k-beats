"""Семплы из папки samples/ (CC0): загрузка, ресемплинг, сдвиг высоты.

Структура:
  samples/kick/*.wav, snare, clap, hat, openhat, perc — барабаны (однократные удары)
  samples/piano/A2.wav, C3.wav, ... — семплы нот (имя файла = нота)
  samples/guitar/C3.wav, ...
  samples/steel/C3.wav, ... — стальная гитара (альтернатива для пианино/гитары)
  samples/bass/A1.wav, ...
  samples/basspick/A1.wav, ... — бас медиатором (альтернатива для баса)
"""
from __future__ import annotations

import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 44100
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

_NOTE_NAMES = {
    "C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5,
    "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11,
}


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    if sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def _resample(x: np.ndarray, src_sr: int, pitch_semitones: float = 0.0) -> np.ndarray:
    """Приводит к 44100 Гц и сдвигает высоту (изменением скорости воспроизведения)."""
    rate = (src_sr / SR) * (2.0 ** (pitch_semitones / 12.0))
    if abs(rate - 1.0) < 1e-4:
        return x.astype(np.float32)
    n_out = max(1, int(round(len(x) / rate)))
    idx = np.linspace(0.0, len(x) - 1, n_out)
    return np.interp(idx, np.arange(len(x), dtype=np.float64), x).astype(np.float32)


def _normalize(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    if m > 1e-6:
        x = x * (peak / m)
    return x.astype(np.float32)


@lru_cache(maxsize=None)
def load_category(category: str) -> tuple[np.ndarray, ...]:
    """Все однократные семплы категории (kick, snare, clap, hat, openhat, perc)."""
    folder = SAMPLES_DIR / category
    if not folder.is_dir():
        return ()
    out: list[np.ndarray] = []
    for p in sorted(folder.glob("*.wav")):
        try:
            x, sr = _read_wav(p)
            if len(x) < 32:
                continue
            out.append(_normalize(_resample(x, sr)))
        except Exception:
            continue
    return tuple(out)


def _parse_note(stem: str) -> int | None:
    """«C4» → 60, «A2» → 45, «As3» / «A#3» → 58."""
    s = stem.strip()
    if len(s) < 2:
        return None
    name = s[:-1].replace("s", "#")
    pc = _NOTE_NAMES.get(name)
    if pc is None:
        return None
    try:
        octave = int(s[-1])
    except ValueError:
        return None
    return (octave + 1) * 12 + pc


@lru_cache(maxsize=None)
def _instrument_notes(kind: str) -> tuple[tuple[int, np.ndarray], ...]:
    folder = SAMPLES_DIR / kind
    if not folder.is_dir():
        return ()
    out: list[tuple[int, np.ndarray]] = []
    for p in sorted(folder.glob("*.wav")):
        midi = _parse_note(p.stem)
        if midi is None:
            continue
        try:
            x, sr = _read_wav(p)
            if len(x) < 64:
                continue
            out.append((midi, _normalize(_resample(x, sr))))
        except Exception:
            continue
    return tuple(out)


def has_instrument(kind: str) -> bool:
    return bool(_instrument_notes(kind))


# Чем можно заменить «семпл» мелодической партии (кнопка «Заменить семпл»):
# наборы-([[папки в samples/]]), между которыми циклит замена.
INSTRUMENT_ALTS: dict[str, tuple[str, ...]] = {
    "piano": ("piano", "steel", "guitar"),
    "guitar": ("guitar", "steel", "piano"),
    "bass": ("bass", "basspick"),
}


def alt_sets(key: str) -> tuple[str, ...]:
    """Доступные наборы семплов для мелодической дорожки."""
    alts = tuple(k for k in INSTRUMENT_ALTS.get(key, ()) if _instrument_notes(k))
    if alts:
        return alts
    return (key,) if _instrument_notes(key) else ()


def alt_set(key: str, index: int) -> str:
    """Имя папки-набора по номеру варианта (для замены семпла)."""
    alts = alt_sets(key)
    if not alts:
        return key
    return alts[index % len(alts)]


@lru_cache(maxsize=None)
def load_named(category: str) -> tuple[tuple[str, np.ndarray], ...]:
    """(имя файла без расширения, семпл) — когда важно, какой именно файл."""
    folder = SAMPLES_DIR / category
    if not folder.is_dir():
        return ()
    out: list[tuple[str, np.ndarray]] = []
    for p in sorted(folder.glob("*.wav")):
        try:
            x, sr = _read_wav(p)
            if len(x) < 32:
                continue
            out.append((p.stem, _normalize(_resample(x, sr))))
        except Exception:
            continue
    return tuple(out)


def perc_choices() -> tuple[tuple[str, np.ndarray], ...]:
    """Перкуссия для случайных ударов — без crash (он длинный и громкий)."""
    return tuple(it for it in load_named("perc") if "crash" not in it[0])


def swap_count(key: str) -> int:
    """Сколько вариантов семпла есть у дорожки (для кнопки «Заменить семпл»)."""
    if key in INSTRUMENT_ALTS:
        return max(1, len(alt_sets(key)))
    if key == "perc":
        return max(1, len(perc_choices()))
    return max(1, len(load_category(key)))


def note(kind: str, midi: float, dur_s: float | None = None) -> np.ndarray | None:
    """Семпл ноты kind ('piano', 'guitar', 'bass') для заданной MIDI-ноты.

    Берёт ближайший по высоте семпл и сдвигает его. Если семплов нет — None.
    """
    notes = _instrument_notes(kind)
    if not notes:
        return None
    target = int(round(midi))
    base_midi, base = min(notes, key=lambda it: abs(it[0] - target))
    shift = target - base_midi
    x = _resample(base, SR, float(shift)) if shift else base
    if dur_s is not None:
        n = max(1, int(dur_s * SR))
        if len(x) > n:
            x = x[:n].copy()
            fade = min(len(x), int(0.05 * SR))
            if fade > 0:
                x[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return x
