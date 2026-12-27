"""Процедурный генератор битов: текстовое описание → mp3.

Без нейросетей и внешних API: numpy синтезирует звук, ffmpeg кодирует в mp3.
Жанр, темп и настроение определяются по ключевым словам описания.
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import random
import re
import shutil
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SR = 44100


class BeatError(RuntimeError):
    pass


# ---------- Ноты, аккорды, жанры ----------

def _hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


CHORDS: dict[str, tuple[int, ...]] = {
    "min": (0, 3, 7),
    "maj": (0, 4, 7),
    "min7": (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11),
    "dom7": (0, 4, 7, 10),
    "sus4": (0, 5, 7),
}

MINOR_PROG = ((0, "min7"), (8, "maj7"), (3, "maj7"), (10, "maj7"))
MAJOR_PROG = ((0, "maj7"), (9, "min7"), (2, "min7"), (7, "dom7"))

# Несколько вариантов аккордовых последовательностей на каждое настроение —
# чтобы разные описания одного жанра звучали по-разному.
MINOR_PROGS = (
    MINOR_PROG,
    ((0, "min7"), (5, "min7"), (8, "maj7"), (7, "dom7")),
    ((0, "min7"), (10, "maj7"), (8, "maj7"), (10, "maj7")),
    ((0, "min"), (8, "maj"), (10, "maj"), (10, "maj")),
    ((0, "min7"), (3, "maj7"), (8, "maj7"), (7, "min7")),
)
MAJOR_PROGS = (
    MAJOR_PROG,
    ((0, "maj7"), (5, "maj7"), (9, "min7"), (7, "dom7")),
    ((0, "maj7"), (7, "dom7"), (9, "min7"), (9, "min7")),
    ((0, "maj"), (7, "maj"), (9, "min"), (7, "maj")),
    ((0, "maj7"), (2, "min7"), (4, "min7"), (5, "maj7")),
)

# Варианты басовых рисунков (шаги в 16-й сетке такта)
BASS_PATTERNS: dict[str, tuple[tuple[int, ...], ...]] = {
    "sub": ((0, 8), (0, 6, 10), (0, 3, 8, 11), (0, 10)),
    "808": ((0, 6, 10), (0, 3, 7, 10), (0, 7, 10), (0, 5, 10)),
    "house": ((2, 6, 10, 14), (0, 2, 6, 10, 14)),
    "acid": (tuple(range(16)),),
    "walk": ((0, 4, 8, 12),),
    "funk": ((0, 3, 6, 10, 13), (0, 2, 6, 9, 12)),
}

# Варианты мелодических контуров (индексы нот аккорда)
ARP_PATTERNS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 1, 2, 0, 1, 2),
    (0, 2, 1, 2, 0, 1, 2, 1),
    (2, 1, 0, 1, 2, 0, 2, 1),
    (0, 1, 2, 3, 2, 1, 2, 0),
    (0, 0, 2, 1, 2, 0, 1, 2),
    (1, 2, 0, 2, 1, 0, 2, 1),
)


@dataclass(frozen=True)
class Genre:
    title: str
    bpm: int
    swing: float
    kick: tuple
    snare: tuple
    hat: tuple
    open_hat: tuple
    clap: tuple
    bass: str
    chords: str
    melody: str
    vinyl: bool
    prog: tuple
    chord_bars: int


GENRES: dict[str, Genre] = {
    "lofi": Genre(
        "лоу-фай", 84, 0.18,
        kick=((0, 8, 14), (0, 8)), snare=(4, 12),
        hat=(0, 2, 4, 6, 8, 10, 12, 14), open_hat=(), clap=(),
        bass="sub", chords="keys", melody="pluck",
        vinyl=True, prog=MINOR_PROG, chord_bars=1,
    ),
    "boombap": Genre(
        "бум-бэп / хип-хоп", 92, 0.12,
        kick=((0, 7, 10), (0, 7, 10, 14)), snare=(4, 12),
        hat=(0, 2, 4, 6, 8, 10, 12, 14), open_hat=(), clap=(),
        bass="sub", chords="keys", melody="",
        vinyl=False, prog=MINOR_PROG, chord_bars=1,
    ),
    "trap": Genre(
        "трэп", 140, 0.0,
        kick=((0, 6, 10), (0, 3, 6, 10)), snare=(8,),
        hat=(0, 2, 4, 6, 8, 10, 12, 14), open_hat=(), clap=(8,),
        bass="808", chords="pad", melody="bell",
        vinyl=False, prog=((0, "min"), (0, "min"), (8, "maj"), (7, "min")), chord_bars=2,
    ),
    "phonk": Genre(
        "фонк", 132, 0.0,
        kick=(0, 6, 10), snare=(8,),
        hat=(0, 2, 4, 6, 8, 10, 12, 14), open_hat=(), clap=(8,),
        bass="808", chords="pad", melody="cowbell",
        vinyl=False, prog=((0, "min"), (8, "maj"), (10, "maj"), (0, "min")), chord_bars=1,
    ),
    "house": Genre(
        "хаус", 124, 0.0,
        kick=(0, 4, 8, 12), snare=(), hat=(0, 4, 8, 12),
        open_hat=(2, 6, 10, 14), clap=(4, 12),
        bass="house", chords="stab", melody="pluck",
        vinyl=False, prog=MINOR_PROG, chord_bars=1,
    ),
    "techno": Genre(
        "техно", 132, 0.0,
        kick=(0, 4, 8, 12), snare=(), hat=(0, 2, 4, 6, 8, 10, 12, 14),
        open_hat=(2, 6, 10, 14), clap=(),
        bass="acid", chords="stab", melody="pluck",
        vinyl=False, prog=((0, "min"),), chord_bars=4,
    ),
    "dnb": Genre(
        "драм-н-бейс", 172, 0.0,
        kick=(0, 10), snare=(4, 12),
        hat=(0, 2, 4, 6, 8, 10, 12, 14), open_hat=(14,), clap=(),
        bass="sub", chords="pad", melody="",
        vinyl=False, prog=MINOR_PROG, chord_bars=1,
    ),
    "reggaeton": Genre(
        "реггетон", 96, 0.0,
        kick=(0, 4, 8, 12), snare=(3, 6, 11, 14),
        hat=(0, 2, 4, 6, 8, 10, 12, 14), open_hat=(), clap=(),
        bass="sub", chords="keys", melody="pluck",
        vinyl=False, prog=MINOR_PROG, chord_bars=1,
    ),
    "jazz": Genre(
        "джаз", 100, 0.28,
        kick=(0, 8), snare=(4, 12),
        hat=(0, 2, 4, 6, 8, 10, 12, 14), open_hat=(), clap=(),
        bass="walk", chords="keys", melody="",
        vinyl=False, prog=MAJOR_PROG, chord_bars=1,
    ),
    "ambient": Genre(
        "эмбиент", 76, 0.0,
        kick=(0,), snare=(), hat=(), open_hat=(), clap=(),
        bass="sub", chords="pad", melody="bell",
        vinyl=False, prog=((0, "min7"), (3, "maj7"), (8, "maj7"), (10, "sus4")), chord_bars=2,
    ),
    "pop": Genre(
        "поп", 108, 0.0,
        kick=(0, 8), snare=(4, 12),
        hat=(0, 2, 4, 6, 8, 10, 12, 14), open_hat=(), clap=(),
        bass="sub", chords="keys", melody="pluck",
        vinyl=False, prog=MAJOR_PROG, chord_bars=1,
    ),
    "rnb": Genre(
        "r&b / соул", 90, 0.2,
        kick=((0, 7, 10), (0, 10, 13)), snare=(4, 12),
        hat=(0, 2, 4, 6, 8, 10, 12, 14), open_hat=(), clap=(),
        bass="sub", chords="keys", melody="bell",
        vinyl=False, prog=MINOR_PROG, chord_bars=1,
    ),
}

GENRE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "lofi": ("лоу-фай", "лоу фай", "лоуфай", "lo-fi", "lofi", "винил", "vinyl"),
    "trap": ("трэп", "треп", "trap"),
    "phonk": ("фонк", "phonk", "дрифт", "drift"),
    "house": ("хаус", "house", "дип-хаус", "deep house"),
    "techno": ("техно", "techno", "рейв", "rave", "acid", "эйсид"),
    "dnb": ("dnb", "drum and bass", "драм-н-бейс", "драм энд бейс", "джангл", "jungle", "брейкбит", "breakbeat"),
    "reggaeton": ("реггетон", "reggaeton", "латина", "latin", "дембоу", "dembow"),
    "jazz": ("джаз", "jazz", "свинг", "swing", "боп", "bebop", "лаунж", "lounge"),
    "ambient": ("эмбиент", "ambient", "атмосфер", "чилл", "chill", "релакс", "relax", "медитац", "космос", "space", "сон", "sleep"),
    "rnb": ("r&b", "rnb", "ар-н-би", "соул", "soul", "нео-соул", "neo soul"),
    "pop": ("поп", "pop"),
    "boombap": ("хип-хоп", "хип хоп", "hip-hop", "hip hop", "бум-бэп", "boombap", "boom bap", "олдскул", "old school"),
}


# ---------- Структура трека (секции) ----------

SECTION_BARS: dict[str, int] = {
    "интро": 4,
    "куплет": 8,
    "припев": 8,
    "бридж": 4,
    "аутро": 4,
}

# Пресеты структуры: ключ → последовательность секций
STRUCTURE_PRESETS: dict[str, tuple[str, ...]] = {
    "abab": ("куплет", "припев", "куплет", "припев"),
    "song": ("интро", "куплет", "припев", "куплет", "припев", "аутро"),
    "ipa": ("интро", "припев", "аутро"),
    "abcb": ("куплет", "припев", "бридж", "припев"),
    "chorus": ("припев",),
}

# Чем отличаются секции: какие партии играют и общая громкость
SECTION_FLAGS: dict[str | None, dict] = {
    None:     {"snare": True,  "clap": True,  "hat": True, "hat16": False, "melody": True,  "fill_clap": False, "fade": False, "gain": 1.0},
    "интро":  {"snare": False, "clap": False, "hat": True, "hat16": False, "melody": False, "fill_clap": False, "fade": False, "gain": 0.9},
    "куплет": {"snare": True,  "clap": True,  "hat": True, "hat16": False, "melody": False, "fill_clap": False, "fade": False, "gain": 1.0},
    "припев": {"snare": True,  "clap": True,  "hat": True, "hat16": True,  "melody": True,  "fill_clap": True,  "fade": False, "gain": 1.05},
    "бридж":  {"snare": False, "clap": False, "hat": True, "hat16": False, "melody": True,  "fill_clap": False, "fade": False, "gain": 0.95},
    "аутро":  {"snare": False, "clap": False, "hat": True, "hat16": False, "melody": False, "fill_clap": False, "fade": True,  "gain": 0.95},
}


@dataclass
class BeatInfo:
    genre: str
    genre_title: str
    bpm: int
    duration_s: float
    # [(название секции, начало_сек, конец_сек), ...]; пусто для обычного лупа
    sections: list[tuple[str, float, float]] = field(default_factory=list)
    # раскладка для картинки: {"prompt": str, "bars": int, "sections": [...], "tracks": [...]}
    arrangement: dict = field(default_factory=dict)


_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_CHORD_SUFFIX = {"min": "m", "maj": "", "min7": "m7", "maj7": "maj7", "dom7": "7", "sus4": "sus4"}


def note_name(midi: float) -> str:
    """MIDI-нота → имя (например, 69 → «A4»)."""
    m = int(round(midi))
    return f"{_NOTE_NAMES[m % 12]}{m // 12 - 1}"


def chord_name(root_midi: float, qual: str) -> str:
    m = int(round(root_midi))
    return f"{_NOTE_NAMES[m % 12]}{_CHORD_SUFFIX.get(qual, qual)}"


def prompt_seed(prompt: str) -> int:
    """Детерминированный сид из текста описания."""
    return int(hashlib.sha256((prompt or "beat").encode("utf-8")).hexdigest()[:8], 16)


def _pick_genre(text: str) -> str:
    scores: dict[str, int] = {}
    for key, words in GENRE_KEYWORDS.items():
        hits = sum(1 for w in words if w in text)
        if hits:
            scores[key] = hits
    if not scores:
        return "boombap"
    return max(scores, key=lambda k: (scores[k], -len(GENRE_KEYWORDS[k])))


def _hits(spec: tuple, bar: int) -> tuple[int, ...]:
    if not spec:
        return ()
    if isinstance(spec[0], (tuple, list)):
        return tuple(spec[bar % len(spec)])
    return tuple(spec)


def _vary_hits(rng, hits, pool, add_p: float, drop_p: float) -> tuple[int, ...]:
    """Случайно добавляет/убирает удар в рисунке — для разнообразия между описаниями."""
    s = set(hits)
    if rng.random() < add_p:
        cands = [x for x in pool if x not in s]
        if cands:
            s.add(rng.choice(cands))
    if rng.random() < drop_p and len(s) > 1:
        s.discard(rng.choice(sorted(s)))
    return tuple(sorted(s))


def _vary_spec(rng, spec, pool, add_p: float = 0.3, drop_p: float = 0.12) -> tuple:
    if spec and isinstance(spec[0], (tuple, list)):
        return tuple(_vary_hits(rng, tuple(b), pool, add_p, drop_p) for b in spec)
    return _vary_hits(rng, tuple(spec), pool, add_p, drop_p)


# ---------- Базовые DSP-примитивы ----------

def _lowpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    if cutoff <= 0 or len(x) < 8:
        return x
    a = 1.0 - math.exp(-2.0 * math.pi * cutoff / SR)
    k = max(8, min(len(x), int(5.0 / a)))
    kern = a * (1.0 - a) ** np.arange(k, dtype=np.float64)
    kern /= kern.sum()
    return np.convolve(x, kern, mode="full")[: len(x)]


def _highpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    return x - _lowpass(x, cutoff)


# ---------- Ударные ----------

def _make_kick(rng, f0: float = 140.0, f1: float = 45.0, decay: float = 10.0, dur: float = 0.42, drive: float = 1.0) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    f = f1 + (f0 - f1) * np.exp(-t * 26.0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = np.exp(-t * decay)
    click = 0.35 * np.exp(-t * 180.0) * np.sin(2 * np.pi * 1700.0 * t)
    x = np.sin(ph) * env + click
    return np.tanh(x * 1.6 * drive) * 0.95


def _make_snare(rng, dur: float = 0.28, decay: float = 20.0, tone_hz: float = 180.0, noise_gain: float = 0.9, drive: float = 1.5) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    noise = _highpass(rng.standard_normal(n), 1500.0) * np.exp(-t * decay)
    f = tone_hz + 60.0 * np.exp(-t * 40.0)
    tone = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 26.0)
    x = noise * noise_gain * 0.55 + tone * 0.6
    return np.tanh(x * drive) * 0.85


def _make_hat(rng, open_: bool = False) -> np.ndarray:
    dur = 0.34 if open_ else 0.055
    n = int(SR * dur)
    t = np.arange(n) / SR
    x = _highpass(rng.standard_normal(n), 6500.0)
    dec = 13.0 if open_ else 110.0
    return x * np.exp(-t * dec) * 0.32


def _make_clap(rng) -> np.ndarray:
    n = int(SR * 0.30)
    out = np.zeros(n)
    for off in (0.0, 0.011, 0.022, 0.034):
        i = int(off * SR)
        m = n - i
        if m <= 0:
            continue
        nn = _highpass(rng.standard_normal(m), 900.0)
        tt = np.arange(m) / SR
        out[i:] += nn * np.exp(-tt * 38.0) * (0.5 if off < 0.03 else 0.85)
    return np.tanh(out * 0.9)


# ---------- Мелодические инструменты ----------

def _piano_note(midi: float, dur_s: float, bright: float = 0.5, decay: float = 2.0) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.arange(n) / SR
    f = _hz(midi)
    x = np.sin(2 * np.pi * f * t)
    for h, amp, dk in ((2, 0.45, 1.6), (3, 0.22, 2.2), (4, 0.10 * bright, 3.0), (5, 0.06 * bright, 3.5)):
        if f * h < SR / 2:
            x += amp * np.sin(2 * np.pi * f * h * t) * np.exp(-t * dk)
    env = (1.0 - np.exp(-t * 400.0)) * np.exp(-t * decay)
    rel = np.clip((dur_s - t) / 0.03, 0.0, 1.0)
    return x * env * rel * 0.5


def _pad_note(midi: float, dur_s: float, detune: float = 8.0, bright: float = 900.0, attack: float = 0.5, release: float = 0.8) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.arange(n) / SR
    f = _hz(midi)
    x = np.zeros(n)
    for d in (-detune, 0.0, detune):
        ff = f * 2 ** (d / 1200.0)
        for h in range(1, 7):
            if ff * h < SR / 2:
                x += np.sin(2 * np.pi * ff * h * t) / h * (1.0 if h <= 2 else 0.5)
    x /= 3.0
    x = _lowpass(x, bright)
    env = np.ones(n)
    a = min(n, int(attack * SR))
    r = min(n, int(release * SR))
    if a > 0:
        env[:a] = np.linspace(0.0, 1.0, a)
    if r > 0:
        env[-r:] = np.linspace(1.0, 0.0, r)
    return x * env * 0.35


def _pluck_note(midi: float, dur_s: float = 0.5, bright: float = 2200.0, decay: float = 9.0) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.arange(n) / SR
    f = _hz(midi)
    x = np.zeros(n)
    for h in range(1, 9):
        if f * h < SR / 2:
            x += np.sin(2 * np.pi * f * h * t) / h
    x = x * (2.0 / np.pi)
    x = _lowpass(x, bright)
    env = np.exp(-t * decay) * (1.0 - np.exp(-t * 500.0))
    return x * env * 0.45


def _bell_note(midi: float, dur_s: float = 1.2, decay: float = 3.0, ratio: float = 3.5, index: float = 2.2) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.arange(n) / SR
    f = _hz(midi)
    mod = np.sin(2 * np.pi * f * ratio * t) * index * np.exp(-t * 4.5)
    x = np.sin(2 * np.pi * f * t + mod)
    env = np.exp(-t * decay) * (1.0 - np.exp(-t * 300.0))
    return x * env * 0.4


def _cowbell_note(midi: float, dur_s: float = 0.25, decay: float = 22.0) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.arange(n) / SR
    f = _hz(midi)
    x = np.sign(np.sin(2 * np.pi * f * t)) * 0.5 + np.sign(np.sin(2 * np.pi * f * 1.48 * t)) * 0.5
    x = x - _lowpass(x, 1800.0)
    env = np.exp(-t * decay) * (1.0 - np.exp(-t * 800.0))
    return x * env * 0.25


def _sub_bass(midi: float, dur_s: float, decay: float = 2.5) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.arange(n) / SR
    f = _hz(midi)
    env = (1.0 - np.exp(-t * 200.0)) * np.exp(-t * decay)
    rel = np.clip((dur_s - t) / 0.05, 0.0, 1.0)
    x = (np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 2 * f * t)) * env
    return np.tanh(x * 1.5) * 0.8 * rel


def _bass_808(midi: float, dur_s: float, slide_from_semi: float = 0.0, drive: float = 2.2, decay: float = 1.2) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.arange(n) / SR
    f_end = _hz(midi)
    f = f_end * (2.0 ** ((-slide_from_semi * np.exp(-t * 18.0)) / 12.0))
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = (1.0 - np.exp(-t * 300.0)) * np.exp(-t * decay)
    rel = np.clip((dur_s - t) / 0.04, 0.0, 1.0)
    return np.tanh(np.sin(ph) * env * drive) * 0.85 * rel


# ---------- Микширование ----------

def _place(mix: np.ndarray, x: np.ndarray, start_s: float, gain: float = 1.0, pan: float = 0.0) -> None:
    if start_s < 0:
        start_s = 0.0
    i0 = int(round(start_s * SR))
    if i0 >= mix.shape[1]:
        return
    seg = np.asarray(x, dtype=np.float32) * gain
    i1 = min(mix.shape[1], i0 + seg.size)
    if i1 <= i0:
        return
    seg = seg[: i1 - i0]
    angle = (pan + 1.0) * math.pi / 4.0
    mix[0, i0:i1] += seg * math.cos(angle)
    mix[1, i0:i1] += seg * math.sin(angle)


def _write_wav(path: Path, mix: np.ndarray) -> None:
    data = np.clip(mix.T, -1.0, 1.0)
    data = (data * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


def _ffmpeg_bin() -> str:
    local = Path(__file__).resolve().parent / "bin" / "ffmpeg"
    if local.exists():
        return str(local)
    found = shutil.which("ffmpeg")
    if not found:
        raise BeatError("не найден ffmpeg — установите FFmpeg или пересоберите сервис")
    return found


def _to_mp3(wav: Path, mp3: Path) -> None:
    proc = subprocess.run(
        [_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav),
         "-c:a", "libmp3lame", "-q:a", "3", str(mp3)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0 or not mp3.exists() or mp3.stat().st_size == 0:
        detail = (proc.stderr or "").strip()[-300:]
        raise BeatError(f"ffmpeg не смог закодировать бит: {detail or 'ошибка'}")


# ---------- Главная функция синтеза ----------

def synthesize(
    prompt: str,
    duration_s: float,
    wav_path: Path,
    *,
    structure: tuple[str, ...] | None = None,
    bpm: int | None = None,
    seed: int | None = None,
) -> BeatInfo:
    """Синтезирует бит.

    structure — последовательность секций, например ("интро", "куплет", "припев", "аутро");
    если не задана — обычный луп на duration_s секунд.
    bpm — принудительный темп (если None, берётся из описания или жанра).
    seed — сид вариации (если None, считается из текста описания).
    """
    text = (prompt or "").lower().replace("ё", "е")
    if seed is None:
        seed = prompt_seed(prompt)
    seed = int(seed)
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)

    genre_key = _pick_genre(text)
    genre = GENRES[genre_key]
    prog = genre.prog
    chords = genre.chords

    bpm_explicit = bpm is not None
    if bpm is None:
        m = re.search(r"(\d{2,3})\s*(?:bpm|бпм)", text)
        if not m:
            m = re.search(r"(?:bpm|темп|tempo)\D{0,3}(\d{2,3})", text)
        if m:
            bpm = max(60, min(200, int(m.group(1))))
            bpm_explicit = True
        else:
            bpm = genre.bpm
    else:
        bpm = max(60, min(200, int(bpm)))

    if not bpm_explicit:
        if any(k in text for k in ("быстр", "энергичн", "ускор", "fast")):
            bpm = min(200, int(round(bpm * 1.12)))
        elif any(k in text for k in ("медлен", "спокойн", "замедл", "slow")):
            bpm = max(60, int(round(bpm * 0.88)))

    # настроение → случайная последовательность из набора (разные описания — разная гармония)
    if any(k in text for k in ("груст", "печаль", "меланхол", "мрачн", "темн", "sad", "dark")):
        prog = rng.choice(MINOR_PROGS)
    elif any(k in text for k in ("весел", "радост", "ярк", "счастлив", "happy", "bright", "мажор")):
        prog = rng.choice(MAJOR_PROGS)
    elif prog == MINOR_PROG:
        prog = rng.choice(MINOR_PROGS)
    elif prog == MAJOR_PROG:
        prog = rng.choice(MAJOR_PROGS)

    if any(k in text for k in ("пианин", "piano", "рояль")):
        chords = "keys"
    elif any(k in text for k in ("гитар", "guitar")):
        chords = "pluck"
    elif any(k in text for k in ("синт", "synth", "пэд", "pad")):
        chords = "pad"

    # свинг слегка варьируется от описания
    swing = genre.swing * (0.85 + 0.35 * rng.random()) if genre.swing else 0.0

    # вариации рисунков ударных, баса и мелодии для каждого описания
    kick_spec = _vary_spec(rng, genre.kick, (2, 6, 10, 14), 0.30, 0.15)
    snare_spec = _vary_spec(rng, genre.snare, (7, 15, 2, 10), 0.25, 0.10)
    hat_spec = _vary_spec(rng, genre.hat, (1, 3, 5, 7, 9, 11, 13, 15), 0.35, 0.0)
    open_spec = _vary_spec(rng, genre.open_hat, (2, 6, 10, 14), 0.30, 0.15)
    dense_hats = rng.random() < 0.35

    beat_s = 60.0 / bpm
    step_s = beat_s / 4.0
    bar_s = beat_s * 4.0

    # --- таймлайн: либо луп на duration_s, либо секции (куплет/припев/…)
    timeline: list[tuple[str | None, int]] = []
    sections_info: list[tuple[str, float, float]] = []
    if structure:
        for name in structure:
            timeline.append((name, SECTION_BARS.get(name, 8)))
        total_s = sum(b for _, b in timeline) * bar_s
        if total_s > 120.0:
            raise BeatError(
                f"Структура слишком длинная ({int(round(total_s))} сек при {bpm} BPM, максимум 120). "
                "Уменьшите темп или выберите структуру покороче."
            )
        duration_s = total_s
        total_steps = sum(b for _, b in timeline) * 16
        t = 0.0
        for name, bars in timeline:
            d = bars * 16 * step_s
            sections_info.append((name, t, t + d))
            t += d
    else:
        total_steps = max(16, int(math.ceil(duration_s / step_s)))
        timeline.append((None, int(math.ceil(total_steps / 16))))

    n_total = int(round(duration_s * SR))
    mix = np.zeros((2, n_total), dtype=np.float32)

    # для каждого шага: какая секция, позиция внутри неё и её длина
    sec_of: list[str | None] = []
    pos_of: list[int] = []
    seclen_of: list[int] = []
    for name, bars in timeline:
        nsteps = bars * 16
        for i in range(nsteps):
            sec_of.append(name)
            pos_of.append(i)
            seclen_of.append(nsteps)
    sec_of = sec_of[:total_steps]
    pos_of = pos_of[:total_steps]
    seclen_of = seclen_of[:total_steps]

    def step_flags(si: int) -> tuple[dict, float]:
        name = sec_of[si]
        fl = SECTION_FLAGS.get(name, SECTION_FLAGS[None])
        g = fl["gain"]
        if fl["fade"]:
            n = max(1, seclen_of[si] - 1)
            g *= max(0.25, 1.0 - 0.75 * (pos_of[si] / n))
        return fl, g

    # --- ударные
    kick_a = _make_kick(nrng)
    kick_b = _make_kick(nrng, f0=150.0, decay=11.0)
    snare_a = _make_snare(nrng)
    snare_b = _make_snare(nrng, decay=22.0)
    hats = [_make_hat(nrng) for _ in range(4)]
    open_hat = _make_hat(nrng, open_=True)
    clap_a = _make_clap(nrng)
    human = 0.006 if genre_key in ("lofi", "boombap", "rnb", "jazz") else 0.002

    # раскладка (для картинки и MIDI): события по дорожкам
    # (шаг старта, длина в шагах, подпись, MIDI-ноты кортежем)
    arr: dict[str, list[tuple[int, int, str]]] = {
        "melody": [], "chords": [], "bass": [],
        "kick": [], "snare": [], "clap": [], "hat": [], "open_hat": [],
    }

    for si in range(total_steps):
        bar = si // 16
        s = si % 16
        fl, g = step_flags(si)
        t0 = si * step_s
        if swing and (si % 2 == 1):
            t0 += swing * step_s
        jitter = rng.uniform(-human, human)
        if s in _hits(kick_spec, bar):
            _place(mix, kick_a if rng.random() < 0.65 else kick_b, t0 + jitter, 0.95 * g)
            arr["kick"].append((si, 1, "", (36,)))
        if fl["snare"] and s in _hits(snare_spec, bar):
            _place(mix, snare_a if rng.random() < 0.7 else snare_b, t0 + jitter, 0.72 * g)
            arr["snare"].append((si, 1, "", (38,)))
        if s in _hits(genre.clap, bar):
            if fl["clap"]:
                _place(mix, clap_a, t0 + jitter, 0.6 * g)
                arr["clap"].append((si, 1, "", (39,)))
        elif fl["fill_clap"] and s in (4, 12):
            # припев: дополнительный клэп на 2 и 4, даже если в жанре его нет
            _place(mix, clap_a, t0 + jitter, 0.5 * g)
            arr["clap"].append((si, 1, "", (39,)))
        if fl["hat"] and s in _hits(hat_spec, bar):
            _place(mix, rng.choice(hats), t0 + jitter, 0.42 * g, pan=0.18)
            arr["hat"].append((si, 1, "", (42,)))
        elif (fl["hat16"] or dense_hats) and (s % 2 == 1):
            # 16-е хэты для плотности (в припеве — всегда, иначе — по настроению бита)
            _place(mix, rng.choice(hats), t0 + jitter, 0.22 * g, pan=0.18)
            arr["hat"].append((si, 1, "", (42,)))
        if s in _hits(open_spec, bar):
            _place(mix, open_hat, t0, 0.4 * g, pan=-0.18)
            arr["open_hat"].append((si, 1, "", (46,)))

    # --- аккорды, бас, мелодия
    tonic = (45, 48, 50, 52, 53, 55)[seed % 6]
    chord_steps = genre.chord_bars * 16
    bass_steps = rng.choice(BASS_PATTERNS.get(genre.bass, ((0, 8),)))
    n_chords = int(math.ceil(total_steps / chord_steps))

    for ci in range(n_chords):
        start_step = ci * chord_steps
        semis, qual = prog[ci % len(prog)]
        chord_notes = [tonic + semis + iv for iv in CHORDS[qual]]
        start_s = start_step * step_s
        dur_s = min(chord_steps * step_s, duration_s - start_s)
        if dur_s <= 0.05:
            continue
        arr["chords"].append((
            start_step,
            min(chord_steps, total_steps - start_step),
            chord_name(tonic + semis, qual),
            tuple(chord_notes),
        ))

        if chords == "keys":
            for j, mnote in enumerate(chord_notes):
                x = _piano_note(mnote, dur_s + 0.2, bright=0.5, decay=1.8)
                _place(mix, x, start_s + j * 0.012, 0.34, pan=rng.uniform(-0.35, 0.35))
        elif chords == "pad":
            for j, mnote in enumerate(chord_notes):
                x = _pad_note(mnote, dur_s + 0.6)
                pan = -0.4 + 0.8 * (j / max(1, len(chord_notes) - 1))
                _place(mix, x, start_s, 0.30, pan=pan)
        elif chords == "stab":
            for mnote in chord_notes:
                x = _pluck_note(mnote, 0.45, bright=2000.0, decay=11.0)
                _place(mix, x, start_s, 0.30, pan=rng.uniform(-0.3, 0.3))
                _place(mix, x, start_s + 2 * beat_s, 0.18, pan=rng.uniform(-0.3, 0.3))
        else:  # "pluck" — гитара/арпеджио
            for j, mnote in enumerate(chord_notes):
                x = _pluck_note(mnote, 0.6, bright=1800.0, decay=6.0)
                _place(mix, x, start_s + j * 0.02, 0.30, pan=rng.uniform(-0.3, 0.3))

        # --- бас
        for st in range(start_step, min(start_step + chord_steps, total_steps)):
            s = st % 16
            if s not in bass_steps:
                continue
            fl, g = step_flags(st)
            t0 = st * step_s + (swing * step_s if (swing and st % 2 == 1) else 0.0)
            bass_root = chord_notes[0] - 12
            bnote: int | None = None
            blen = 1
            if genre.bass == "sub":
                dur_b = min(beat_s * 1.8, duration_s - t0)
                if dur_b > 0.1:
                    _place(mix, _sub_bass(bass_root, dur_b), t0, 0.85 * g)
                    bnote, blen = bass_root, 2
            elif genre.bass == "808":
                dur_b = min(beat_s * 1.4, duration_s - t0)
                if dur_b > 0.1:
                    slide = 2.0 if rng.random() < 0.3 else 0.0
                    _place(mix, _bass_808(bass_root, dur_b, slide_from_semi=slide), t0, 0.8 * g)
                    bnote, blen = bass_root, 2
            elif genre.bass == "house":
                note = bass_root + (12 if s == 14 else 0)
                _place(mix, _pluck_note(note, 0.28, bright=420.0, decay=15.0), t0, 0.8 * g)
                bnote, blen = note, 1
            elif genre.bass == "acid":
                pat = (0, 0, 12, 0, 7, 0, 12, 3)
                off = pat[st % len(pat)]
                note = bass_root + off
                _place(mix, _pluck_note(note, 0.16, bright=800.0, decay=13.0), t0, 0.65 * g)
                bnote, blen = note, 1
            elif genre.bass == "funk":
                note = bass_root + (12 if s == 6 else 0)
                _place(mix, _pluck_note(note, 0.24, bright=520.0, decay=14.0), t0, 0.75 * g)
                bnote, blen = note, 1
            elif genre.bass == "walk":
                idx = bass_steps.index(s)
                if qual in ("min", "min7"):
                    offs = (0, 3, 7, 10)
                else:
                    offs = (0, 4, 7, 11)
                note = bass_root + offs[idx % 4]
                dur_b = min(beat_s * 0.9, duration_s - t0)
                if dur_b > 0.05:
                    _place(mix, _sub_bass(note, dur_b, decay=3.0), t0, 0.8 * g)
                    bnote, blen = note, 4
            if bnote is not None:
                arr["bass"].append((st, blen, note_name(bnote), (bnote,)))

        # --- мелодия / арпеджио (в припеве/бридже/лупе; в куплете и интро — без неё)
        if genre.melody:
            arp = rng.choice(ARP_PATTERNS)
            for st in range(start_step, min(start_step + chord_steps, total_steps)):
                if st % 2 != 0:
                    continue
                fl, g = step_flags(st)
                if not fl["melody"]:
                    continue
                idx = arp[(st // 2) % len(arp)] % len(chord_notes)
                note = chord_notes[idx] + 12
                t0 = st * step_s
                arr["melody"].append((st, 2, note_name(note), (note,)))
                if genre.melody == "pluck":
                    x = _pluck_note(note, 0.42, bright=2600.0, decay=10.0)
                    _place(mix, x, t0, 0.30 * g, pan=0.25 if (st // 2) % 2 else -0.25)
                elif genre.melody == "bell":
                    x = _bell_note(note, 1.1, decay=3.2)
                    _place(mix, x, t0, 0.28 * g, pan=0.3 if (st // 2) % 2 else -0.3)
                else:  # cowbell
                    x = _cowbell_note(note, 0.24, decay=20.0)
                    _place(mix, x, t0, 0.36 * g, pan=0.15)

    # --- винил (треск и шипение)
    if genre.vinyl:
        hiss = nrng.standard_normal(n_total).astype(np.float32) * 0.006
        clicks = (nrng.random(n_total) > 0.9994).astype(np.float32)
        clicks *= nrng.uniform(-0.35, 0.35, n_total).astype(np.float32)
        kernel = np.array([1.0, 0.6, 0.3, 0.15, 0.07], dtype=np.float32)
        clicks = np.convolve(clicks, kernel)[:n_total].astype(np.float32)
        mix[0] += hiss * 0.9 + clicks
        mix[1] += hiss + np.roll(clicks, 37)

    # --- финальная обработка
    fade_in = min(n_total, int(0.004 * SR))
    fade_out = min(n_total, int(0.06 * SR))
    if fade_in > 0:
        mix[:, :fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 0:
        mix[:, -fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    peak = float(np.max(np.abs(mix))) if n_total else 0.0
    if peak > 1e-6:
        mix *= 0.88 / peak

    _write_wav(wav_path, mix)

    arr_sections: list[tuple[str, int, int]] = []
    if structure:
        bar0 = 0
        for name, bars_s in timeline:
            arr_sections.append((name, bar0, bar0 + bars_s))
            bar0 += bars_s
    arrangement = {
        "prompt": prompt,
        "bars": int(math.ceil(total_steps / 16)),
        "sections": arr_sections,
        "tracks": [
            {"key": "melody", "name": "Мелодия", "events": arr["melody"]},
            {"key": "chords", "name": "Аккорды", "events": arr["chords"]},
            {"key": "bass", "name": "Бас", "events": arr["bass"]},
            {"key": "kick", "name": "Кик", "events": arr["kick"]},
            {"key": "snare", "name": "Снейр", "events": arr["snare"]},
            {"key": "clap", "name": "Клэп", "events": arr["clap"]},
            {"key": "hat", "name": "Хэт", "events": arr["hat"]},
            {"key": "open_hat", "name": "Опен-хэт", "events": arr["open_hat"]},
        ],
    }
    return BeatInfo(genre_key, genre.title, bpm, float(duration_s), sections_info, arrangement)


def _synth_to_mp3(
    prompt: str,
    duration_s: float,
    wav_path: Path,
    mp3_path: Path,
    *,
    structure: tuple[str, ...] | None = None,
    bpm: int | None = None,
    seed: int | None = None,
) -> BeatInfo:
    info = synthesize(prompt, duration_s, wav_path, structure=structure, bpm=bpm, seed=seed)
    _to_mp3(wav_path, mp3_path)
    try:
        wav_path.unlink()
    except OSError:
        pass
    return info


async def generate_beat(
    prompt: str,
    duration_s: int,
    workdir: Path,
    *,
    structure: tuple[str, ...] | None = None,
    bpm: int | None = None,
    seed: int | None = None,
) -> tuple[Path, BeatInfo]:
    """Собирает бит в workdir/beat.mp3. Возвращает (путь к mp3, информация о бите)."""
    duration_s = max(5, min(120, int(duration_s)))
    wav_path = workdir / "beat.wav"
    mp3_path = workdir / "beat.mp3"
    info = await asyncio.to_thread(
        _synth_to_mp3, prompt, float(duration_s), wav_path, mp3_path,
        structure=structure, bpm=bpm, seed=seed,
    )
    return mp3_path, info
