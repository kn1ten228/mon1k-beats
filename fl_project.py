"""Экспорт проекта для FL Studio: стандартный MIDI-файл и ZIP-архив с материалами.

FL Studio открывает .mid (File → Import → MIDI file или перетащить в окно):
внутри — темп, маркеры секций (куплет/припев/…), отдельные дорожки
Melody, Chords, Bass, Kick, Snare, Clap, Hat, Open Hat.
"""
from __future__ import annotations

import struct
import zipfile
from pathlib import Path

TPQ = 480                 # тиков на четверть
STEP_TICKS = TPQ // 4     # 120 тиков на 16-ю

# Порядок дорожек в MIDI → короткое латинское имя трека (безопасно для любых ОС/FL)
TRACK_ORDER = ("melody", "chords", "bass", "kick", "snare", "clap", "hat", "open_hat", "perc")
EN_TRACK_NAMES = {
    "melody": "Melody",
    "chords": "Chords",
    "bass": "Bass",
    "kick": "Kick",
    "snare": "Snare",
    "clap": "Clap",
    "hat": "Hat",
    "open_hat": "Open Hat",
    "perc": "Perc",
}

FL_README = """mon1k beats — проект для FL Studio
===================================

В архиве:
  mon1k-beats.mid  — MIDI-проект: темп, маркеры секций и дорожки
                     Melody, Chords, Bass, Kick, Snare, Clap, Hat, Open Hat
  mon1k-beats.mp3  — готовый бит (как он звучит у бота)
  arrangement.png  — картинка-раскладка: где что играет

Как открыть в FL Studio:
  1. Распакуйте архив.
  2. Перетащите mon1k-beats.mid в окно FL Studio (или File → Import → MIDI file).
     В окне импорта MIDI выберите разбиение по трекам/каналам
     (название пункта зависит от версии FL).
  3. На дорожки повесьте свои инструменты и сэмплы:
     Kick — бочка, Snare — снейр, Clap — клэп, Hat — закрытый хэт,
     Open Hat — открытый хэт, Bass — любой бас-синт (3xOsc, FLEX, Sytrus…),
     Chords — пианино/электропиано/пэд, Melody — колокольчик/плюк/лид.
  4. Темп (BPM) уже проставлен из MIDI. В плейлисте будут маркеры секций
     (куплет / припев / …), если FL их импортирует.
  5. Меняйте звуки, добавляйте эффекты, микшируйте.

Полезно знать:
  • В MIDI нет звуков — только ноты, темп и маркеры. Звучание создаётся
    инструментами у вас в FL Studio.
  • Барабаны записаны нотами GM: 36 — кик, 38 — снейр, 39 — клэп,
    42 — закрытый хэт, 46 — открытый хэт.

Сделано ботом mon1k beats.
"""


def _vlq(n: int) -> bytes:
    """Переменная длина MIDI (variable-length quantity)."""
    n = max(0, int(n))
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def _meta(kind: int, data: bytes) -> bytes:
    return bytes([0xFF, kind]) + _vlq(len(data)) + data


def _text_meta(kind: int, text: str) -> bytes:
    return _meta(kind, text.encode("utf-8", errors="replace"))


def _track_chunk(events: list[tuple[int, int, bytes]]) -> bytes:
    """events: (тик, порядок, сырые байты события) → MTrk-чанк."""
    events.sort(key=lambda e: (e[0], e[1]))
    body = bytearray()
    prev = 0
    for tick, _order, raw in events:
        body += _vlq(tick - prev) + raw
        prev = tick
    body += b"\x00\xFF\x2F\x00"  # end of track
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def build_midi(info) -> bytes:
    """Стандартный MIDI-файл (SMF type 1): темп, маркеры секций и дорожки."""
    arr = info.arrangement or {}
    bpm = max(1, int(info.bpm))
    us_per_q = int(round(60_000_000 / bpm))

    # --- дирижёрская дорожка: темп, размер, маркеры секций
    meta: list[tuple[int, int, bytes]] = [
        (0, 0, _text_meta(0x03, "mon1k beats")),
        (0, 1, _meta(0x51, struct.pack(">I", us_per_q)[1:])),  # tempo
        (0, 2, _meta(0x58, bytes([4, 2, 24, 8]))),             # 4/4
    ]
    for name, b0, _b1 in arr.get("sections") or []:
        meta.append((int(b0) * 16 * STEP_TICKS, 3, _text_meta(0x06, str(name))))
    tracks: list[bytes] = [_track_chunk(meta)]

    # --- дорожки инструментов
    idx = 0
    for key in TRACK_ORDER:
        track = next(
            (t for t in (arr.get("tracks") or []) if t.get("key") == key and t.get("events")),
            None,
        )
        if not track:
            continue
        ch = idx % 16
        idx += 1
        evs: list[tuple[int, int, bytes]] = [(0, 0, _text_meta(0x03, EN_TRACK_NAMES.get(key, key)))]
        for e in track["events"]:
            step, dur = int(e[0]), max(1, int(e[1]))
            pitches = e[3] if len(e) > 3 and e[3] else ()
            start = step * STEP_TICKS
            end = max(start + STEP_TICKS // 2, (step + dur) * STEP_TICKS - 1)
            for p in pitches:
                p = max(0, min(127, int(p)))
                evs.append((start, 2, bytes([0x90 | ch, p, 100])))  # note on
                evs.append((end, 1, bytes([0x80 | ch, p, 0])))      # note off
        tracks.append(_track_chunk(evs))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), TPQ)
    return header + b"".join(tracks)


def build_project_zip(
    info,
    mp3_bytes: bytes,
    png_bytes: bytes | None,
    out_path: Path,
    stem: str = "mon1k-beats",
) -> Path:
    """Собирает ZIP: MIDI + mp3 + картинка раскладки + инструкция."""
    midi = build_midi(info)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{stem}.mid", midi)
        z.writestr(f"{stem}.mp3", mp3_bytes)
        if png_bytes:
            z.writestr("arrangement.png", png_bytes)
        z.writestr("ЧИТАЙ.txt", FL_README.encode("utf-8"))
    return out_path
