"""Сведение готового бита с голосовой записью (numpy + ffmpeg).

Что делает сведение:
  • декодирует вокал и бит в 44.1 кГц моно;
  • обрезает тишину в начале/конце вокала — запись начинается ровно с доли;
  • режет бит по границе такта (если известен BPM), чтобы шов лупа не рвал ритм;
  • подкладывает луп бита под вокал + короткий хвост с затуханием;
  • выравнивает громкость: бит примерно на 4 дБ тише вокала;
  • приглушает (дакинг) бит под звучащий вокал;
  • мягко ограничивает пик и кодирует результат в mp3.
"""
from __future__ import annotations

import asyncio
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 44100


class MixError(RuntimeError):
    pass


def _require(binary: str) -> str:
    # Сначала ищем бинарник рядом с проектом (папка bin/ — так Render-сборка
    # кладёт скачанные ffmpeg и ffprobe), затем — в PATH системы.
    local = Path(__file__).resolve().parent / "bin" / binary
    if local.exists():
        return str(local)
    path = shutil.which(binary)
    if not path:
        raise MixError(
            f"не найден {binary} — установите FFmpeg (https://ffmpeg.org) и добавьте его в PATH"
        )
    return path


async def probe_duration(path: Path) -> float:
    ffprobe = _require("ffprobe")
    proc = await asyncio.create_subprocess_exec(
        ffprobe,
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1",
        str(path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate()
    if proc.returncode != 0:
        raise MixError("не удалось определить длительность файла — это точно аудио?")
    try:
        return float(out.decode(errors="ignore").strip().splitlines()[0])
    except (ValueError, IndexError):
        raise MixError("не удалось определить длительность файла — это точно аудио?")


def _decode_mono(path: Path) -> np.ndarray:
    """Декодирует любой аудиофайл в моно float32 44.1 кГц через ffmpeg."""
    cmd = [
        _require("ffmpeg"), "-v", "error", "-i", str(path),
        "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or len(proc.stdout) < 16:
        err = proc.stderr.decode(errors="ignore").strip()[-300:]
        raise MixError(f"не удалось декодировать аудио: {err or 'ошибка ffmpeg'}")
    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32)


def _moving_avg(x: np.ndarray, win: int) -> np.ndarray:
    n = len(x)
    if win <= 1 or n <= win:
        m = float(np.mean(x)) if n else 0.0
        return np.full(n, m, dtype=np.float32)
    cs = np.cumsum(x.astype(np.float64))
    out = np.empty(n, dtype=np.float64)
    out[win - 1:] = (cs[win - 1:] - np.concatenate(([0.0], cs[:-win]))) / win
    out[: win - 1] = cs[: win - 1] / np.arange(1, win)
    return out.astype(np.float32)


def _mix_worker(
    beat: Path,
    vocal: Path,
    out: Path,
    vocal_limit_s: float | None,
    beat_bpm: float | None,
) -> float:
    v = _decode_mono(vocal)
    b = _decode_mono(beat)
    if v.size < int(0.2 * SR):
        raise MixError("запись вокала слишком короткая")
    if b.size < int(0.2 * SR):
        raise MixError("файл бита слишком короткий")

    if vocal_limit_s is not None:
        v = v[: int(vocal_limit_s * SR)]

    # 1) обрезаем тишину в начале и в конце вокала
    a = np.abs(v)
    thr = max(1e-4, float(a.max()) * 0.02)
    nz = np.flatnonzero(a > thr)
    if nz.size:
        v = v[max(0, int(nz[0]) - int(0.03 * SR)): int(nz[-1]) + int(0.06 * SR)]
    if len(v) < int(0.3 * SR):
        raise MixError("в записи почти нет звука — проверьте файл")

    # мягкая нормализация вокала по громкости
    ref = float(np.percentile(np.abs(v), 99.5)) + 1e-6
    v = np.clip(v / ref, -1.0, 1.0)

    # 2) бит режем по границе такта — шов лупа не рвёт ритм
    loop = b
    if beat_bpm:
        bar = int(round((60.0 / float(beat_bpm)) * 4.0 * SR))
        if bar > 0 and len(b) >= bar:
            loop = b[: (len(b) // bar) * bar]
    if len(loop) < 16:
        loop = b

    # 3) подкладываем луп под вокал + короткий хвост
    tail = int(0.6 * SR)
    total = len(v) + tail
    reps = int(np.ceil(total / len(loop)))
    bed = np.tile(loop, reps)[:total].astype(np.float32)
    bed[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32) ** 1.5

    vocal_full = np.zeros(total, dtype=np.float32)
    vocal_full[: len(v)] = v

    # 4) баланс громкости: бит примерно на 4 дБ тише вокала
    v_rms = float(np.sqrt(np.mean(v ** 2))) + 1e-6
    b_rms = float(np.sqrt(np.mean(bed[: len(v)] ** 2))) + 1e-6
    bed *= float(np.clip((v_rms * 0.62) / b_rms, 0.05, 4.0))

    # 5) дакинг: приглушаем бит, когда звучит вокал
    win = int(0.045 * SR)
    venv = _moving_avg(np.abs(vocal_full), win)
    ref_env = float(np.percentile(venv[: len(v)], 80)) + 1e-6
    duck = np.clip(venv / (ref_env * 0.6), 0.0, 1.0)
    bed *= (1.0 - 0.45 * duck)

    # 6) сумма и мягкий лимитер по пику
    y = vocal_full * 0.95 + bed
    peak = float(np.max(np.abs(y))) + 1e-9
    if peak > 0.94:
        y *= 0.94 / peak
    fi = min(len(y), int(0.005 * SR))
    if fi > 0:
        y[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)

    # 7) wav → mp3
    tmp_wav = out.with_suffix(".wav")
    data = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    try:
        with wave.open(str(tmp_wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(data.tobytes())
        proc = subprocess.run(
            [
                _require("ffmpeg"), "-y", "-v", "error", "-i", str(tmp_wav),
                "-c:a", "libmp3lame", "-q:a", "2", str(out),
            ],
            capture_output=True,
        )
    finally:
        try:
            tmp_wav.unlink()
        except OSError:
            pass
    if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        err = proc.stderr.decode(errors="ignore").strip()[-300:]
        raise MixError(f"ffmpeg не смог закодировать mp3: {err or 'ошибка'}")
    return total / SR


async def mix_vocal_with_beat(
    beat: Path,
    vocal: Path,
    out: Path,
    *,
    vocal_limit_s: float | None = None,
    beat_bpm: float | None = None,
) -> float:
    """Сводит бит с голосом. Возвращает длительность результата (сек)."""
    return await asyncio.to_thread(_mix_worker, beat, vocal, out, vocal_limit_s, beat_bpm)


async def cut_segment(src: Path, dst: Path, start_s: float, dur_s: float) -> None:
    """Вырезает из аудиофайла кусок [start_s, start_s + dur_s] в отдельный mp3."""
    ffmpeg = _require("ffmpeg")
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{max(0.0, start_s):.3f}",
        "-t", f"{max(0.05, dur_s):.3f}",
        "-i", str(src),
        "-c:a", "libmp3lame",
        "-q:a", "3",
        str(dst),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, err = await proc.communicate()
    if proc.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        detail = err.decode(errors="ignore").strip()[-500:]
        raise MixError(f"ffmpeg не смог вырезать секцию: {detail or 'неизвестная ошибка'}")
