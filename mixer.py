"""Сведение готового бита с голосовой записью через ffmpeg."""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path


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


async def mix_vocal_with_beat(
    beat: Path,
    vocal: Path,
    out: Path,
    *,
    vocal_limit_s: float | None = None,
) -> float:
    """Сводит бит с голосом. Возвращает длительность результата (сек)."""
    ffmpeg = _require("ffmpeg")
    duration = await probe_duration(vocal)
    if vocal_limit_s is not None and duration > vocal_limit_s:
        duration = vocal_limit_s

    filter_complex = (
        f"[0:a]atrim=duration={duration:.3f},asetpts=PTS-STARTPTS,volume=0.9[b];"
        f"[1:a]dynaudnorm=f=200:g=15,atrim=duration={duration:.3f},asplit=2[vo][vs];"
        "[b][vs]sidechaincompress=threshold=0.03:ratio=8:attack=5:release=250:makeup=1[db];"
        "[db][vo]amix=inputs=2:duration=first:dropout_transition=0,"
        "loudnorm=I=-15:TP=-1.5:LRA=11,alimiter=limit=0.95[out]"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-stream_loop", "-1",
        "-i", str(beat),
        "-i", str(vocal),
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-c:a", "libmp3lame",
        "-q:a", "2",
        "-t", f"{duration:.3f}",
        str(out),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, err = await proc.communicate()
    if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        detail = err.decode(errors="ignore").strip()[-500:]
        raise MixError(f"ffmpeg не смог свести трек: {detail or 'неизвестная ошибка'}")
    return duration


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
