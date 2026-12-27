"""Генерация инструментальной музыки через ElevenLabs Music API.

Документация: https://elevenlabs.io/docs (Music API).
Бесплатный тариф: 5 lossless-скачиваний в сутки на аккаунт.
"""
from __future__ import annotations

import httpx

API_URL = "https://api.elevenlabs.io/v1/music"


class MusicError(RuntimeError):
    pass


def _extract_message(response: httpx.Response) -> str:
    try:
        data = response.json()
        detail = data.get("detail") or data.get("error") or data.get("message")
        if isinstance(detail, dict):
            msg = detail.get("message") or detail.get("detail")
            if msg:
                return str(msg)
        if detail is not None:
            return str(detail)
    except Exception:
        pass
    text = response.text.strip()
    return text[:300] if text else f"HTTP {response.status_code}"


async def generate_beat(
    api_key: str,
    prompt: str,
    length_ms: int = 30_000,
    model_id: str = "music_v2_5",
    timeout: float = 240.0,
) -> bytes:
    """Генерирует инструментальный файл-байты (mp3)."""
    length_ms = max(3_000, min(600_000, int(length_ms)))
    payload = {
        "prompt": prompt,
        "music_length_ms": length_ms,
        "model_id": model_id,
        "force_instrumental": True,
    }
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=20.0)) as client:
            response = await client.post(API_URL, json=payload, headers=headers)
    except httpx.HTTPError as exc:
        raise MusicError(f"не удалось связаться с ElevenLabs: {exc}") from exc

    if response.status_code >= 400:
        raise MusicError(f"ElevenLabs вернул HTTP {response.status_code}: {_extract_message(response)}")

    content = response.content
    if not content:
        raise MusicError("ElevenLabs вернул пустой ответ")
    return content
