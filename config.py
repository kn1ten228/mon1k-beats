"""Загрузка настроек бота из переменных окружения / файла .env."""
from __future__ import annotations

import os
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    bot_token: str
    elevenlabs_api_key: str
    music_model: str
    default_length_s: int
    daily_limit: int
    global_daily_limit: int
    max_vocal_s: int
    max_vocal_mb: int
    db_path: Path
    temp_dir: Path
    port: int
    webhook_base_url: str  # пусто = режим long polling (локальный ПК)
    webhook_secret: str


def _int(name: str, default: int, minimum: int = 0, maximum: int = 10**9) -> int:
    try:
        value = int((os.getenv(name) or "").strip())
    except ValueError:
        value = default
    return max(minimum, min(maximum, value))


def _webhook_base_url() -> str:
    # На Render переменная RENDER_EXTERNAL_URL выставляется автоматически —
    # адрес сервиса подставляется сам, ничего вручную вводить не нужно.
    url = (os.getenv("WEBHOOK_BASE_URL") or os.getenv("RENDER_EXTERNAL_URL") or "").strip()
    return url.rstrip("/")


def _webhook_secret() -> str:
    # Секрет проверяет заголовок от Telegram. Если не задан в .env — генерируется
    # при каждом старте; он заново передаётся в setWebhook, так что это безопасно.
    return (os.getenv("WEBHOOK_SECRET") or "").strip() or secrets.token_urlsafe(24)


def load_config(required: bool = True) -> Settings:
    bot_token = (os.getenv("BOT_TOKEN") or "").strip()
    if required and not bot_token:
        print(
            "Ошибка: задайте BOT_TOKEN в файле .env (получить токен можно у @BotFather в Telegram).\n"
            "Скопируйте .env.example в .env и заполните токен.",
            file=sys.stderr,
        )
        sys.exit(2)
    return Settings(
        bot_token=bot_token,
        elevenlabs_api_key=(os.getenv("ELEVENLABS_API_KEY") or "").strip(),
        music_model=(os.getenv("MUSIC_MODEL") or "music_v2_5").strip(),
        default_length_s=_int("DEFAULT_LENGTH_S", 30, 5, 120),
        daily_limit=_int("DAILY_LIMIT_PER_USER", 5, 1, 100),
        global_daily_limit=_int("GLOBAL_DAILY_LIMIT", 5, 0, 100),
        max_vocal_s=_int("MAX_VOCAL_S", 120, 10, 600),
        max_vocal_mb=_int("MAX_VOCAL_MB", 20, 1, 100),
        db_path=BASE_DIR / (os.getenv("DB_PATH") or "./data/beatbot.db"),
        temp_dir=BASE_DIR / (os.getenv("TEMP_DIR") or "./data/tmp"),
        port=_int("PORT", 8080, 1, 65535),
        webhook_base_url=_webhook_base_url(),
        webhook_secret=_webhook_secret(),
    )
