"""Telegram-бот «mon1k beats»: генерация инструментального бита по описанию
и сведение бита с вашей голосовой записью.

Запуск: python bot.py
Токен и прочие настройки — в файле .env (см. .env.example).
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
import html
from pathlib import Path

import db
import music
from config import load_config, Settings
from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    BufferedInputFile,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
)
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from aiohttp import web
from mixer import MixError, mix_vocal_with_beat, probe_duration

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("beatbot")

settings: Settings = load_config()
router = Router()


class Flow(StatesGroup):
    waiting_desc_bit = State()
    waiting_desc_voice = State()
    waiting_vocal = State()


CANCEL_KB = ReplyKeyboardMarkup(
    keyboard=[[KeyboardButton(text="❌ Отмена")]],
    resize_keyboard=True,
)

MAIN_MENU = ReplyKeyboardMarkup(
    keyboard=[
        [KeyboardButton(text="🎧 Только бит")],
        [KeyboardButton(text="🎤 Свести вокал с битом")],
        [KeyboardButton(text="📊 Статистика"), KeyboardButton(text="❓ Помощь")],
    ],
    resize_keyboard=True,
)

AUDIO_EXTS = (
    ".mp3", ".wav", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".mp4", ".webm", ".mp3",
)


def _today() -> str:
    return db.today()


def _user_key(uid: int) -> str | None:
    return db.get_user_key(uid)


def _key_for(uid: int) -> str | None:
    return db.get_user_key(uid) or settings.elevenlabs_api_key or None


def _user_length_s(uid: int) -> int:
    try:
        return int(db.get_setting(uid, "length_s", str(settings.default_length_s)) or settings.default_length_s)
    except ValueError:
        return settings.default_length_s


def _reserve(uid: int) -> tuple[tuple[str, bool] | None, str | None]:
    """Проверяет лимиты и резервирует право на генерацию.

    Возвращает ((ключ, общий_ключ?: bool), None) или (None, причина ошибки).
    """
    day = _today()
    own = _user_key(uid)
    key = own or settings.elevenlabs_api_key
    shared = own is None
    if not key:
        return None, "NO_KEY"
    if db.get_user_used(day, uid) >= settings.daily_limit:
        return None, "LIMIT_USER"
    if shared and settings.global_daily_limit > 0 and db.get_global_used(day) >= settings.global_daily_limit:
        return None, "LIMIT_GLOBAL"
    db.inc_user_used(day, uid, 1)
    if shared and settings.global_daily_limit > 0:
        db.inc_global_used(day, 1)
    return (key, shared), None


def _release(uid: int, shared: bool) -> None:
    day = _today()
    db.inc_user_used(day, uid, -1)
    if shared and settings.global_daily_limit > 0:
        db.inc_global_used(day, -1)


_ERROR_TEXT = {
    "NO_KEY": "Ключ ElevenLabs не настроен. Владелец задаёт общий ключ в .env, "
              "или вы можете указать свой: <code>/key sk_...</code>",
    "LIMIT_USER": "Дневной счётчик исчерпан ({limit} трек(ов)/сутки). "
                  "Возвращайтесь завтра или добавьте свой ключ ElevenLabs: <code>/key sk_...</code>",
    "LIMIT_GLOBAL": "Общий дневной лимит бота исчерпан ({limit} загрузок/сутки на аккаунте ElevenLabs). "
                    "Можно подключить свой бесплатный ключ: <code>/key sk_...</code>",
}


async def _send_error(message: Message, reason: str) -> None:
    text = _ERROR_TEXT.get(reason, "Что-то пошло не так.")
    if "{limit}" in text:
        limit = settings.daily_limit if reason == "LIMIT_USER" else settings.global_daily_limit
        text = text.replace("{limit}", str(limit))
    await message.answer(text, reply_markup=MAIN_MENU)


def _short(exc: Exception) -> str:
    text = str(exc).strip()
    return text[:300] if text else exc.__class__.__name__


def _is_audio(media) -> bool:
    if media is None:
        return False
    mime = (getattr(media, "mime_type", None) or "").lower()
    name = (getattr(media, "file_name", None) or "").lower()
    if mime.startswith("audio/"):
        return True
    if mime == "application/octet-stream":  # Telegram иногда так отдаёт
        return name.endswith(AUDIO_EXTS)
    return name.endswith(AUDIO_EXTS)


async def _send_status(message: Message) -> None:
    uid = message.from_user.id
    db.ensure_user(uid, message.from_user.username)
    day = _today()
    own = _user_key(uid)
    used = db.get_user_used(day, uid)
    used_global = db.get_global_used(day)
    length_s = _user_length_s(uid)
    lines = [
        f"Сегодня использовано: <b>{used}</b> из {settings.daily_limit} трек(ов).",
        "Ключ: <b>свой</b>, генерации идут через ваш аккаунт ElevenLabs." if own
        else "Ключ: общий (аккаунт владельца).",
    ]
    if not own and settings.global_daily_limit > 0:
        lines.append(
            f"Общий лимит бота на сегодня: <b>{used_global}</b> из {settings.global_daily_limit}."
        )
    lines.append("По умолчанию длительность бита: <b>{n}</b> сек. Изменить: /time 40".format(n=length_s))
    if not own:
        lines.append("Чтобы подключиться к своему аккаунту: /key sk_...")
    if not own and settings.elevenlabs_api_key:
        lines.append("")
        lines.append("Общий ключ действует для всех без своего ключа.")
    await message.answer("\n".join(lines), reply_markup=MAIN_MENU)


async def _send_help(message: Message) -> None:
    await message.answer(
        "<b>«mon1k beats» — генерация инструментального бита</b>\n\n"
        "1️⃣ 🎧 <b>Только бит</b> — опишите жанр, настроение и инструменты, получите mp3.\n"
        "2️⃣ 🎤 <b>Свести вокал с битом</b> — опишите бит, затем пришли голосовое сообщение или аудиофайл с вашей записью. Бот сделает смесь.\n\n"
        "Команды:\n"
        "/time 40 — длительность бита в секундах (5–120)\n"
        "/status — лимиты и настройки\n"
        "/key sk_... — свой ключ ElevenLabs (свои 5 загрузок/сутки)\n"
        "/key clear — отключить свой ключ\n"
        "/reset — сбросить шаг\n"
        "/start — главное меню",
        reply_markup=MAIN_MENU,
    )


@router.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext) -> None:
    await state.clear()
    uid = message.from_user.id
    db.ensure_user(uid, message.from_user.username)
    await message.answer(
        "Привет! Это mon1k beats — я делаю инструментальные биты по вашему описанию и умею сводить их с вашей голосовой записью.\n"
        "Выберите действие в меню — и начнём.",
        reply_markup=MAIN_MENU,
    )


@router.message(Command("menu"))
async def cmd_menu(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer("Выберите действие в меню.", reply_markup=MAIN_MENU)


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await _send_help(message)


@router.message(Command("status"))
async def cmd_status(message: Message) -> None:
    await _send_status(message)


@router.message(Command("time"))
async def cmd_time(message: Message) -> None:
    uid = message.from_user.id
    parts = (message.text or "").split(maxsplit=1)
    raw = parts[1].strip() if len(parts) == 2 else ""
    if raw.isdigit():
        seconds = int(raw)
        if 5 <= seconds <= 120:
            db.set_setting(uid, "length_s", str(seconds))
            await message.answer(f"Ок, длительность бита — <b>{seconds}</b> сек.", reply_markup=MAIN_MENU)
            return
    await message.answer("Напишите: <code>/time 40</code> — длительность в секундах (5–120).", reply_markup=MAIN_MENU)


@router.message(Command("key"))
async def cmd_key(message: Message) -> None:
    uid = message.from_user.id
    parts = (message.text or "").split(maxsplit=1)
    arg = parts[1].strip() if len(parts) == 2 else ""
    if not arg:
        await message.answer(
            "Чтобы подключить свой ключ ElevenLabs:\n<code>/key sk_...</code>\n\n"
            "Чтобы отключить свой ключ (вернуться к общему): <code>/key clear</code>",
            reply_markup=MAIN_MENU,
        )
        return
    if arg.lower() in {"clear", "сброс", "удалить", "off"}:
        db.set_user_key(uid, None, message.from_user.username)
        await message.answer("Свой ключ удалён, снова используется общий.", reply_markup=MAIN_MENU)
        return
    if len(arg) < 20 or " " in arg:
        await message.answer("Ключ выглядит странно. Получите его на elevenlabs.io (раздел API Keys).", reply_markup=MAIN_MENU)
        return
    db.set_user_key(uid, arg, message.from_user.username)
    try:
        await message.delete()
    except Exception:
        pass
    await message.answer(
        "Ключ сохранён. Теперь генерации идут через ваш аккаунт ElevenLabs (свои 5 загрузок/сутки).",
        reply_markup=MAIN_MENU,
    )


@router.message(Command("reset"))
async def cmd_reset(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer("Шаг сброшен. Выберите действие в меню.", reply_markup=MAIN_MENU)


@router.message(F.text == "❌ Отмена")
async def on_cancel(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer("Отменено. Выберите действие в меню.", reply_markup=MAIN_MENU)


@router.message(F.text == "🎧 Только бит")
async def on_mode_bit(message: Message, state: FSMContext) -> None:
    uid = message.from_user.id
    db.ensure_user(uid, message.from_user.username)
    await state.clear()
    await state.set_state(Flow.waiting_desc_bit)
    await message.answer(
        "Опишите инструментальный бит: жанр, настроение, инструменты, темп.\n"
        "Например: <i>тёплый лоу-фай-бит, мягкое пианино, виниловый шум, 85 bpm</i>.\n\n"
        f"Длительность: <b>{_user_length_s(uid)}</b> сек (меняется командой /time).",
        reply_markup=CANCEL_KB,
    )


@router.message(F.text == "🎤 Свести вокал с битом")
async def on_mode_voice(message: Message, state: FSMContext) -> None:
    uid = message.from_user.id
    db.ensure_user(uid, message.from_user.username)
    await state.clear()
    await state.set_state(Flow.waiting_desc_voice)
    await message.answer(
        "Шаг 1 из 2. Опишите инструментальный бит (без голоса): жанр, настроение, темп.\n\n"
        f"Длительность: <b>{_user_length_s(uid)}</b> сек (меняется командой /time).",
        reply_markup=CANCEL_KB,
    )


@router.message(F.text == "📊 Статистика")
async def on_stats(message: Message) -> None:
    await _send_status(message)


@router.message(F.text == "❓ Помощь")
async def on_help(message: Message) -> None:
    await _send_help(message)


@router.message(StateFilter(Flow.waiting_desc_bit), F.text)
async def on_desc_bit(message: Message, state: FSMContext) -> None:
    prompt = (message.text or "").strip()
    if len(prompt) < 5:
        await message.answer("Слишком коротко — опишите бит чуть подробнее (жанр, настроение, инструменты).")
        return
    await state.clear()
    uid = message.from_user.id
    # отправить уточняющее сообщение после резервирования (если нет ключа — укажем)
    key_shared, error = _reserve(uid)
    if not key_shared:
        await _send_error(message, error or "UNKNOWN")
        return
    key, shared = key_shared
    await message.answer(
        "⏳ Генерирую бит… Обычно это занимает 20–90 секунд.",
        reply_markup=MAIN_MENU,
    )
    length_s = _user_length_s(uid)
    try:
        audio = await music.generate_beat(
            api_key=key,
            prompt=prompt,
            length_ms=length_s * 1000,
            model_id=settings.music_model,
        )
    except Exception as exc:
        _release(uid, shared)
        log.exception("Генерация бита не удалась")
        await message.answer(f"Не получилось сгенерировать бит: {_short(exc)}", reply_markup=MAIN_MENU)
        return
    try:
        await message.answer_audio(
            BufferedInputFile(audio, filename="beat.mp3"),
            caption=f"🎧 {html.escape(prompt[:900])}",
            reply_markup=MAIN_MENU,
        )
    except Exception:
        log.exception("Не удалось отправить файл")
        await message.answer("🎧 Бит сгенерирован, но не отправился — попробуйте позже.", reply_markup=MAIN_MENU)


@router.message(StateFilter(Flow.waiting_desc_voice), F.text)
async def on_desc_voice(message: Message, state: FSMContext) -> None:
    prompt = (message.text or "").strip()
    if len(prompt) < 5:
        await message.answer("Слишком коротко — опишите бит чуть подробнее.")
        return
    uid = message.from_user.id
    await state.set_state(Flow.waiting_vocal)
    await state.update_data(desc=prompt)
    await message.answer(
        "Шаг 2 из 2. Теперь пришли запись голоса: голосовое сообщение (надиктуйте, а лучше пропеваете) "
        "или аудиофайл (mp3/m4a/wav/ogg).\n"
        f"Лимит по длительности: <b>{settings.max_vocal_s}</b> сек — обрезаю до этого.",
        reply_markup=CANCEL_KB,
    )


@router.message(StateFilter(Flow.waiting_vocal), F.voice | F.audio | F.document)
async def on_vocal(message: Message, state: FSMContext) -> None:
    uid = message.from_user.id
    data = await state.get_data()
    prompt = (data.get("desc") or "").strip()
    if not prompt:
        await state.clear()
        await message.answer("Повторите заново: 🎧 или 🎤 в меню.", reply_markup=MAIN_MENU)
        return
    media = message.voice or message.audio or message.document
    if not _is_audio(media):
        await message.answer(
            "Нужен именно аудиофайл с записью голоса (mp3, m4a, wav, ogg, flac).",
            reply_markup=CANCEL_KB,
        )
        return
    size = getattr(media, "file_size", None)
    if size and size > settings.max_vocal_mb * 1024 * 1024:
        await message.answer(f"Файл слишком большой (лимит {settings.max_vocal_mb} МБ).", reply_markup=CANCEL_KB)
        return

    await state.clear()
    await message.answer(
        "⏳ Генерирую бит и свожу с вашей записью… Это может занять 1–2 минуты.",
        reply_markup=MAIN_MENU,
    )
    # резервируем квоту
    key_shared, error = _reserve(uid)
    if not key_shared:
        await _send_error(message, error or "UNKNOWN")
        return
    key, shared = key_shared

    tmpdir = Path(tempfile.mkdtemp(prefix="beatbot_"))
    try:
        vocal_path = tmpdir / "vocal.bin"
        buf = await message.bot.download(media)
        if buf is None:
            raise MixError("не удалось скачать файл")
        vocal_path.write_bytes(buf.getvalue())
        length_voice = await probe_duration(vocal_path)
        if length_voice > settings.max_vocal_s + 0.5:
            await message.answer(
                f"Запись {int(length_voice)} сек — обрежу до {settings.max_vocal_s} сек.",
                reply_markup=MAIN_MENU,
            )
        try:
            beat_audio = await music.generate_beat(
                api_key=key,
                prompt=prompt,
                length_ms=_user_length_s(uid) * 1000,
                model_id=settings.music_model,
            )
        except Exception as exc:
            _release(uid, shared)
            raise MixError(f"генерация бита: {_short(exc)}")
        beat_path = tmpdir / "beat.mp3"
        beat_path.write_bytes(beat_audio)
        out_path = tmpdir / "mix.mp3"
        duration = await mix_vocal_with_beat(
            beat_path,
            vocal_path,
            out_path,
            vocal_limit_s=settings.max_vocal_s,
        )
        mix_bytes = out_path.read_bytes()
        await message.answer_audio(
            BufferedInputFile(mix_bytes, filename="mix.mp3"),
            caption=f"🎤 Бит с вашим голосом ({int(duration)} сек)\n{html.escape(prompt[:400])}",
            reply_markup=MAIN_MENU,
        )
    except MixError as exc:
        _release(uid, shared)
        await message.answer(f"Не получилось: {_short(exc)}", reply_markup=MAIN_MENU)
    except Exception as exc:
        _release(uid, shared)
        log.exception("Сведение не удалось")
        await message.answer(f"Не получилось: {_short(exc)}", reply_markup=MAIN_MENU)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@router.message()
async def on_fallback(message: Message) -> None:
    await message.answer(
        "Я не понял. Выберите действие в меню или нажмите /start.",
        reply_markup=MAIN_MENU,
    )


async def _health(_request: web.Request) -> web.Response:
    """Эндпоинт для пингера: не даёт Render усыпить сервис."""
    return web.Response(text="ok")


async def _on_startup_webhook(bot: Bot) -> None:
    url = f"{settings.webhook_base_url}/webhook"
    await bot.set_webhook(
        url=url,
        secret_token=settings.webhook_secret,
        drop_pending_updates=False,
    )
    log.info("Вебхук установлен: %s", url)


def build_web_app(bot: Bot, dp: Dispatcher) -> web.Application:
    """aiohttp-приложение: /health для пинга и /webhook для Telegram."""
    app = web.Application()
    app.router.add_get("/health", _health)
    SimpleRequestHandler(
        dispatcher=dp,
        bot=bot,
        secret_token=settings.webhook_secret,
    ).register(app, path="/webhook")
    setup_application(app, dp, bot=bot)
    return app


def _make_bot_and_dp() -> tuple[Bot, Dispatcher]:
    bot = Bot(
        token=settings.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher(storage=MemoryStorage())
    dp.include_router(router)
    return bot, dp


async def _run_polling() -> None:
    bot, dp = _make_bot_and_dp()
    await bot.delete_webhook(drop_pending_updates=False)
    log.info("Бот «mon1k beats» запущен (long polling)")
    try:
        await dp.start_polling(bot)
    finally:
        await bot.session.close()


def _run_webhook() -> None:
    bot, dp = _make_bot_and_dp()
    dp.startup.register(_on_startup_webhook)
    app = build_web_app(bot, dp)
    log.info("Бот «mon1k beats» запущен (вебхук) на порту %s", settings.port)
    web.run_app(app, host="0.0.0.0", port=settings.port)


def main() -> None:
    db.init(settings.db_path)
    settings.temp_dir.mkdir(parents=True, exist_ok=True)
    if settings.webhook_base_url:
        _run_webhook()
    else:
        asyncio.run(_run_polling())


if __name__ == "__main__":
    main()
