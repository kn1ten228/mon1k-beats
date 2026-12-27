"""Telegram-бот «mon1k beats»: генерация инструментального бита по описанию
(процедурный синтез, без нейросетей и внешних API) и сведение бита
с голосовой записью.

Запуск: python bot.py
Настройки — в файле .env (см. .env.example) или в переменных окружения (Render).
"""
from __future__ import annotations

import asyncio
import html
import json
import logging
import random
import shutil
import tempfile
from pathlib import Path

import arrangement
import beats
import db
import fl_project
import samplebank
from config import Settings, load_config
from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
)
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from aiohttp import web
from mixer import MixError, cut_segment, mix_vocal_with_beat, probe_duration

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("beatbot")

settings: Settings = load_config()
router = Router()

GENRES_LIST = (
    "lo-fi, хип-хоп (бум-бэп), трэп, фонк, дрилл, хаус, техно, драм-н-бейс, "
    "реггетон, джаз, эмбиент, поп, r&amp;b, кьют-рок, рок, панк, метал, диско, фанк, "
    "синти-вейв, кантри/фолк, блюз, босса-нова, регги, сити-поп, афро-битс, гиперпоп, шансон"
)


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

AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".mp4", ".webm")


def _user_length_s(uid: int) -> int:
    try:
        return int(db.get_setting(uid, "length_s", str(settings.default_length_s)) or settings.default_length_s)
    except ValueError:
        return settings.default_length_s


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


def _fmt_time(sec: float) -> str:
    sec = int(round(max(0.0, sec)))
    return f"{sec // 60}:{sec % 60:02d}"


def _beat_caption(prefix: str, prompt: str, info: beats.BeatInfo) -> str:
    parts = [prefix, f"<i>{html.escape(info.genre_title)} · {info.bpm} BPM</i>"]
    if info.sections:
        line = " · ".join(
            f"{_fmt_time(start)} {html.escape(name)}" for name, start, _end in info.sections
        )
        parts.append(f"<b>Секции:</b> {line}")
    parts.append(html.escape(prompt[:400]))
    return "\n".join(parts)


# ---------- Проект трека: сохранение и доработка ----------

def _load_project(uid: int) -> dict | None:
    raw = db.get_setting(uid, "project")
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict) or not data.get("prompt"):
        return None
    return data


def _save_project(uid: int, project: dict) -> None:
    db.set_setting(uid, "project", json.dumps(project, ensure_ascii=False))


def _result_kb(has_sections: bool) -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(text="🔁 Ещё вариант", callback_data="ed:variant")],
        [
            InlineKeyboardButton(text="🐢 −5 BPM", callback_data="ed:bpm-"),
            InlineKeyboardButton(text="⏩ +5 BPM", callback_data="ed:bpm+"),
        ],
        [InlineKeyboardButton(text="🎛 Заменить семпл", callback_data="ed:swapmenu")],
        [InlineKeyboardButton(text="🎼 Структура (куплет/припев)", callback_data="ed:struct")],
        [
            InlineKeyboardButton(text="➖ 8 сек", callback_data="ed:len-"),
            InlineKeyboardButton(text="➕ 8 сек", callback_data="ed:len+"),
        ],
        [InlineKeyboardButton(text="📦 Проект для FL Studio", callback_data="ed:flp")],
    ]
    if has_sections:
        rows.append([InlineKeyboardButton(text="✂️ Разрезать на секции", callback_data="ed:split")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


# Дорожки, у которых можно заменить семпл: ключ → подпись на кнопке
SWAP_LABELS: tuple[tuple[str, str], ...] = (
    ("kick", "🥁 Кик"),
    ("snare", "🥁 Снейр"),
    ("clap", "👏 Клэп"),
    ("hat", "🎩 Хэт"),
    ("openhat", "🎩 Опен-хэт"),
    ("perc", "🪘 Перкуссия"),
    ("piano", "🎹 Пианино"),
    ("guitar", "🎸 Гитара"),
    ("bass", "🎚 Бас"),
)


def _swap_kb(project: dict) -> InlineKeyboardMarkup:
    """Меню «Заменить семпл»: кнопка на каждую звучащую дорожку, рядом — вариант/всего."""
    picks = project.get("picks") or {}
    rows: list[list[InlineKeyboardButton]] = []
    row: list[InlineKeyboardButton] = []
    for key, label in SWAP_LABELS:
        if picks and key not in picks:
            continue  # этой дорожки в бите нет (например, бас синтезируется)
        n = samplebank.swap_count(key)
        try:
            cur = int(picks.get(key, 0)) % n
        except (TypeError, ValueError):
            cur = 0
        row.append(InlineKeyboardButton(
            text=f"{label} {cur + 1}/{n}" if n > 1 else label,
            callback_data=f"ed:swap:{key}",
        ))
        if len(row) == 2:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    rows.append([InlineKeyboardButton(text="⬅️ Назад", callback_data="ed:menu")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


STRUCT_LABELS: dict[str, str] = {
    "loop": "🔁 Луп (без секций)",
    "abab": "Куплет–припев ×2",
    "song": "Интро–куплет–припев–куплет–припев–аутро",
    "ipa": "Интро–припев–аутро",
    "abcb": "Куплет–припев–бридж–припев",
    "chorus": "Только припев",
}


def _structure_kb() -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(text=label, callback_data=f"ed:set:{key}")]
        for key, label in STRUCT_LABELS.items()
    ]
    rows.append([InlineKeyboardButton(text="⬅️ Назад", callback_data="ed:menu")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


async def _render_and_send(uid: int, project: dict, message: Message, prefix: str = "🎧") -> None:
    """Собирает бит по проекту и отправляет mp3 с кнопками доработки + картинку-раскладку."""
    prompt = project["prompt"]
    structure = tuple(project["structure"]) if project.get("structure") else None
    length_s = int(project.get("length_s") or settings.default_length_s)
    tmpdir = Path(tempfile.mkdtemp(prefix="beatgen_"))
    try:
        beat_path, info = await beats.generate_beat(
            prompt,
            length_s,
            tmpdir,
            structure=structure,
            bpm=project.get("bpm"),
            seed=project.get("seed"),
            picks=project.get("picks"),
        )
        audio = beat_path.read_bytes()
        png_bytes = b""
        try:
            png_path = tmpdir / "arrangement.png"
            arrangement.render(info, png_path)
            png_bytes = png_path.read_bytes()
        except Exception:
            log.exception("Не удалось нарисовать раскладку")
    except beats.BeatError as exc:
        await message.answer(f"Не получилось: {_short(exc)}", reply_markup=MAIN_MENU)
        return
    except Exception as exc:
        log.exception("Генерация бита не удалась")
        await message.answer(f"Не получилось собрать бит: {_short(exc)}", reply_markup=MAIN_MENU)
        return
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    project["bpm"] = info.bpm
    if info.picks:
        project["picks"] = dict(info.picks)
    _save_project(uid, project)
    try:
        await message.answer_audio(
            BufferedInputFile(audio, filename="beat.mp3"),
            caption=_beat_caption(prefix, prompt, info),
            reply_markup=_result_kb(bool(info.sections)),
        )
    except Exception:
        log.exception("Не удалось отправить файл")
        await message.answer("🎧 Бит готов, но не отправился — попробуйте ещё раз.", reply_markup=MAIN_MENU)
        return
    if png_bytes:
        try:
            await message.answer_photo(
                BufferedInputFile(png_bytes, filename="arrangement.png"),
                caption="🖼 Раскладка: дорожки, ноты и секции",
            )
        except Exception:
            log.exception("Не удалось отправить раскладку")


async def _send_fl_project(callback: CallbackQuery, project: dict) -> None:
    """Собирает ZIP-проект для FL Studio: MIDI + mp3 + раскладка + инструкция."""
    await callback.answer("Собираю проект для FL Studio…")
    structure = tuple(project["structure"]) if project.get("structure") else None
    length_s = int(project.get("length_s") or settings.default_length_s)
    tmpdir = Path(tempfile.mkdtemp(prefix="beatfl_"))
    try:
        beat_path, info = await beats.generate_beat(
            project["prompt"],
            length_s,
            tmpdir,
            structure=structure,
            bpm=project.get("bpm"),
            seed=project.get("seed"),
            picks=project.get("picks"),
        )
        png_bytes: bytes | None
        try:
            png_path = tmpdir / "arrangement.png"
            arrangement.render(info, png_path)
            png_bytes = png_path.read_bytes()
        except Exception:
            log.exception("Не удалось нарисовать раскладку")
            png_bytes = None
        zip_path = tmpdir / "mon1k-beats-fl-project.zip"
        fl_project.build_project_zip(info, beat_path.read_bytes(), png_bytes, zip_path)
        await callback.message.answer_document(
            BufferedInputFile(zip_path.read_bytes(), filename="mon1k-beats-fl-project.zip"),
            caption=(
                "📦 Проект для FL Studio: <b>mon1k-beats.mid</b> (темп, маркеры секций, дорожки "
                "Melody/Chords/Bass/барабаны), mp3, картинка раскладки и инструкция в "
                "<code>ЧИТАЙ.txt</code>.\nРаспакуйте и перетащите .mid в окно FL Studio."
            ),
        )
    except Exception as exc:
        log.exception("Не удалось собрать проект для FL Studio")
        await callback.message.answer(f"Не получилось собрать проект: {_short(exc)}", reply_markup=MAIN_MENU)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


async def _split_sections(callback: CallbackQuery, project: dict) -> None:
    if not project.get("structure"):
        await callback.answer("Сначала выберите структуру кнопкой «🎼 Структура».", show_alert=True)
        return
    await callback.answer("Режу на секции…")
    structure = tuple(project["structure"])
    length_s = int(project.get("length_s") or settings.default_length_s)
    tmpdir = Path(tempfile.mkdtemp(prefix="beatsplit_"))
    try:
        beat_path, info = await beats.generate_beat(
            project["prompt"],
            length_s,
            tmpdir,
            structure=structure,
            bpm=project.get("bpm"),
            seed=project.get("seed"),
            picks=project.get("picks"),
        )
        for i, (name, start_s, end_s) in enumerate(info.sections, 1):
            part = tmpdir / f"part_{i}.mp3"
            await cut_segment(beat_path, part, start_s, end_s - start_s)
            await callback.message.answer_audio(
                BufferedInputFile(part.read_bytes(), filename=f"part_{i}.mp3"),
                caption=f"✂️ <b>{html.escape(name)}</b> — {_fmt_time(start_s)}–{_fmt_time(end_s)}",
            )
    except Exception as exc:
        log.exception("Разрезание на секции не удалось")
        await callback.message.answer(f"Не получилось разрезать: {_short(exc)}", reply_markup=MAIN_MENU)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


async def _send_status(message: Message) -> None:
    uid = message.from_user.id
    db.ensure_user(uid, message.from_user.username)
    length_s = _user_length_s(uid)
    lines = [
        "Генерация бесплатная, лимитов нет — биты можно делать сколько угодно.",
        f"Длительность бита по умолчанию: <b>{length_s}</b> сек. Изменить: /time 40",
        f"Голосовая запись: до {settings.max_vocal_s} сек и {settings.max_vocal_mb} МБ.",
        f"Жанры: {GENRES_LIST}.",
    ]
    await message.answer("\n".join(lines), reply_markup=MAIN_MENU)


async def _send_help(message: Message) -> None:
    await message.answer(
        "<b>mon1k beats — генератор инструментальных битов</b>\n\n"
        "1️⃣ 🎧 <b>Только бит</b> — опишите жанр, настроение и темп, получите mp3.\n"
        "2️⃣ 🎤 <b>Свести вокал с битом</b> — опишите бит, затем пришлите голосовое сообщение "
        "или аудиофайл с вашей записью — пришлю готовую смесь.\n\n"
        f"Жанры: {GENRES_LIST}.\n"
        "Пример: «тёплый лоу-фай бит, мягкое пианино, 85 bpm».\n\n"
        "После трека под ним есть кнопки доработки: 🔁 ещё вариант, ⏩/🐢 темп, "
        "🎛 заменить семпл (кик, снейр, хэт, бас, пианино, гитара… — меняется только "
        "выбранная дорожка, ритм остаётся прежним), "
        "🎼 структура (куплет–припев, интро–припев–аутро…), ➕/➖ длина, "
        "✂️ разрез на секции, чтобы припев/куплет пришли отдельными файлами.\n"
        "Под каждым битом приходит картинка-раскладка (дорожки, ноты, секции), а кнопка "
        "📦 «Проект для FL Studio» присылает ZIP с MIDI-файлом (открывается в FL Studio), mp3 и инструкцией.\n\n"
        "Команды:\n"
        "/time 40 — длительность бита в секундах (5–120)\n"
        "/status — настройки\n"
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
        "Привет! Это mon1k beats — делаю инструментальные биты по вашему описанию "
        "и умею сводить их с вашей голосовой записью.\n"
        "Всё бесплатно и без лимитов. Выберите действие в меню — и начнём.",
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
        "Опишите инструментальный бит: жанр, настроение, темп.\n"
        "Например: <i>тёплый лоу-фай бит, мягкое пианино, 85 bpm</i>.\n"
        f"Жанры: {GENRES_LIST}.\n\n"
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
    if len(prompt) < 3:
        await message.answer("Слишком коротко — опишите бит чуть подробнее (жанр, настроение, темп).")
        return
    await state.clear()
    uid = message.from_user.id
    length_s = _user_length_s(uid)
    await message.answer("⏳ Собираю бит…", reply_markup=MAIN_MENU)
    project = {
        "prompt": prompt,
        "seed": random.getrandbits(31),
        "bpm": None,
        "structure": None,
        "length_s": length_s,
    }
    await _render_and_send(uid, project, message)


@router.message(StateFilter(Flow.waiting_desc_voice), F.text)
async def on_desc_voice(message: Message, state: FSMContext) -> None:
    prompt = (message.text or "").strip()
    if len(prompt) < 3:
        await message.answer("Слишком коротко — опишите бит чуть подробнее.")
        return
    await state.set_state(Flow.waiting_vocal)
    await state.update_data(desc=prompt)
    await message.answer(
        "Шаг 2 из 2. Теперь пришлите запись голоса: голосовое сообщение или аудиофайл "
        "(mp3/m4a/wav/ogg).\n"
        f"Лимит по длительности: <b>{settings.max_vocal_s}</b> сек — обрежу до этого.",
        reply_markup=CANCEL_KB,
    )


@router.message(StateFilter(Flow.waiting_vocal), F.voice | F.audio | F.document)
async def on_vocal(message: Message, state: FSMContext) -> None:
    uid = message.from_user.id
    data = await state.get_data()
    prompt = (data.get("desc") or "").strip()
    if not prompt:
        await state.clear()
        await message.answer("Повторите заново: выберите режим в меню.", reply_markup=MAIN_MENU)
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
        "⏳ Собираю бит и свожу с вашей записью…",
        reply_markup=MAIN_MENU,
    )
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
        beat_path, info = await beats.generate_beat(prompt, _user_length_s(uid), tmpdir)
        out_path = tmpdir / "mix.mp3"
        duration = await mix_vocal_with_beat(
            beat_path,
            vocal_path,
            out_path,
            vocal_limit_s=settings.max_vocal_s,
            beat_bpm=info.bpm,
        )
        mix_bytes = out_path.read_bytes()
        png_bytes = b""
        try:
            png_path = tmpdir / "arrangement.png"
            arrangement.render(info, png_path)
            png_bytes = png_path.read_bytes()
        except Exception:
            log.exception("Не удалось нарисовать раскладку")
        await message.answer_audio(
            BufferedInputFile(mix_bytes, filename="mix.mp3"),
            caption=_beat_caption(f"🎤 Бит с вашим голосом ({int(duration)} сек)", prompt, info),
            reply_markup=MAIN_MENU,
        )
        if png_bytes:
            try:
                await message.answer_photo(
                    BufferedInputFile(png_bytes, filename="arrangement.png"),
                    caption="🖼 Раскладка: дорожки, ноты и секции",
                )
            except Exception:
                log.exception("Не удалось отправить раскладку")
    except MixError as exc:
        await message.answer(f"Не получилось: {_short(exc)}", reply_markup=MAIN_MENU)
    except Exception as exc:
        log.exception("Сведение не удалось")
        await message.answer(f"Не получилось: {_short(exc)}", reply_markup=MAIN_MENU)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@router.callback_query(F.data.startswith("ed:"))
async def on_edit(callback: CallbackQuery, state: FSMContext) -> None:
    uid = callback.from_user.id
    project = _load_project(uid)
    if not project:
        await callback.answer("Сначала сделайте бит: /start → 🎧 Только бит", show_alert=True)
        return
    action = callback.data[3:]

    if action == "struct":
        await callback.message.edit_reply_markup(reply_markup=_structure_kb())
        await callback.answer()
        return
    if action == "swapmenu":
        await callback.message.edit_reply_markup(reply_markup=_swap_kb(project))
        await callback.answer("Выберите дорожку — семпл заменится только у неё.")
        return
    if action == "menu":
        await callback.message.edit_reply_markup(reply_markup=_result_kb(bool(project.get("structure"))))
        await callback.answer()
        return

    if action.startswith("swap:"):
        key = action.split(":", 1)[1]
        labels = dict(SWAP_LABELS)
        if key not in labels:
            await callback.answer()
            return
        n = samplebank.swap_count(key)
        if n <= 1:
            await callback.answer("Для этой дорожки других семплов нет.", show_alert=True)
            return
        picks = dict(project.get("picks") or {})
        try:
            cur = int(picks.get(key, 0)) % n
        except (TypeError, ValueError):
            cur = 0
        picks[key] = (cur + 1) % n
        project["picks"] = picks
        _save_project(uid, project)
        await callback.answer(f"{labels[key]}: семпл {picks[key] + 1}/{n}")
        await _render_and_send(uid, project, callback.message, prefix="🎛")
        return

    if action == "variant":
        project["seed"] = int(project.get("seed") or 0) + 1
        project.pop("picks", None)  # новый вариант — заново случайные семплы
    elif action in ("bpm+", "bpm-"):
        cur = int(project.get("bpm") or 100)
        project["bpm"] = min(200, cur + 5) if action == "bpm+" else max(60, cur - 5)
    elif action in ("len+", "len-"):
        if project.get("structure"):
            await callback.answer(
                "Длина задаётся секциями. Выберите «🔁 Луп», чтобы менять длину вручную.",
                show_alert=True,
            )
            return
        cur = int(project.get("length_s") or settings.default_length_s)
        project["length_s"] = min(120, cur + 8) if action == "len+" else max(5, cur - 8)
    elif action.startswith("set:"):
        key = action.split(":", 1)[1]
        if key == "loop":
            project["structure"] = None
        else:
            preset = beats.STRUCTURE_PRESETS.get(key)
            if not preset:
                await callback.answer()
                return
            project["structure"] = list(preset)
    elif action == "split":
        await _split_sections(callback, project)
        return
    elif action == "flp":
        await _send_fl_project(callback, project)
        return
    else:
        await callback.answer()
        return

    await callback.answer("Пересобираю…")
    _save_project(uid, project)
    await _render_and_send(uid, project, callback.message)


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
