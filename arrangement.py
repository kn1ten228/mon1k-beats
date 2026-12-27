"""Рисунок-раскладка бита: дорожки, ноты и секции (PNG через Pillow)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BG = (17, 19, 29)
PANEL = (27, 30, 45)
GRID = (40, 44, 63)
GRID_BAR = (70, 76, 106)
TEXT = (236, 239, 250)
DIM = (148, 154, 180)

TRACK_COLORS = {
    "melody": (126, 222, 150),
    "chords": (122, 168, 250),
    "bass": (250, 170, 92),
    "kick": (240, 96, 118),
    "snare": (242, 190, 88),
    "clap": (200, 132, 242),
    "hat": (118, 218, 218),
    "open_hat": (88, 168, 200),
    "perc": (170, 196, 138),
}

SECTION_COLORS = {
    "интро": (74, 96, 140),
    "куплет": (56, 126, 138),
    "припев": (146, 72, 148),
    "бридж": (108, 90, 160),
    "аутро": (72, 82, 104),
}


def _font(size: int, bold: bool = False):
    base = Path(__file__).resolve().parent
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for cand in (
        base / "assets" / "fonts" / name,
        base / "assets" / name,
        Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf"),
    ):
        try:
            return ImageFont.truetype(str(cand), size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # старый Pillow
        return ImageFont.load_default()


def _fmt_time(sec: float) -> str:
    sec = int(round(max(0.0, sec)))
    return f"{sec // 60}:{sec % 60:02d}"


def render(info, out_path: Path) -> Path:
    """Рисует раскладку бита (info.arrangement) в PNG и сохраняет в out_path."""
    arr = getattr(info, "arrangement", None) or {}
    bars = max(1, int(arr.get("bars") or 1))
    sections = arr.get("sections") or []
    tracks = [t for t in (arr.get("tracks") or []) if t.get("events")]

    W = 1480
    LEFT = 132
    RIGHT = 22
    TOP = 16
    TITLE_H = 44
    SEC_H = 40 if sections else 0
    RULER_H = 22
    ROW_H = 50
    GAP = 8
    FOOT = 26

    grid_w = W - LEFT - RIGHT
    step_px = grid_w / (bars * 16)
    step_sec = info.duration_s / (bars * 16)
    bar_px = step_px * 16

    H = TOP + TITLE_H + SEC_H + RULER_H + len(tracks) * (ROW_H + GAP) + FOOT + 8
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    f_title = _font(21, bold=True)
    f_hdr = _font(12)
    f_lab = _font(13, bold=True)
    f_note = _font(11, bold=True)
    f_sec = _font(12, bold=True)

    title = f"mon1k beats  ·  {info.genre_title}  ·  {info.bpm} BPM  ·  {int(round(info.duration_s))} сек"
    d.text((LEFT, TOP), title, font=f_title, fill=TEXT)
    d.text((W - RIGHT, TOP + 7), f"{bars} такт.", font=f_hdr, fill=DIM, anchor="ra")

    y = TOP + TITLE_H
    if sections:
        for name, b0, b1 in sections:
            x0 = LEFT + b0 * bar_px
            x1 = LEFT + b1 * bar_px
            col = SECTION_COLORS.get(name, (84, 94, 124))
            d.rounded_rectangle([x0 + 1, y, x1 - 2, y + SEC_H - 10], radius=6, fill=col)
            label = f"{name}  {_fmt_time(b0 * 16 * step_sec)}"
            cy = y + (SEC_H - 10) / 2
            if d.textlength(label, font=f_sec) + 10 <= x1 - x0:
                d.text(((x0 + x1) / 2, cy), label, font=f_sec, fill=(242, 244, 255), anchor="mm")
            elif d.textlength(name, font=f_sec) + 6 <= x1 - x0:
                d.text(((x0 + x1) / 2, cy), name, font=f_sec, fill=(242, 244, 255), anchor="mm")
        y += SEC_H

    # линейка с номерами тактов
    for b in range(bars):
        x = LEFT + b * bar_px
        if bars <= 20 or b % 2 == 0:
            d.text((x + 3, y), str(b + 1), font=f_hdr, fill=DIM)
    d.line([(LEFT, y + RULER_H - 4), (W - RIGHT, y + RULER_H - 4)], fill=GRID_BAR, width=1)
    y += RULER_H

    for t in tracks:
        key = t["key"]
        col = TRACK_COLORS.get(key, (140, 150, 190))
        d.rounded_rectangle([8, y, W - 8, y + ROW_H], radius=8, fill=PANEL)
        d.text((16, y + ROW_H / 2), t["name"], font=f_lab, fill=TEXT, anchor="lm")
        for b in range(bars + 1):
            x = LEFT + b * bar_px
            d.line([(x, y + 4), (x, y + ROW_H - 4)], fill=GRID_BAR if b % 4 == 0 else GRID, width=1)
        by0 = y + 9
        by1 = y + ROW_H - 9
        for ev in t["events"]:
            step, dur, label = ev[0], ev[1], ev[2]
            x0 = LEFT + step * step_px
            w = max(3.0, dur * step_px - 1.5)
            d.rounded_rectangle([x0, by0, x0 + w, by1], radius=3, fill=col)
            if label:
                tw = d.textlength(label, font=f_note)
                if w >= tw + 6:
                    d.text((x0 + w / 2, (by0 + by1) / 2), label, font=f_note, fill=(15, 17, 26), anchor="mm")
        y += ROW_H + GAP

    prompt = (arr.get("prompt") or "").strip().replace("\n", " ")
    if prompt:
        max_w = W - 32
        full = prompt
        while prompt and d.textlength(prompt + "…", font=f_hdr) > max_w:
            prompt = prompt[:-2]
        if prompt != full:
            prompt += "…"
        d.text((16, H - FOOT + 4), prompt, font=f_hdr, fill=DIM)

    img.save(out_path, "PNG", optimize=True)
    return out_path
