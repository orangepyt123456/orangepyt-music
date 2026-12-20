from __future__ import annotations

import math
import os
import random
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mido
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import ProjectConfig

BLACK_PCS = {1, 3, 6, 8, 10}
BLACK_OFFSET_RATIO = {1: -0.07, 3: +0.07, 6: -0.09, 8: 0.00, 10: +0.09}

RH_BODY = (46, 200, 255)
RH_CORE = (228, 252, 255)
RH_KEY  = (42, 195, 255)

LH_BODY = (22, 138, 255)
LH_CORE = (172, 232, 255)
LH_KEY  = (26, 138, 248)


@dataclass
class VideoJobSpec:
    midi_path: str
    audio_path: str
    out_video_path: str
    ffmpeg_path: str
    width: int = 1920
    height: int = 1080
    fps: int = 60
    duration: float = 10.0
    audio_offset: float = 0.014
    scroll_speed: float = 295.0
    title: str = "Piano Solo"
    subtitle: str = "Concert Grand Piano"
    credit_line: str = "orangepyt-music  ·  Yamaha C5 Concert Grand"
    fallboard_emblem: str = "Yamaha C5"
    split_midi: int = 60
    workers: int = 6
    crf: int = 18
    preset: str = "medium"
    audio_bitrate: str = "256k"


def _load_font(candidates: List[str], size: int) -> ImageFont.ImageFont:
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _load_midi_for_video(midi_path: str, audio_offset: float, duration: float):
    mid = mido.MidiFile(midi_path)
    merged = mido.merge_tracks(mid.tracks)
    tempo = 500000
    tpb = mid.ticks_per_beat
    t = 0.0
    active: Dict[int, Tuple[float, int]] = {}
    notes = []
    pedals = []
    for msg in merged:
        if msg.time:
            t += mido.tick2second(msg.time, tpb, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            if getattr(msg, "channel", 0) == 9:
                continue
            if not (21 <= msg.note <= 108):
                continue
            if msg.note in active:
                on_t, vel = active.pop(msg.note)
                notes.append((on_t + audio_offset, t + audio_offset, msg.note, vel))
            active[msg.note] = (t, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in active:
                on_t, vel = active.pop(msg.note)
                notes.append((on_t + audio_offset, max(on_t + 0.05, t) + audio_offset, msg.note, vel))
        elif msg.type == "control_change" and msg.control == 64:
            pedals.append((t + audio_offset, msg.value))
    for pitch, (on_t, vel) in active.items():
        notes.append((on_t + audio_offset, max(on_t + 0.1, duration - 1.0), pitch, vel))
    notes.sort(key=lambda x: (x[0], x[2]))
    return notes, pedals


def _build_key_geometry(kb_x0: int, kb_w: int):
    white_midis = [m for m in range(21, 109) if (m % 12) not in BLACK_PCS]
    white_idx = {m: i for i, m in enumerate(white_midis)}
    wk_w_f = kb_w / 52.0
    bk_w = int(round(wk_w_f * 0.60))
    geom = {}
    for m in range(21, 109):
        pc = m % 12
        if pc not in BLACK_PCS:
            i = white_idx[m]
            x0 = kb_x0 + int(round(i * wk_w_f))
            x1 = kb_x0 + int(round((i + 1) * wk_w_f))
            geom[m] = {"is_black": False, "x0": x0, "x1": x1, "w": x1 - x0, "cx": 0.5 * (x0 + x1)}
        else:
            i_left = white_idx[m - 1]
            seam_x = kb_x0 + (i_left + 1) * wk_w_f
            cx = seam_x + BLACK_OFFSET_RATIO[pc] * wk_w_f
            x0 = int(round(cx - bk_w / 2.0))
            x1 = x0 + bk_w
            geom[m] = {"is_black": True, "x0": x0, "x1": x1, "w": bk_w, "cx": cx}
    return geom, white_midis


def _make_white_key_sprite(w: int, h: int, pressed: float = 0.0, glow_color_rgb=None, glow_strength: float = 0.0):
    drop = int(round(pressed * 5.0))
    lip_h = max(11, int(round(21 - pressed * 7.0)))
    top_h = h - lip_h

    img = np.zeros((h, w, 3), dtype=np.float32)
    ys = np.linspace(0.0, 1.0, top_h, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    base_r = 236.0 + 16.0 * np.sin(ys * math.pi * 0.85) - 7.0 * (ys ** 2)
    base_g = 232.0 + 17.0 * np.sin(ys * math.pi * 0.85) - 8.0 * (ys ** 2)
    base_b = 223.0 + 18.0 * np.sin(ys * math.pi * 0.85) - 10.0 * (ys ** 2)

    crown = 1.0 - 0.048 * ((xs - 0.48) * 2.0) ** 2
    bevel = np.ones((1, w), dtype=np.float32)
    if w >= 6:
        bevel[0, 0] = 0.40
        bevel[0, 1] = 1.04
        bevel[0, -1] = 0.52
        bevel[0, -2] = 0.90

    ao_len = min(top_h, 22 + int(pressed * 10))
    ao = np.ones((top_h, 1), dtype=np.float32)
    ao[:ao_len, 0] = 0.46 + 0.54 * (np.linspace(0.0, 1.0, ao_len) ** 0.72)

    felt_tint = np.zeros((top_h, 1, 3), dtype=np.float32)
    f_len = min(top_h, 8)
    felt_tint[:f_len, 0, 0] = np.linspace(20.0, 0.0, f_len)

    dep_darken = 1.0 - 0.14 * pressed
    side_recess = np.ones((1, w), dtype=np.float32)
    if pressed > 0.05 and w >= 10:
        ramp = np.linspace(0.0, 1.0, 5)
        side_recess[0, 1:6] = 1.0 - pressed * 0.25 * (1.0 - ramp)
        side_recess[0, -6:-1] = 1.0 - pressed * 0.28 * ramp

    top_face = np.stack([
        base_r * crown * bevel * ao * dep_darken * side_recess,
        base_g * crown * bevel * ao * dep_darken * side_recess,
        base_b * crown * bevel * ao * dep_darken * side_recess,
    ], axis=-1) + felt_tint
    if top_h >= 4:
        top_face[-2:, 1:-1, :] *= 1.05
    img[:top_h, :, :] = top_face

    yl = np.linspace(0.0, 1.0, lip_h, dtype=np.float32)[:, None]
    lip_shade = (0.78 - 0.30 * yl) * (1.0 - 0.12 * pressed)
    lip_face = np.stack([
        224.0 * lip_shade * bevel,
        219.0 * lip_shade * bevel,
        210.0 * lip_shade * bevel,
    ], axis=-1)
    if lip_h >= 4:
        lip_face[-3:, :, :] *= np.array([0.45, 0.30, 0.18])[:, None, None]
    img[top_h:, :, :] = lip_face

    if glow_strength > 0.01 and glow_color_rgb is not None:
        g_col = np.array(glow_color_rgb, dtype=np.float32)[None, None, :]
        y_all = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        grad_mask = (0.95 - 0.32 * (y_all ** 1.15))[:, :, None]
        alpha = np.clip(glow_strength * 0.75 * grad_mask, 0.0, 0.85)
        gap_mask = np.ones((1, w, 1), dtype=np.float32)
        gap_mask[0, 0, 0] = 0.25
        gap_mask[0, -1, 0] = 0.30
        alpha = alpha * gap_mask
        img = img * (1.0 - alpha) + g_col * alpha
        b_len = min(h, 46)
        bloom_y = (1.0 - np.linspace(0.0, 1.0, b_len, dtype=np.float32)) ** 2.0
        img[:b_len, 1:-1, :] += glow_strength * 105.0 * bloom_y[:, None, None] * np.array([0.72, 0.94, 1.0])[None, None, :]

    if drop > 0:
        shifted = np.zeros_like(img)
        shifted[drop:, :, :] = img[:h - drop, :, :]
        shifted[:drop, :, :] = np.array([22.0, 12.0, 14.0], dtype=np.float32)
        img = shifted

    return np.clip(img, 0, 255).astype(np.uint8)


def _make_black_key_sprite(w: int, h: int, pressed: float = 0.0, glow_color_rgb=None, glow_strength: float = 0.0):
    drop = int(round(pressed * 4.0))
    ramp_h = max(16, int(round(24 - pressed * 5.0)))
    top_h = h - ramp_h
    side_w = max(3, int(round(w * 0.19)))

    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = 19.0
    img[:, :, 1] = 20.0
    img[:, :, 2] = 22.0

    ys_t = np.linspace(0.0, 1.0, top_h, dtype=np.float32)[:, None]
    lx = np.linspace(0.0, 1.0, side_w, dtype=np.float32)[None, :]
    left_val = 14.0 + 30.0 * (lx ** 1.4) * (0.65 + 0.35 * ys_t)
    img[:top_h, :side_w, 0] = left_val * 0.98
    img[:top_h, :side_w, 1] = left_val * 1.04
    img[:top_h, :side_w, 2] = left_val * 1.12

    rx = np.linspace(1.0, 0.0, side_w, dtype=np.float32)[None, :]
    right_val = 7.0 + 14.0 * (rx ** 1.5)
    img[:top_h, w - side_w:, 0] = right_val
    img[:top_h, w - side_w:, 1] = right_val
    img[:top_h, w - side_w:, 2] = right_val * 1.05

    cw = w - 2 * side_w
    if cw > 0:
        cx = np.linspace(-1.0, 1.0, cw, dtype=np.float32)[None, :]
        sheen = 28.0 + 26.0 * (ys_t ** 1.3) + 16.0 * np.exp(-((ys_t - 0.78) / 0.20) ** 2)
        crown_h = 1.0 - 0.12 * (cx ** 2)
        val = sheen * crown_h * (1.0 - 0.16 * pressed)
        img[:top_h, side_w:w - side_w, 0] = val * 0.98
        img[:top_h, side_w:w - side_w, 1] = val * 1.05
        img[:top_h, side_w:w - side_w, 2] = val * 1.15
        if top_h >= 4:
            img[top_h - 3:top_h, side_w:w - side_w, 0] += 30.0
            img[top_h - 3:top_h, side_w:w - side_w, 1] += 34.0
            img[top_h - 3:top_h, side_w:w - side_w, 2] += 38.0

    yr = np.linspace(0.0, 1.0, ramp_h, dtype=np.float32)[:, None]
    xr = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    ramp_val = (58.0 * ((1.0 - yr) ** 1.45) + 12.0) * (1.0 - 0.35 * (xr ** 2))
    img[top_h:, :, 0] = ramp_val * 0.98
    img[top_h:, :, 1] = ramp_val * 1.06
    img[top_h:, :, 2] = ramp_val * 1.16

    img[:, 0, :] *= 0.42
    img[:, -1, :] *= 0.42
    img[-1, :, :] *= 0.35

    if glow_strength > 0.01 and glow_color_rgb is not None:
        g_col = np.array(glow_color_rgb, dtype=np.float32)[None, None, :]
        y_all = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        body_mask = (0.90 - 0.20 * y_all)[:, :, None]
        alpha = np.clip(glow_strength * 0.80 * body_mask, 0.0, 0.88)
        spec_keep = np.clip((img - 20.0) * 0.7, 0, 80)
        img = img * (1.0 - alpha) + g_col * alpha + spec_keep * 0.35
        if top_h >= 4:
            img[top_h - 3:top_h + 2, 2:-2, :] += glow_strength * 92.0 * np.array([0.70, 0.92, 1.0])[None, None, :]
        b_len = min(h, 30)
        by = (1.0 - np.linspace(0.0, 1.0, b_len, dtype=np.float32)) ** 1.8
        img[:b_len, 1:-1, :] += glow_strength * 100.0 * by[:, None, None] * np.array([0.75, 0.94, 1.0])[None, None, :]

    if drop > 0:
        shifted = np.zeros_like(img)
        shifted[drop:, :, :] = img[:h - drop, :, :]
        shifted[:drop, :, :] = np.array([16.0, 9.0, 10.0], dtype=np.float32)
        img = shifted

    return np.clip(img, 0, 255).astype(np.uint8)


_G: Dict = {}


def _init_worker(job: VideoJobSpec) -> None:
    W, H = job.width, job.height
    FPS = job.fps
    total_frames = max(1, int(round(job.duration * FPS)))

    fallboard_top = int(round(H * 736 / 1080))
    fallboard_bot = int(round(H * 786 / 1080))
    felt_top = fallboard_bot
    felt_bot = felt_top + max(6, int(round(H * 10 / 1080)))
    key_top = felt_bot
    key_bot = int(round(H * 1044 / 1080))
    cheek_w = int(round(W * 34 / 1920))
    kb_x0, kb_x1 = cheek_w, W - cheek_w
    kb_w = kb_x1 - kb_x0
    white_h = key_bot - key_top
    black_h = int(white_h * 0.625)
    y_hit = fallboard_top

    notes, pedals = _load_midi_for_video(job.midi_path, job.audio_offset, job.duration)
    geom, white_midis = _build_key_geometry(kb_x0, kb_w)
    black_midis = [m for m in range(21, 109) if geom[m]["is_black"]]

    # Build static studio stage
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    ys = np.linspace(0.0, 1.0, fallboard_top, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    vignette = 1.0 - 0.32 * (xs ** 2)
    bg[:fallboard_top, :, 0] = np.clip((3.0 + 5.0 * (ys ** 1.6)) * vignette, 0, 255)
    bg[:fallboard_top, :, 1] = np.clip((5.0 + 10.0 * (ys ** 1.6)) * vignette, 0, 255)
    bg[:fallboard_top, :, 2] = np.clip((10.0 + 19.0 * (ys ** 1.6)) * vignette, 0, 255)

    for cm in range(24, 109, 12):
        cx = geom[cm]["x0"]
        bg[:fallboard_top, cx:cx + 1, 0] = np.clip(bg[:fallboard_top, cx:cx + 1, 0].astype(np.int32) + 7, 0, 255)
        bg[:fallboard_top, cx:cx + 1, 1] = np.clip(bg[:fallboard_top, cx:cx + 1, 1].astype(np.int32) + 9, 0, 255)
        bg[:fallboard_top, cx:cx + 1, 2] = np.clip(bg[:fallboard_top, cx:cx + 1, 2].astype(np.int32) + 13, 0, 255)

    fh = fallboard_bot - fallboard_top
    fy = np.linspace(0.0, 1.0, fh, dtype=np.float32)[:, None]
    fb = np.zeros((fh, W, 3), dtype=np.float32)
    fb[:, :, 0] = 14.0 + 7.0 * (1.0 - fy)
    fb[:, :, 1] = 14.0 + 8.0 * (1.0 - fy)
    fb[:, :, 2] = 16.0 + 10.0 * (1.0 - fy)
    fb[0, :, :] = [40, 46, 54]
    fb[1, :, :] = [64, 72, 82]
    fb[2, :, :] = [36, 40, 46]
    fb[-2:, :, :] = [5, 5, 6]
    bg[fallboard_top:fallboard_bot, :, :] = np.clip(fb, 0, 255).astype(np.uint8)

    if job.fallboard_emblem:
        fb_pil = Image.fromarray(bg[fallboard_top:fallboard_bot])
        draw = ImageDraw.Draw(fb_pil)
        emblem_font = _load_font([
            r"C:\Windows\Fonts\georgiai.ttf",
            "/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
        ], max(14, int(round(19 * H / 1080))))
        bb = draw.textbbox((0, 0), job.fallboard_emblem, font=emblem_font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        draw.text(((W - tw) // 2, (fh - th) // 2 - 2), job.fallboard_emblem, fill=(148, 128, 92), font=emblem_font)
        bg[fallboard_top:fallboard_bot] = np.array(fb_pil)

    flh = felt_bot - felt_top
    felt = np.zeros((flh, kb_w, 3), dtype=np.float32)
    f_prof = np.sin(np.linspace(0.0, math.pi, flh, dtype=np.float32))[:, None]
    rng_f = np.random.RandomState(42)
    weave = rng_f.uniform(-6.0, 6.0, size=(flh, kb_w))
    felt[:, :, 0] = np.clip(54.0 + 98.0 * f_prof + weave, 20, 175)
    felt[:, :, 1] = np.clip(8.0 + 12.0 * f_prof + weave * 0.3, 3, 35)
    felt[:, :, 2] = np.clip(12.0 + 14.0 * f_prof + weave * 0.3, 4, 40)
    bg[felt_top:felt_bot, kb_x0:kb_x1, :] = felt.astype(np.uint8)

    ch_h = H - felt_top
    cx_l = np.linspace(0.0, 1.0, cheek_w, dtype=np.float32)[None, :]
    cheek_l = np.zeros((ch_h, cheek_w, 3), dtype=np.float32)
    spec_l = 12.0 + 26.0 * np.exp(-((cx_l - 0.78) / 0.16) ** 2)
    cheek_l[:, :, 0] = spec_l * 0.96
    cheek_l[:, :, 1] = spec_l
    cheek_l[:, :, 2] = spec_l * 1.10
    cheek_l[:, -2:, :] = [5, 5, 5]
    bg[felt_top:H, 0:cheek_w, :] = np.clip(cheek_l, 0, 255).astype(np.uint8)
    bg[felt_top:H, W - cheek_w:W, :] = np.clip(cheek_l[:, ::-1, :], 0, 255).astype(np.uint8)

    ks_h = H - key_bot
    ksy = np.linspace(0.0, 1.0, ks_h, dtype=np.float32)[:, None]
    ks = np.zeros((ks_h, kb_w, 3), dtype=np.float32)
    ks_v = 6.0 + 26.0 * np.exp(-((ksy - 0.34) / 0.22) ** 2)
    ks[:, :, 0] = ks_v * 0.95
    ks[:, :, 1] = ks_v * 1.02
    ks[:, :, 2] = ks_v * 1.12
    ks[0:3, :, :] = [4, 4, 4]
    if ks_h > 4:
        ks[4, :, :] = [32, 35, 38]
    bg[key_bot:H, kb_x0:kb_x1, :] = np.clip(ks, 0, 255).astype(np.uint8)

    n_lvl = 10
    w_cache = {}
    for ww in sorted({geom[m]["w"] for m in white_midis}):
        w_cache[(ww, 0, 0)] = _make_white_key_sprite(ww, white_h, 0.0)
        for is_rh in (0, 1):
            col = RH_KEY if is_rh else LH_KEY
            for lvl in range(1, n_lvl + 1):
                u = lvl / n_lvl
                w_cache[(ww, is_rh, lvl)] = _make_white_key_sprite(ww, white_h, pressed=u, glow_color_rgb=col, glow_strength=u)

    b_cache = {}
    for bw in sorted({geom[m]["w"] for m in black_midis}):
        b_cache[(bw, 0, 0)] = _make_black_key_sprite(bw, black_h, 0.0)
        for is_rh in (0, 1):
            col = RH_KEY if is_rh else LH_KEY
            for lvl in range(1, n_lvl + 1):
                u = lvl / n_lvl
                b_cache[(bw, is_rh, lvl)] = _make_black_key_sprite(bw, black_h, pressed=u, glow_color_rgb=col, glow_strength=u)

    kb_rest_white = bg[key_top:key_bot, :, :].copy()
    for m in white_midis:
        g = geom[m]
        kb_rest_white[:, g["x0"]:g["x1"], :] = w_cache[(g["w"], 0, 0)]

    # Opening title overlay
    pil_t = Image.new("RGBA", (W, 240), (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(pil_t)
    f_cn = _load_font([r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\msyhbd.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"], 58)
    f_en = _load_font([r"C:\Windows\Fonts\georgiai.ttf", r"C:\Windows\Fonts\msyh.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf"], 26)
    f_au = _load_font([r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"], 22)

    def draw_c(y, text, font, fill):
        if not text:
            return
        bb = tdraw.textbbox((0, 0), text, font=font)
        x = (W - (bb[2] - bb[0])) // 2
        tdraw.text((x, y + 3), text, font=font, fill=(10, 35, 70, 180))
        tdraw.text((x, y), text, font=font, fill=fill)

    draw_c(30, job.title, f_cn, (238, 248, 255, 255))
    draw_c(104, job.subtitle, f_en, (165, 224, 255, 235))
    draw_c(148, job.credit_line, f_au, (180, 210, 238, 215))
    t_arr = np.array(pil_t)

    pedal_env = np.zeros(total_frames, dtype=np.float32)
    p_idx, cur_p = 0, 0.0
    for fi in range(total_frames):
        t = fi / FPS
        while p_idx < len(pedals) and pedals[p_idx][0] <= t:
            cur_p = pedals[p_idx][1] / 127.0
            p_idx += 1
        pedal_env[fi] = cur_p

    rng = random.Random(2026)
    sparks = []
    for on_t, off_t, midi, vel in notes:
        cx = geom[midi]["cx"]
        vnorm = max(0.0, min(1.0, (vel - 28.0) / 80.0))
        is_rh = midi >= job.split_midi
        n_sp = 3 + int(round(vnorm * 6))
        for _ in range(n_sp):
            life = rng.uniform(0.70, 1.45)
            x0 = cx + rng.uniform(-12.0, 12.0)
            vx = rng.uniform(-28.0, 28.0)
            vy0 = rng.uniform(65.0, 165.0) * (0.75 + 0.5 * vnorm)
            sz = rng.choice([2, 2, 3, 3])
            br = (0.65 + 0.35 * vnorm) * rng.uniform(0.75, 1.0)
            sparks.append((on_t, life, x0, vx, vy0, sz, br, is_rh))
    sparks.sort(key=lambda s: s[0])

    _G.clear()
    _G.update({
        "job": job,
        "W": W, "H": H, "FPS": FPS, "total_frames": total_frames,
        "fallboard_top": fallboard_top, "fallboard_bot": fallboard_bot,
        "key_top": key_top, "key_bot": key_bot,
        "kb_x0": kb_x0, "kb_x1": kb_x1,
        "white_h": white_h, "black_h": black_h, "y_hit": y_hit,
        "notes": notes,
        "note_starts": np.array([x[0] for x in notes], dtype=np.float64),
        "sparks": sparks,
        "spark_starts": np.array([x[0] for x in sparks], dtype=np.float64),
        "geom": geom,
        "white_midis": white_midis,
        "black_midis": black_midis,
        "bg_static": bg,
        "bg_top_u16": bg[:y_hit].astype(np.uint16),
        "kb_rest_white": kb_rest_white,
        "w_cache": w_cache,
        "b_cache": b_cache,
        "n_lvl": n_lvl,
        "title_rgb": t_arr[:, :, :3].astype(np.float32),
        "title_alpha": (t_arr[:, :, 3:4].astype(np.float32)) / 255.0,
        "pedal_env": pedal_env,
        "blur_tight": ImageFilter.GaussianBlur(radius=3.0),
        "blur_wide": ImageFilter.GaussianBlur(radius=10.5),
        "blur_refl": ImageFilter.GaussianBlur(radius=4.0),
        "fh": fh,
        "refl_grad": np.linspace(0.46, 0.20, fh, dtype=np.float32)[:, None, None],
        "fb_base_f": bg[fallboard_top:fallboard_bot].astype(np.float32),
        "lookahead": y_hit / job.scroll_speed + 0.15,
    })


def _draw_black_shadow(kb_buf, x0: int, x1: int, bh: int, pressed: float, kb_x0: int, kb_x1: int, white_h: int) -> None:
    off_x = int(round(6 - pressed * 3.5))
    off_y = int(round(8 - pressed * 4.5))
    sx0 = max(kb_x0, x0 + 2)
    sx1 = min(kb_x1, x1 + off_x)
    sy1 = min(white_h, bh + off_y)
    if sx1 <= sx0 or sy1 <= 0:
        return
    sh_alpha = 0.34 - 0.10 * pressed
    rx0 = max(kb_x0, x1)
    rx1 = min(kb_x1, x1 + off_x)
    if rx1 > rx0:
        ramp = (1.0 - sh_alpha * np.linspace(1.0, 0.0, rx1 - rx0, dtype=np.float32))[None, :, None]
        kb_buf[0:sy1, rx0:rx1, :] = (kb_buf[0:sy1, rx0:rx1, :] * ramp).astype(np.uint8)
    if sy1 > bh:
        ramp_y = (1.0 - (sh_alpha * 1.1) * np.linspace(1.0, 0.0, sy1 - bh, dtype=np.float32))[:, None, None]
        ex = min(kb_x1, x1 + 2)
        kb_buf[bh:sy1, sx0:ex, :] = (kb_buf[bh:sy1, sx0:ex, :] * ramp_y).astype(np.uint8)


def _render_single_frame(fi: int) -> bytes:
    G = _G
    job: VideoJobSpec = G["job"]
    W, FPS = G["W"], G["FPS"]
    y_hit = G["y_hit"]
    t = fi / FPS

    notes = G["notes"]
    geom = G["geom"]
    frame = G["bg_static"].copy()

    wf_pil = Image.new("RGB", (W, y_hit), (0, 0, 0))
    wf_draw = ImageDraw.Draw(wf_pil)

    i_hi = int(np.searchsorted(G["note_starts"], t + G["lookahead"], side="right"))
    i_lo = int(np.searchsorted(G["note_starts"], t - 8.5, side="left"))

    key_state = {}
    active_tips = []

    for idx in range(i_lo, i_hi):
        on_t, off_t, midi, vel = notes[idx]
        if off_t < t - 0.14:
            continue
        g = geom[midi]
        is_rh = 1 if midi >= job.split_midi else 0
        vnorm = max(0.0, min(1.0, (vel - 28.0) / 80.0))
        body_col = RH_BODY if is_rh else LH_BODY
        core_col = RH_CORE if is_rh else LH_CORE

        y_bot_f = y_hit - (on_t - t) * job.scroll_speed
        y_top_f = y_hit - (off_t - t) * job.scroll_speed

        if y_bot_f > 0 and y_top_f < y_hit:
            yb = int(round(min(y_hit, y_bot_f)))
            yt = int(round(max(0, y_top_f + 2.0)))
            if yb - yt >= 2:
                pad = 2 if g["is_black"] else 4
                x0, x1 = g["x0"] + pad, g["x1"] - pad
                if x1 - x0 >= 4:
                    bw, bh = x1 - x0, yb - yt
                    bright = 0.74 + 0.34 * vnorm
                    bar_b = tuple(int(min(255, c * bright)) for c in body_col)
                    bar_c = tuple(int(min(255, c * bright)) for c in core_col)
                    rad = min(6, bw // 2, bh // 2)
                    wf_draw.rounded_rectangle([x0, yt, x1, yb], radius=rad, fill=bar_b)
                    inset = max(2, bw // 4)
                    if x1 - inset > x0 + inset and yb - 3 > yt + 3:
                        wf_draw.rounded_rectangle([x0 + inset, yt + 3, x1 - inset, yb - 3], radius=max(1, rad - 2), fill=bar_c)
                    if on_t <= t <= off_t:
                        active_tips.append((x0, x1, yb, min(bh, 28)))

        if on_t <= t <= off_t + 0.12:
            if t <= off_t:
                att = min(1.0, (t - on_t) / 0.020)
                press = att * (0.70 + 0.30 * vnorm)
            else:
                rel = max(0.0, 1.0 - (t - off_t) / 0.11)
                press = (rel ** 1.6) * (0.70 + 0.30 * vnorm)
            dt_hit = t - on_t
            flash = math.exp(-dt_hit / 0.10) * (0.72 + 0.45 * vnorm) if 0.0 <= dt_hit < 0.38 else 0.0
            prev = key_state.get(midi)
            if prev is None or press > prev[0]:
                key_state[midi] = (press, is_rh, max(flash, prev[2] if prev else 0.0))
            elif flash > prev[2]:
                key_state[midi] = (prev[0], prev[1], flash)

    fx_pil = Image.new("RGB", (W, y_hit), (0, 0, 0))
    fx_draw = ImageDraw.Draw(fx_pil)
    flare_pil = Image.new("RGB", (W, y_hit), (0, 0, 0))
    flare_draw = ImageDraw.Draw(flare_pil)

    for midi, (pr, is_rh, flash) in key_state.items():
        if flash > 0.04:
            cx = int(round(geom[midi]["cx"]))
            r_out = int(round(16 + 24 * flash))
            r_in = int(round(5 + 7 * flash))
            c_out = (int(min(255, 90 * flash)), int(min(255, 215 * flash)), int(min(255, 255 * flash)))
            c_in = (int(min(255, 235 * flash)), int(min(255, 250 * flash)), int(min(255, 255 * flash)))
            flare_draw.ellipse([cx - r_out, y_hit - 2 - r_out, cx + r_out, y_hit - 2 + r_out], fill=c_out)
            flare_draw.ellipse([cx - r_in, y_hit - 2 - r_in, cx + r_in, y_hit - 2 + r_in], fill=c_in)

    sp_hi = int(np.searchsorted(G["spark_starts"], t, side="right"))
    sp_lo = int(np.searchsorted(G["spark_starts"], t - 1.5, side="left"))
    sparks = G["sparks"]
    for s_idx in range(sp_lo, sp_hi):
        st, life, x0, vx, vy0, sz, br, is_rh = sparks[s_idx]
        dt = t - st
        if dt < 0.0 or dt >= life:
            continue
        u = dt / life
        px = int(round(x0 + vx * dt + 7.0 * math.sin(dt * 4.5 + x0)))
        py = int(round(y_hit - 5 - vy0 * dt * (1.0 - 0.30 * u)))
        if 4 <= px < W - 4 and 4 <= py < y_hit - 4:
            fade = ((1.0 - u) ** 1.55) * br
            col = (int(min(255, (210 if is_rh else 135) * fade)), int(min(255, (242 if is_rh else 205) * fade)), int(min(255, 255 * fade)))
            fx_draw.ellipse([px - sz, py - sz, px + sz, py + sz], fill=col)

    wf_u16 = np.asarray(wf_pil, dtype=np.uint16)
    fx_u16 = np.asarray(fx_pil, dtype=np.uint16)
    fl_u16 = np.asarray(flare_pil, dtype=np.uint16)
    comb_src_u8 = np.minimum(255, wf_u16 + fx_u16 + fl_u16).astype(np.uint8)

    if active_tips:
        tip_boost = np.array([65, 82, 95], dtype=np.uint16)
        wf_u16 = wf_u16.copy()
        for x0, x1, yb, tip_h in active_tips:
            wf_u16[yb - tip_h:yb, x0:x1, :] += tip_boost

    small = Image.fromarray(comb_src_u8).resize((W // 4, y_hit // 4), Image.BILINEAR)
    bt = np.asarray(small.filter(G["blur_tight"]), dtype=np.uint16)
    bw = np.asarray(small.filter(G["blur_wide"]), dtype=np.uint16)
    b_comb = np.minimum(255, (bt * 4 + bw * 3) // 5).astype(np.uint8)
    bloom_u16 = np.asarray(Image.fromarray(b_comb).resize((W, y_hit), Image.BILINEAR), dtype=np.uint16)

    frame[:y_hit] = np.minimum(255, G["bg_top_u16"] + wf_u16 + fx_u16 + bloom_u16).astype(np.uint8)

    # Glossy fallboard real-time mirror reflection
    fh = G["fh"]
    fb_top, fb_bot = G["fallboard_top"], G["fallboard_bot"]
    refl_src = frame[fb_top - fh:fb_top][::-1]
    refl_blur = np.asarray(Image.fromarray(refl_src).filter(G["blur_refl"]), dtype=np.float32)
    frame[fb_top:fb_bot] = np.clip(G["fb_base_f"] + refl_blur * G["refl_grad"], 0, 255).astype(np.uint8)

    ped_val = G["pedal_env"][min(fi, G["total_frames"] - 1)]
    glow_line = 0.34 + 0.40 * ped_val
    line_col = (np.array([85.0, 195.0, 245.0], dtype=np.float32) * glow_line).astype(np.uint16)
    kb_x0, kb_x1 = G["kb_x0"], G["kb_x1"]
    frame[fb_top - 1:fb_top + 2, kb_x0:kb_x1] = np.minimum(
        255, frame[fb_top - 1:fb_top + 2, kb_x0:kb_x1].astype(np.uint16) + line_col[None, None, :]
    ).astype(np.uint8)

    # 3D 88-Key keyboard
    kb_buf = G["kb_rest_white"].copy()
    n_lvl = G["n_lvl"]
    w_cache, b_cache = G["w_cache"], G["b_cache"]
    black_h, white_h = G["black_h"], G["white_h"]

    for m in G["white_midis"]:
        st = key_state.get(m)
        if st is not None:
            pr, is_rh, _ = st
            lvl = max(1, min(n_lvl, int(round(pr * n_lvl))))
            g = geom[m]
            kb_buf[:, g["x0"]:g["x1"]] = w_cache[(g["w"], is_rh, lvl)]

    for m in G["black_midis"]:
        g = geom[m]
        st = key_state.get(m)
        pr = st[0] if st is not None else 0.0
        _draw_black_shadow(kb_buf, g["x0"], g["x1"], black_h, pr, kb_x0, kb_x1, white_h)

    for m in G["black_midis"]:
        g = geom[m]
        st = key_state.get(m)
        if st is not None:
            pr, is_rh, _ = st
            lvl = max(1, min(n_lvl, int(round(pr * n_lvl))))
            kb_buf[:black_h, g["x0"]:g["x1"]] = b_cache[(g["w"], is_rh, lvl)]
        else:
            kb_buf[:black_h, g["x0"]:g["x1"]] = b_cache[(g["w"], 0, 0)]

    frame[G["key_top"]:G["key_bot"]] = kb_buf

    # Subtle opening title (0.4s .. 6.4s)
    if 0.4 <= t <= 6.4:
        if t < 1.6:
            ta = (t - 0.4) / 1.2
        elif t <= 4.8:
            ta = 1.0
        else:
            ta = max(0.0, 1.0 - (t - 4.8) / 1.6)
        ta = ta * ta * (3.0 - 2.0 * ta)
        y0 = 44
        y1 = y0 + G["title_rgb"].shape[0]
        if y1 <= frame.shape[0]:
            a_eff = G["title_alpha"] * ta
            roi = frame[y0:y1].astype(np.float32)
            frame[y0:y1] = np.clip(roi * (1.0 - a_eff) + G["title_rgb"] * a_eff, 0, 255).astype(np.uint8)

    # Gentle ending fade-to-black
    fade_st = max(0.0, job.duration - 2.2)
    if t >= fade_st and job.duration > 3.0:
        fade_out = max(0.0, 1.0 - (t - fade_st) / 2.2)
        frame = (frame.astype(np.float32) * fade_out).astype(np.uint8)

    return frame.tobytes()


def _render_chunk(frame_indices: List[int]) -> List[bytes]:
    return [_render_single_frame(fi) for fi in frame_indices]


def probe_audio_duration(audio_path: Path, cfg: ProjectConfig) -> float:
    try:
        return float(sf.info(str(audio_path)).duration)
    except Exception:
        if not cfg.ffmpeg:
            raise
        ffprobe = cfg.ffmpeg.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        res = subprocess.run(
            [str(ffprobe), "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
            capture_output=True, text=True, check=True,
        )
        return float(res.stdout.strip())


def render_waterfall_preview(
    midi_path: Path,
    audio_path: Path,
    out_png_path: Path,
    cfg: ProjectConfig,
    at_sec: float = 2.5,
    title: str = "Piano Solo",
    subtitle: str = "Concert Grand Piano",
    credit_line: str = "orangepyt-music  ·  Yamaha C5 Concert Grand",
    fallboard_emblem: str = "Yamaha C5",
) -> Path:
    """Render a single preview PNG frame to quickly inspect title, fallboard emblem, and alignment."""
    dur = probe_audio_duration(audio_path, cfg)
    job = VideoJobSpec(
        midi_path=str(midi_path),
        audio_path=str(audio_path),
        out_video_path=str(out_png_path),
        ffmpeg_path=str(cfg.ffmpeg or ""),
        width=cfg.video_width,
        height=cfg.video_height,
        fps=cfg.video_fps,
        duration=dur,
        audio_offset=cfg.video_audio_offset_sec,
        scroll_speed=cfg.video_scroll_speed,
        title=title,
        subtitle=subtitle,
        credit_line=credit_line,
        fallboard_emblem=fallboard_emblem,
        split_midi=cfg.split_midi,
    )
    _init_worker(job)
    fi = min(max(0, int(round(at_sec * job.fps))), _G["total_frames"] - 1)
    raw = _render_single_frame(fi)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape((job.height, job.width, 3))
    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(str(out_png_path))
    print(f"[video] Saved preview frame ({at_sec:.2f}s): {out_png_path}", flush=True)
    return out_png_path


def render_waterfall_video(
    midi_path: Path,
    audio_path: Path,
    out_video_path: Path,
    cfg: ProjectConfig,
    title: str = "Piano Solo",
    subtitle: str = "Concert Grand Piano",
    credit_line: str = "orangepyt-music  ·  Yamaha C5 Concert Grand",
    fallboard_emblem: str = "Yamaha C5",
    workers: Optional[int] = None,
) -> Path:
    """Render a 1080p60 photorealistic 3D 88-key piano waterfall video with universal
    iOS / Android / WeChat compatible H.264 High@L4.2 yuv420p + AAC-LC 48kHz 256kbps + faststart.
    """
    if not cfg.ffmpeg:
        raise FileNotFoundError("FFmpeg not found. Install FFmpeg or set paths.ffmpeg / ORANGEPYT_FFMPEG.")

    dur = probe_audio_duration(audio_path, cfg)
    n_workers = max(1, workers or cfg.video_workers)
    job = VideoJobSpec(
        midi_path=str(midi_path),
        audio_path=str(audio_path),
        out_video_path=str(out_video_path),
        ffmpeg_path=str(cfg.ffmpeg),
        width=cfg.video_width,
        height=cfg.video_height,
        fps=cfg.video_fps,
        duration=dur,
        audio_offset=cfg.video_audio_offset_sec,
        scroll_speed=cfg.video_scroll_speed,
        title=title,
        subtitle=subtitle,
        credit_line=credit_line,
        fallboard_emblem=fallboard_emblem,
        split_midi=cfg.split_midi,
        workers=n_workers,
        crf=cfg.video_crf,
        preset=cfg.video_preset,
        audio_bitrate=cfg.video_audio_bitrate,
    )

    total_frames = max(1, int(round(dur * job.fps)))
    chunk_size = 12
    chunks = [list(range(i, min(total_frames, i + chunk_size))) for i in range(0, total_frames, chunk_size)]

    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(cfg.ffmpeg), "-y", "-loglevel", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{job.width}x{job.height}", "-r", str(job.fps),
        "-i", "pipe:0",
        "-i", str(audio_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", job.preset, "-crf", str(job.crf),
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level:v", "4.2",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-profile:a", "aac_low", "-b:a", job.audio_bitrate, "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        "-shortest",
        "-metadata", f"title={title}",
        "-metadata", f"artist={fallboard_emblem}",
        str(out_video_path),
    ]

    print(f"[video] Rendering {job.width}x{job.height}@{job.fps}fps ({total_frames} frames, {n_workers} workers) -> {out_video_path}", flush=True)
    t_start = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frames_done = 0
    try:
        if n_workers == 1:
            _init_worker(job)
            for ch in chunks:
                for fb in _render_chunk(ch):
                    proc.stdin.write(fb)
                frames_done += len(ch)
        else:
            with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(job,)) as ex:
                for batch in ex.map(_render_chunk, chunks):
                    for fb in batch:
                        proc.stdin.write(fb)
                    frames_done += len(batch)
                    if frames_done % 1200 < chunk_size or frames_done == total_frames:
                        el = time.time() - t_start
                        fps_real = frames_done / max(0.001, el)
                        eta = (total_frames - frames_done) / max(0.001, fps_real)
                        print(f"  Frame {frames_done}/{total_frames} ({100*frames_done/total_frames:5.1f}%) | {fps_real:5.1f} fps | ETA {eta:5.1f}s", flush=True)
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret}")
    except Exception:
        proc.kill()
        raise

    print(f"[video] Done in {time.time()-t_start:.1f}s -> {out_video_path} ({out_video_path.stat().st_size/1e6:.2f} MB)", flush=True)
    return out_video_path
