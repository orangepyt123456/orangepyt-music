from __future__ import annotations

import lzma
import os
import shutil
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from .config import ProjectConfig


@dataclass(frozen=True)
class InstrumentPreset:
    """Defines a piano style or solo instrument preset: SoundFont priority, GM program,
    velocity sculpting, FluidSynth reverb, FFmpeg tonal mastering chain, and fallboard emblem.
    """
    id: str
    name_zh: str
    name_en: str
    category: str  # "piano" | "solo" | "gm"
    description: str
    sf2_patterns: Tuple[str, ...]
    fallback_sf2_patterns: Tuple[str, ...]
    gm_program: int
    gm_bank: int = 0
    velocity_scale: float = 1.0
    velocity_bias: int = 0
    velocity_min: int = 20
    velocity_max: int = 122
    gain: float = 0.75
    reverb_room: float = 0.62
    reverb_damp: float = 0.45
    reverb_width: float = 0.88
    reverb_level: float = 0.38
    chorus_enabled: bool = False
    ffmpeg_fx: str = (
        "highpass=f=28,"
        "equalizer=f=160:t=q:w=1.0:g=1.4,"
        "equalizer=f=420:t=q:w=1.4:g=-1.2,"
        "equalizer=f=2400:t=q:w=1.2:g=1.0,"
        "highshelf=f=7500:g=1.6,"
        "extrastereo=m=1.06"
    )
    fallboard_emblem: str = "Yamaha C5"


# ==============================================================================
# CURATED OPEN-SOURCE ASSET CATALOG (Auto-downloadable via `orangepyt-music setup`)
# ==============================================================================
SOUNDFONT_CATALOG: Dict[str, Dict[str, str]] = {
    "bytedance_model": {
        "name": "ByteDance High-Resolution Piano Transcription (Note F1 96.77%, Pedal F1 91.86%)",
        "url": "https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1",
        "target_subdir": "models",
        "filename": "note_F1=0.9677_pedal_F1=0.9186.pth",
        "size_hint": "~172 MB",
    },
    "salamander_v3": {
        "name": "Salamander Grand Piano V3 (Yamaha C5 Concert Grand, 16 velocity layers, CC-BY-3.0)",
        "url": "https://freepats.zenvoid.org/Piano/SalamanderGrandPiano/SalamanderGrandPiano-SF2-V3+20200602.tar.xz",
        "target_subdir": "soundfonts",
        "filename": "SalamanderGrandPiano-SF2-V3+20200602.tar.xz",
        "extracted_glob": "*SalamanderGrandPiano*.sf2",
        "size_hint": "~310 MB archive (~1.26 GB extracted)",
    },
    "generaluser_gs": {
        "name": "GeneralUser GS v1.471 (128 GM Instruments + Drum Kits: Rhodes, Strings, Cello, Guitar, Music Box, etc.)",
        "url": "https://github.com/mrbumpy409/GeneralUser-GS/raw/main/GeneralUser-GS.sf2",
        "target_subdir": "soundfonts",
        "filename": "GeneralUser-GS.sf2",
        "size_hint": "~31 MB",
    },
    "fluidsynth_win64": {
        "name": "FluidSynth v2.6.4 Portable (Windows x64)",
        "url": "https://github.com/FluidSynth/fluidsynth/releases/download/v2.6.4/fluidsynth-v2.6.4-win10-x64-cpp11.zip",
        "target_subdir": "bin/fluidsynth",
        "filename": "fluidsynth-v2.6.4-win10-x64-cpp11.zip",
        "size_hint": "~10 MB",
    },
}


# ==============================================================================
# INSTRUMENT & PIANO STYLE PRESETS
# ==============================================================================
_SALAMANDER = ("*Salamander*.sf2", "*Yamaha*C5*.sf2")
_GENERAL_USER = ("*GeneralUser*.sf2", "*FluidR3*.sf2", "*TimGM6mb*.sf2", "*.sf2")

INSTRUMENT_PRESETS: Dict[str, InstrumentPreset] = {
    # --- 1. Multi-Style Pianos ------------------------------------------------
    "yamaha_c5": InstrumentPreset(
        id="yamaha_c5",
        name_zh="Yamaha C5 音乐会三角钢琴",
        name_en="Yamaha C5 Concert Grand",
        category="piano",
        description="清澈通透、泛音丰富、动态宽广的音乐会三角钢琴（Salamander V3 16层采样）。",
        sf2_patterns=_SALAMANDER,
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=0,
        gain=0.75,
        reverb_room=0.62,
        reverb_damp=0.45,
        reverb_width=0.88,
        reverb_level=0.38,
        ffmpeg_fx=(
            "highpass=f=28,"
            "equalizer=f=160:t=q:w=1.0:g=1.4,"
            "equalizer=f=420:t=q:w=1.4:g=-1.2,"
            "equalizer=f=2400:t=q:w=1.2:g=1.0,"
            "highshelf=f=7500:g=1.6,"
            "extrastereo=m=1.06"
        ),
        fallboard_emblem="Yamaha C5",
    ),
    "steinway_d": InstrumentPreset(
        id="steinway_d",
        name_zh="施坦威 Model D 音乐会大三角",
        name_en="Steinway Model D Concert Grand",
        category="piano",
        description="低音浑厚深沉、中高频圆润温暖、古典音乐厅包裹感极强（自动优先加载本地 Steinway SF2，缺省时用 Salamander 温暖大厅母带塑形）。",
        sf2_patterns=("*Steinway*.sf2", "*ModelD*.sf2", "*ConcertGrand*.sf2"),
        fallback_sf2_patterns=_SALAMANDER + _GENERAL_USER,
        gm_program=0,
        velocity_scale=0.96,
        gain=0.76,
        reverb_room=0.76,
        reverb_damp=0.52,
        reverb_width=0.94,
        reverb_level=0.46,
        ffmpeg_fx=(
            "highpass=f=26,"
            "equalizer=f=115:t=q:w=0.9:g=2.6,"
            "equalizer=f=320:t=q:w=1.2:g=0.8,"
            "equalizer=f=2600:t=q:w=1.1:g=-1.6,"
            "highshelf=f=6800:g=-0.8,"
            "extrastereo=m=1.10"
        ),
        fallboard_emblem="Steinway & Sons",
    ),
    "felt_piano": InstrumentPreset(
        id="felt_piano",
        name_zh="毛毡立式钢琴（深夜抒情）",
        name_en="Intimate Felt Piano",
        category="piano",
        description="极其柔和贴耳、轻柔琴槌触感，适合深夜抒情与电影配乐（支持自定义 Felt Piano SF2；无外置包时通过柔和力度层压缩 + 暖绒滤波塑形）。",
        sf2_patterns=("*Felt*.sf2", "*SoftPiano*.sf2", "*Noire*.sf2"),
        fallback_sf2_patterns=_SALAMANDER + _GENERAL_USER,
        gm_program=0,
        velocity_scale=0.62,
        velocity_bias=-4,
        velocity_min=16,
        velocity_max=76,
        gain=0.95,
        reverb_room=0.34,
        reverb_damp=0.78,
        reverb_width=0.64,
        reverb_level=0.22,
        ffmpeg_fx=(
            "highpass=f=45,"
            "lowpass=f=3800,"
            "equalizer=f=220:t=q:w=0.9:g=3.2,"
            "equalizer=f=1400:t=q:w=1.0:g=-2.8,"
            "highshelf=f=2800:g=-5.5,"
            "extrastereo=m=0.88"
        ),
        fallboard_emblem="Felt Piano",
    ),
    "rhodes_ep": InstrumentPreset(
        id="rhodes_ep",
        name_zh="复古电钢琴 Rhodes Mk I（R&B / Neo-Soul）",
        name_en="Vintage Rhodes Electric Piano",
        category="piano",
        description="经典温暖钟鸣音色与轻柔立体声合唱，专为 R&B / Neo-Soul / Jazz 抒情改编打造。",
        sf2_patterns=("*Rhodes*.sf2", "*EPiano*.sf2", "*ElectricPiano*.sf2"),
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=4,
        velocity_scale=0.94,
        gain=0.88,
        reverb_room=0.46,
        reverb_damp=0.55,
        reverb_width=0.85,
        reverb_level=0.28,
        chorus_enabled=True,
        ffmpeg_fx=(
            "highpass=f=42,"
            "equalizer=f=190:t=q:w=1.0:g=2.2,"
            "equalizer=f=900:t=q:w=1.2:g=1.4,"
            "highshelf=f=5800:g=-1.8,"
            "tremolo=f=3.2:d=0.14,"
            "extrastereo=m=1.18"
        ),
        fallboard_emblem="Rhodes Mk I",
    ),
    "wurlitzer_ep": InstrumentPreset(
        id="wurlitzer_ep",
        name_zh="复古电钢琴 Wurlitzer 200A",
        name_en="Vintage Wurlitzer 200A",
        category="piano",
        description="颗粒感更强、中频扎实带轻微簧片暖感，适合复古 Soul / City-Pop。",
        sf2_patterns=("*Wurlitzer*.sf2", "*Wurli*.sf2"),
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=5,
        velocity_scale=0.96,
        gain=0.86,
        reverb_room=0.38,
        reverb_damp=0.60,
        reverb_width=0.78,
        reverb_level=0.22,
        chorus_enabled=True,
        ffmpeg_fx=(
            "highpass=f=55,"
            "equalizer=f=380:t=q:w=1.0:g=2.4,"
            "equalizer=f=1600:t=q:w=1.1:g=1.8,"
            "lowpass=f=7200,"
            "tremolo=f=4.6:d=0.18,"
            "extrastereo=m=1.08"
        ),
        fallboard_emblem="Wurlitzer 200A",
    ),
    "lofi_upright": InstrumentPreset(
        id="lofi_upright",
        name_zh="复古立式 / Lo-Fi 磁带钢琴",
        name_en="Lo-Fi Vintage Upright Piano",
        category="piano",
        description="居家怀旧立式琴频段 + 柔和磁带微颤（Wow & Flutter），自带治愈 Lo-Fi 电影胶片感。",
        sf2_patterns=("*Upright*.sf2", "*LoFi*.sf2", "*Honky*.sf2"),
        fallback_sf2_patterns=_SALAMANDER + _GENERAL_USER,
        gm_program=0,
        velocity_scale=0.74,
        velocity_max=92,
        gain=0.86,
        reverb_room=0.28,
        reverb_damp=0.75,
        reverb_width=0.58,
        reverb_level=0.20,
        ffmpeg_fx=(
            "highpass=f=90,"
            "lowpass=f=4100,"
            "equalizer=f=320:t=q:w=1.0:g=2.8,"
            "equalizer=f=1800:t=q:w=1.2:g=-1.8,"
            "vibrato=f=1.5:d=0.055,"
            "extrastereo=m=0.80"
        ),
        fallboard_emblem="Lo-Fi Upright",
    ),

    # --- 2. High-Quality Solo Instruments (Custom SF2 or GeneralUser-GS GM) ---
    "music_box": InstrumentPreset(
        id="music_box",
        name_zh="八音盒",
        name_en="Music Box",
        category="solo",
        description="晶莹剔透的金属八音盒拨片音色，适合童话、治愈、睡前摇篮曲。",
        sf2_patterns=("*MusicBox*.sf2", "*Celesta*.sf2"),
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=10,
        gain=0.95,
        reverb_room=0.58,
        reverb_damp=0.35,
        reverb_width=0.85,
        reverb_level=0.40,
        ffmpeg_fx="highpass=f=120,highshelf=f=5000:g=1.8,extrastereo=m=1.10",
        fallboard_emblem="Music Box",
    ),
    "nylon_guitar": InstrumentPreset(
        id="nylon_guitar",
        name_zh="古典尼龙弦吉他",
        name_en="Classical Nylon Guitar",
        category="solo",
        description="温润木质共鸣的尼龙弦指弹吉他，适合拉丁、巴萨诺瓦与抒情民谣。",
        sf2_patterns=("*Nylon*Guitar*.sf2", "*Classical*Guitar*.sf2"),
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=24,
        gain=0.92,
        reverb_room=0.48,
        reverb_damp=0.50,
        reverb_width=0.78,
        reverb_level=0.32,
        ffmpeg_fx="highpass=f=65,equalizer=f=220:t=q:w=1.1:g=1.6,highshelf=f=5500:g=1.0,extrastereo=m=1.05",
        fallboard_emblem="Nylon Guitar",
    ),
    "steel_guitar": InstrumentPreset(
        id="steel_guitar",
        name_zh="民谣钢弦木吉他",
        name_en="Acoustic Steel Guitar",
        category="solo",
        description="清亮有颗粒感的钢弦指弹吉他，适合流行指弹改编。",
        sf2_patterns=("*Steel*Guitar*.sf2", "*Acoustic*Guitar*.sf2"),
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=25,
        gain=0.90,
        reverb_room=0.45,
        reverb_damp=0.48,
        reverb_width=0.82,
        reverb_level=0.30,
        ffmpeg_fx="highpass=f=75,equalizer=f=3200:t=q:w=1.2:g=1.5,highshelf=f=7500:g=1.4,extrastereo=m=1.08",
        fallboard_emblem="Acoustic Guitar",
    ),
    "cello": InstrumentPreset(
        id="cello",
        name_zh="大提琴独奏",
        name_en="Solo Cello",
        category="solo",
        description="深沉如人声般歌唱的大提琴弦乐音色。",
        sf2_patterns=("*Cello*.sf2",),
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=42,
        gain=0.88,
        reverb_room=0.68,
        reverb_damp=0.48,
        reverb_width=0.86,
        reverb_level=0.42,
        ffmpeg_fx="highpass=f=45,equalizer=f=180:t=q:w=1.0:g=1.8,equalizer=f=2200:t=q:w=1.2:g=1.2,extrastereo=m=1.06",
        fallboard_emblem="Solo Cello",
    ),
    "violin": InstrumentPreset(
        id="violin",
        name_zh="小提琴独奏",
        name_en="Solo Violin",
        category="solo",
        description="细腻悠扬的小提琴弓弦音色。",
        sf2_patterns=("*Violin*.sf2",),
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=40,
        gain=0.85,
        reverb_room=0.66,
        reverb_damp=0.44,
        reverb_width=0.86,
        reverb_level=0.42,
        ffmpeg_fx="highpass=f=140,equalizer=f=3000:t=q:w=1.4:g=-1.0,highshelf=f=7500:g=1.0,extrastereo=m=1.06",
        fallboard_emblem="Solo Violin",
    ),
    "strings": InstrumentPreset(
        id="strings",
        name_zh="交响弦乐团",
        name_en="Symphonic String Ensemble",
        category="solo",
        description="宽广宏大的电影配乐弦乐合奏。",
        sf2_patterns=("*Strings*.sf2", "*Orchestra*.sf2"),
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=48,
        gain=0.82,
        reverb_room=0.78,
        reverb_damp=0.50,
        reverb_width=0.95,
        reverb_level=0.48,
        ffmpeg_fx="highpass=f=45,equalizer=f=260:t=q:w=1.1:g=1.2,highshelf=f=7000:g=1.2,extrastereo=m=1.15",
        fallboard_emblem="String Ensemble",
    ),
    "harp": InstrumentPreset(
        id="harp",
        name_zh="音乐会竖琴",
        name_en="Concert Harp",
        category="solo",
        description="梦幻空灵的竖琴拨弦，极适合琶音织体。",
        sf2_patterns=("*Harp*.sf2",),
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=46,
        gain=0.92,
        reverb_room=0.70,
        reverb_damp=0.40,
        reverb_width=0.90,
        reverb_level=0.44,
        ffmpeg_fx="highpass=f=50,highshelf=f=6500:g=1.4,extrastereo=m=1.10",
        fallboard_emblem="Concert Harp",
    ),
    "flute": InstrumentPreset(
        id="flute",
        name_zh="长笛",
        name_en="Concert Flute",
        category="solo",
        description="清澈柔和、带有空气呼吸感的长笛。",
        sf2_patterns=("*Flute*.sf2",),
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=73,
        gain=0.88,
        reverb_room=0.60,
        reverb_damp=0.46,
        reverb_width=0.82,
        reverb_level=0.38,
        ffmpeg_fx="highpass=f=180,highshelf=f=6500:g=1.2,extrastereo=m=1.05",
        fallboard_emblem="Concert Flute",
    ),
    "alto_sax": InstrumentPreset(
        id="alto_sax",
        name_zh="中音萨克斯（爵士）",
        name_en="Jazz Alto Saxophone",
        category="solo",
        description="慵懒迷人的爵士萨克斯风音色。",
        sf2_patterns=("*Sax*.sf2",),
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=65,
        gain=0.85,
        reverb_room=0.52,
        reverb_damp=0.52,
        reverb_width=0.80,
        reverb_level=0.34,
        ffmpeg_fx="highpass=f=90,equalizer=f=450:t=q:w=1.0:g=1.6,equalizer=f=2800:t=q:w=1.2:g=-1.2,extrastereo=m=1.08",
        fallboard_emblem="Alto Saxophone",
    ),
    "church_organ": InstrumentPreset(
        id="church_organ",
        name_zh="教堂管风琴",
        name_en="Cathedral Pipe Organ",
        category="solo",
        description="庄严辉煌的教堂管风琴共鸣。",
        sf2_patterns=("*Organ*.sf2",),
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=19,
        gain=0.78,
        reverb_room=0.88,
        reverb_damp=0.38,
        reverb_width=0.96,
        reverb_level=0.55,
        ffmpeg_fx="highpass=f=28,equalizer=f=120:t=q:w=1.0:g=2.0,extrastereo=m=1.14",
        fallboard_emblem="Pipe Organ",
    ),
    "guzheng": InstrumentPreset(
        id="guzheng",
        name_zh="古筝 / 东亚拨弦（Koto / Guzheng）",
        name_en="Guzheng / Koto Pluck",
        category="solo",
        description="古风韵味浓厚的东亚筝类拨弦音色（自动优先加载本地 Guzheng SF2，缺省映射 GM Koto）。",
        sf2_patterns=("*Guzheng*.sf2", "*GuZheng*.sf2", "*Koto*.sf2"),
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=107,
        gain=0.92,
        reverb_room=0.64,
        reverb_damp=0.42,
        reverb_width=0.86,
        reverb_level=0.40,
        ffmpeg_fx="highpass=f=70,equalizer=f=2600:t=q:w=1.2:g=1.4,highshelf=f=6800:g=1.4,extrastereo=m=1.08",
        fallboard_emblem="Guzheng",
    ),
    "kalimba": InstrumentPreset(
        id="kalimba",
        name_zh="卡林巴拇指琴",
        name_en="Kalimba",
        category="solo",
        description="温暖灵动、清脆治愈的非洲拇指琴音色。",
        sf2_patterns=("*Kalimba*.sf2",),
        fallback_sf2_patterns=_GENERAL_USER,
        gm_program=108,
        gain=0.94,
        reverb_room=0.50,
        reverb_damp=0.45,
        reverb_width=0.80,
        reverb_level=0.34,
        ffmpeg_fx="highpass=f=100,equalizer=f=900:t=q:w=1.1:g=1.2,highshelf=f=6000:g=1.2,extrastereo=m=1.06",
        fallboard_emblem="Kalimba",
    ),
}


def get_instrument_preset(name: str) -> InstrumentPreset:
    """Resolve a named preset OR arbitrary General MIDI program `gm:<0-127>`."""
    key = name.strip().lower()
    if key in INSTRUMENT_PRESETS:
        return INSTRUMENT_PRESETS[key]
    if key.startswith("gm:"):
        prog = int(key.split(":", 1)[1])
        if not (0 <= prog <= 127):
            raise ValueError(f"GM program must be in 0..127, got {prog}")
        return InstrumentPreset(
            id=f"gm:{prog}",
            name_zh=f"General MIDI 音色 #{prog}",
            name_en=f"GM Program #{prog}",
            category="gm",
            description=f"通用 MIDI 标准音色程序号 {prog}（通过 GeneralUser-GS.sf2 渲染）。",
            sf2_patterns=_GENERAL_USER,
            fallback_sf2_patterns=_GENERAL_USER,
            gm_program=prog,
            gain=0.85,
            reverb_room=0.55,
            reverb_damp=0.48,
            reverb_width=0.84,
            reverb_level=0.34,
            ffmpeg_fx="highpass=f=35,extrastereo=m=1.06",
            fallboard_emblem=f"GM #{prog}",
        )
    valid = ", ".join(sorted(INSTRUMENT_PRESETS.keys()))
    raise KeyError(f"Unknown instrument preset '{name}'. Available presets: {valid}, or 'gm:0'..'gm:127'.")


def list_instrument_presets() -> List[InstrumentPreset]:
    return list(INSTRUMENT_PRESETS.values())


def resolve_preset_soundfont(
    preset: InstrumentPreset,
    cfg: ProjectConfig,
    explicit_sf2: Optional[str] = None,
) -> Path:
    if explicit_sf2:
        p = Path(explicit_sf2).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"SoundFont file not found: {p}")
        return p

    hit = cfg.resolve_soundfont(preset.sf2_patterns)
    if hit:
        return hit
    hit = cfg.resolve_soundfont(preset.fallback_sf2_patterns)
    if hit:
        return hit
    raise FileNotFoundError(
        f"No SoundFont found for preset '{preset.id}' in '{cfg.soundfonts_dir}'. "
        f"Run `orangepyt-music setup` to download Salamander Grand Piano V3 & GeneralUser-GS, "
        f"or pass `--sf2 /path/to/your.sf2`."
    )


def _download_file(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"[download] {url} -> {dst}", flush=True)
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        last_pct = -1
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 512):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = int(done * 100 / total)
                    if pct >= last_pct + 10:
                        print(f"  ... {pct:3d}% ({done/1e6:.1f}/{total/1e6:.1f} MB)", flush=True)
                        last_pct = pct
    os.replace(tmp, dst)
    print(f"[download] Saved {dst} ({dst.stat().st_size/1e6:.2f} MB)", flush=True)
    return dst


def setup_assets(
    cfg: ProjectConfig,
    items: Optional[List[str]] = None,
    keep_archives: bool = False,
) -> Dict[str, Path]:
    """Download open-source models, SoundFonts, and FluidSynth portable binary."""
    requested = items or ["bytedance_model", "salamander_v3", "generaluser_gs"]
    if os.name == "nt" and "fluidsynth_win64" not in requested and cfg.fluidsynth is None:
        requested = list(requested) + ["fluidsynth_win64"]

    results: Dict[str, Path] = {}
    for key in requested:
        if key not in SOUNDFONT_CATALOG:
            raise KeyError(f"Unknown setup item '{key}'. Available: {list(SOUNDFONT_CATALOG.keys())}")
        meta = SOUNDFONT_CATALOG[key]
        base_dir = cfg.root_dir / meta["target_subdir"]
        base_dir.mkdir(parents=True, exist_ok=True)

        if "extracted_glob" in meta:
            existing = list(base_dir.rglob(meta["extracted_glob"]))
            if existing:
                print(f"[setup] Already installed: {existing[0]}", flush=True)
                results[key] = existing[0]
                continue

        dst = base_dir / meta["filename"]
        if not dst.exists():
            _download_file(meta["url"], dst)

        if dst.name.endswith(".tar.xz"):
            print(f"[setup] Extracting {dst.name} ...", flush=True)
            with lzma.open(dst) as xz_f:
                with tarfile.open(fileobj=xz_f) as tar:
                    tar.extractall(path=base_dir)
            if not keep_archives:
                dst.unlink(missing_ok=True)
            extracted = list(base_dir.rglob(meta["extracted_glob"]))
            results[key] = extracted[0] if extracted else base_dir
        elif dst.name.endswith(".zip"):
            print(f"[setup] Extracting {dst.name} ...", flush=True)
            with zipfile.ZipFile(dst, "r") as zf:
                zf.extractall(path=base_dir)
            if not keep_archives:
                dst.unlink(missing_ok=True)
            results[key] = base_dir
        else:
            results[key] = dst
    return results
