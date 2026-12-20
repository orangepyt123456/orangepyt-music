from __future__ import annotations

import importlib.machinery
import os
import shutil
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import yaml


def install_matplotlib_stub() -> None:
    """Guard against NumPy 2.x / matplotlib C-extension ABI mismatches when importing
    music21 or piano_transcription_inference in headless environments.
    """
    for mod_name in ("matplotlib", "matplotlib.pyplot"):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__spec__ = importlib.machinery.ModuleSpec(mod_name, loader=None)
            sys.modules[mod_name] = m


def _find_executable(explicit: str, env_var: str, names: tuple[str, ...], extra_dirs: list[Path]) -> Optional[Path]:
    for candidate in (explicit, os.environ.get(env_var, "")):
        if candidate:
            p = Path(candidate).expanduser()
            if p.is_file():
                return p
    for name in names:
        hit = shutil.which(name)
        if hit:
            return Path(hit)
    for d in extra_dirs:
        if not d.exists():
            continue
        for name in names:
            for hit in d.rglob(name):
                if hit.is_file():
                    return hit
    return None


@dataclass
class ProjectConfig:
    root_dir: Path = field(default_factory=lambda: Path.cwd())
    ffmpeg: Optional[Path] = None
    fluidsynth: Optional[Path] = None
    bytedance_checkpoint: Optional[Path] = None
    soundfonts_dir: Path = field(default_factory=lambda: Path.cwd() / "soundfonts")
    models_dir: Path = field(default_factory=lambda: Path.cwd() / "models")
    output_dir: Path = field(default_factory=lambda: Path.cwd() / "outputs")

    # Transcription settings
    device: str = "cpu"
    min_duration_sec: float = 0.04
    min_velocity: int = 26
    drop_octave_ghosts: bool = True

    # Score settings
    bars_per_system: int = 4
    systems_per_page: int = 4
    systems_on_page1: int = 3
    split_midi: int = 60

    # Audio settings
    sample_rate: int = 48000
    mp3_bitrate: str = "320k"
    target_lufs: float = -14.0
    true_peak_db: float = -1.0
    default_instrument: str = "yamaha_c5"

    # Video settings
    video_width: int = 1920
    video_height: int = 1080
    video_fps: int = 60
    video_scroll_speed: float = 295.0
    video_audio_offset_sec: float = 0.014
    video_workers: int = 6
    video_crf: int = 18
    video_preset: str = "medium"
    video_audio_bitrate: str = "256k"

    def resolve_soundfont(self, patterns: tuple[str, ...], explicit_sf2: Optional[str] = None) -> Optional[Path]:
        """Locate a SoundFont (.sf2/.sf3) by explicit path, env override, or filename globs."""
        if explicit_sf2:
            p = Path(explicit_sf2).expanduser()
            if p.is_file():
                return p
            raise FileNotFoundError(f"Explicit SoundFont not found: {p}")

        search_roots = [self.soundfonts_dir, self.root_dir / "soundfonts"]
        env_dir = os.environ.get("ORANGEPYT_SOUNDFONTS_DIR", "")
        if env_dir:
            search_roots.insert(0, Path(env_dir).expanduser())

        for root in search_roots:
            if not root.exists():
                continue
            for pat in patterns:
                for hit in sorted(root.rglob(pat)):
                    if hit.is_file():
                        return hit
        return None

    def resolve_checkpoint(self, explicit_ckpt: Optional[str] = None) -> Optional[Path]:
        for cand in (explicit_ckpt, os.environ.get("ORANGEPYT_CKPT", "")):
            if cand:
                p = Path(cand).expanduser()
                if p.is_file():
                    return p
        if self.bytedance_checkpoint and self.bytedance_checkpoint.is_file():
            return self.bytedance_checkpoint
        for root in (self.models_dir, self.root_dir / "models", Path.home() / "piano_transcription_inference_data"):
            if root.exists():
                for hit in root.rglob("note_F1=0.9677_pedal_F1=0.9186.pth"):
                    if hit.is_file():
                        return hit
        return None


def load_config(config_path: Optional[str | Path] = None) -> ProjectConfig:
    raw: Dict = {}
    default_yaml = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    chosen = Path(config_path) if config_path else (default_yaml if default_yaml.is_file() else None)
    if chosen and chosen.is_file():
        with open(chosen, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    root_dir = Path.cwd()
    paths = raw.get("paths", {})
    tr = raw.get("transcription", {})
    sc = raw.get("score", {})
    au = raw.get("audio", {})
    vd = raw.get("video", {})

    soundfonts_dir = Path(os.environ.get("ORANGEPYT_SOUNDFONTS_DIR") or paths.get("soundfonts_dir", "./soundfonts")).expanduser()
    if not soundfonts_dir.is_absolute():
        soundfonts_dir = (root_dir / soundfonts_dir).resolve()

    models_dir = Path(os.environ.get("ORANGEPYT_MODELS_DIR") or paths.get("models_dir", "./models")).expanduser()
    if not models_dir.is_absolute():
        models_dir = (root_dir / models_dir).resolve()

    output_dir = Path(paths.get("output_dir", "./outputs")).expanduser()
    if not output_dir.is_absolute():
        output_dir = (root_dir / output_dir).resolve()

    winget_links = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links"
    extra_bin_dirs = [root_dir / "bin", winget_links]

    ffmpeg_names = ("ffmpeg.exe", "ffmpeg") if os.name == "nt" else ("ffmpeg",)
    fs_names = ("fluidsynth.exe", "fluidsynth") if os.name == "nt" else ("fluidsynth",)

    ffmpeg = _find_executable(paths.get("ffmpeg", ""), "ORANGEPYT_FFMPEG", ffmpeg_names, extra_bin_dirs)
    fluidsynth = _find_executable(paths.get("fluidsynth", ""), "ORANGEPYT_FLUIDSYNTH", fs_names, extra_bin_dirs)

    ckpt_str = os.environ.get("ORANGEPYT_CKPT") or paths.get("bytedance_checkpoint", "")
    ckpt = Path(ckpt_str).expanduser() if ckpt_str else None
    if ckpt and not ckpt.is_file():
        ckpt = None

    return ProjectConfig(
        root_dir=root_dir,
        ffmpeg=ffmpeg,
        fluidsynth=fluidsynth,
        bytedance_checkpoint=ckpt,
        soundfonts_dir=soundfonts_dir,
        models_dir=models_dir,
        output_dir=output_dir,
        device=str(tr.get("device", "cpu")),
        min_duration_sec=float(tr.get("min_duration_sec", 0.04)),
        min_velocity=int(tr.get("min_velocity", 26)),
        drop_octave_ghosts=bool(tr.get("drop_octave_ghosts", True)),
        bars_per_system=int(sc.get("bars_per_system", 4)),
        systems_per_page=int(sc.get("systems_per_page", 4)),
        systems_on_page1=int(sc.get("systems_on_page1", 3)),
        split_midi=int(sc.get("split_midi", 60)),
        sample_rate=int(au.get("sample_rate", 48000)),
        mp3_bitrate=str(au.get("mp3_bitrate", "320k")),
        target_lufs=float(au.get("target_lufs", -14.0)),
        true_peak_db=float(au.get("true_peak_db", -1.0)),
        default_instrument=str(au.get("default_instrument", "yamaha_c5")),
        video_width=int(vd.get("width", 1920)),
        video_height=int(vd.get("height", 1080)),
        video_fps=int(vd.get("fps", 60)),
        video_scroll_speed=float(vd.get("scroll_speed", 295.0)),
        video_audio_offset_sec=float(vd.get("audio_offset_sec", 0.014)),
        video_workers=int(vd.get("workers", 6)),
        video_crf=int(vd.get("crf", 18)),
        video_preset=str(vd.get("preset", "medium")),
        video_audio_bitrate=str(vd.get("audio_bitrate", "256k")),
    )
