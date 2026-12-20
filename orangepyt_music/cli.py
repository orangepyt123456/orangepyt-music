from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .audio import render_ensemble_audio, render_instrument_audio
from .config import ProjectConfig, load_config
from .downloader import ingest_source
from .ensemble import ENSEMBLE_PRESETS, list_ensemble_presets
from .score import engrave_piano_pdf
from .soundbanks import (
    SOUNDFONT_CATALOG,
    get_instrument_preset,
    list_instrument_presets,
    setup_assets,
)
from .transcribe import transcribe_piano_wav
from .video import render_waterfall_preview, render_waterfall_video


def _cmd_list_instruments(_args: argparse.Namespace, _cfg: ProjectConfig) -> int:
    presets = list_instrument_presets()
    print("\n=== 1. Piano Styles / 多风格钢琴音色 ===")
    for p in presets:
        if p.category == "piano":
            print(f"  {p.id:<16} | {p.name_zh:<28} | {p.description}")
    print("\n=== 2. Solo Instruments / 独奏乐器 (支持自定义高采样 SF2 或 GeneralUser-GS) ===")
    for p in presets:
        if p.category == "solo":
            print(f"  {p.id:<16} | {p.name_zh:<28} | {p.description}")
    print("\n=== 3. Full 128 General MIDI Instruments ===")
    print("  gm:0 .. gm:127   | 任意 GM 标准程序号（通过 GeneralUser-GS.sf2 即刻切换，如 gm:71 单簧管、gm:11 颤音琴）")
    print("  --sf2 <path>     | 任意自定义开源/商用 .sf2 音色库直挂渲染\n")
    return 0


def _cmd_list_ensembles(_args: argparse.Namespace, _cfg: ProjectConfig) -> int:
    print("\n=== Multi-Instrument Ensemble Presets / 多乐器合奏编配预设 ===")
    for e in list_ensemble_presets():
        print(f"  {e.id:<20} | {e.name_zh}")
        print(f"  {'':<20}   {e.description}\n")
    return 0


def _cmd_setup(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    items = args.only if args.only else None
    print("Downloading open-source models & SoundFonts...")
    res = setup_assets(cfg, items=items, keep_archives=args.keep_archives)
    print("\nSetup complete:")
    for k, p in res.items():
        print(f"  - {k}: {p}")
    return 0


def _cmd_transcribe(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    out_dir = Path(args.output).resolve()
    ing = ingest_source(args.source, out_dir / "work", cfg, start_sec=args.start, end_sec=args.end)
    title = args.title or ing.title
    analysis = transcribe_piano_wav(
        ing.wav_16k_path,
        out_dir,
        cfg,
        title=title,
        device=args.device,
        checkpoint_path=args.checkpoint,
    )
    print(f"\nMIDI:   {analysis.midi_path}")
    print(f"Events: {analysis.events_json_path}")
    print(f"Key:    {analysis.key_label_zh} | BPM: ~{analysis.bpm}")
    return 0


def _cmd_score(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    inp = Path(args.input).resolve()
    out_pdf = Path(args.output).resolve()
    pdf_path, pages = engrave_piano_pdf(
        inp,
        out_pdf,
        cfg,
        title=args.title or inp.stem,
        subtitle=args.subtitle,
        source_note=args.source_note,
        key_override=args.key,
        bpm_override=args.bpm,
    )
    print(f"\nPDF ({pages} pages): {pdf_path}")
    return 0


def _cmd_render(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    midi_p = Path(args.midi).resolve()
    out_p = Path(args.output).resolve()
    if args.ensemble:
        render_ensemble_audio(
            midi_p,
            out_p,
            cfg,
            ensemble_id=args.ensemble,
            lead_instrument_override=args.instrument,
            explicit_lead_sf2=args.sf2,
            title=args.title or midi_p.stem,
            bpm_override=args.bpm,
        )
    else:
        inst = args.instrument or cfg.default_instrument
        render_instrument_audio(
            midi_p,
            out_p,
            cfg,
            instrument=inst,
            explicit_sf2=args.sf2,
            title=args.title or midi_p.stem,
        )
    return 0


def _cmd_video(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    midi_p = Path(args.midi).resolve()
    audio_p = Path(args.audio).resolve()
    out_p = Path(args.output).resolve()
    if args.preview:
        render_waterfall_preview(
            midi_p, audio_p, out_p, cfg,
            at_sec=args.preview_sec,
            title=args.title or midi_p.stem,
            subtitle=args.subtitle,
            credit_line=args.credit,
            fallboard_emblem=args.emblem,
        )
    else:
        render_waterfall_video(
            midi_p, audio_p, out_p, cfg,
            title=args.title or midi_p.stem,
            subtitle=args.subtitle,
            credit_line=args.credit,
            fallboard_emblem=args.emblem,
            workers=args.workers,
        )
    return 0


def _cmd_pipeline(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"

    # 1. Ingest & Transcribe (or reuse existing MIDI directly!)
    src_p = Path(args.source).expanduser()
    if src_p.is_file() and src_p.suffix.lower() in (".mid", ".midi"):
        midi_path = src_p.resolve()
        score_input = midi_path
        title = args.title or midi_path.stem
        key_override = args.key
        bpm_override = args.bpm
    else:
        ing = ingest_source(args.source, work_dir, cfg, start_sec=args.start, end_sec=args.end)
        title = args.title or ing.title
        analysis = transcribe_piano_wav(
            ing.wav_16k_path, work_dir, cfg, title=title, device=args.device, checkpoint_path=args.checkpoint
        )
        midi_path = analysis.midi_path
        score_input = analysis.events_json_path
        key_override = args.key or analysis.key_name
        bpm_override = args.bpm or analysis.bpm

    safe_stem = "".join(ch if ch not in r'\/:*?"<>|' else "_" for ch in title).strip() or "output"

    # 2. Vector Sheet Music PDF
    if not args.no_score:
        pdf_path = out_dir / f"{safe_stem}_钢琴五线谱.pdf"
        engrave_piano_pdf(
            score_input, pdf_path, cfg,
            title=title,
            subtitle=args.subtitle or "orangepyt-music · AI 高精度钢琴五线谱",
            key_override=key_override,
            bpm_override=bpm_override,
        )

    # 3. Studio Audio Render (Solo Instrument OR Multi-Instrument Ensemble)
    flac_for_video = work_dir / f"{safe_stem}_master.flac"
    if args.ensemble:
        tag = args.ensemble
        mp3_path = out_dir / f"{safe_stem}_{tag}.mp3"
        _, default_emblem = render_ensemble_audio(
            midi_path, mp3_path, cfg,
            ensemble_id=args.ensemble,
            lead_instrument_override=args.instrument,
            explicit_lead_sf2=args.sf2,
            work_dir=work_dir / f"ens_{tag}",
            title=title,
            bpm_override=bpm_override,
            also_flac_path=None if args.no_video else flac_for_video,
        )
        subtitle_vid = args.subtitle or ENSEMBLE_PRESETS[args.ensemble].name_en
    else:
        inst = args.instrument or cfg.default_instrument
        mp3_path = out_dir / f"{safe_stem}_{inst.replace(':', '_')}.mp3"
        _, preset = render_instrument_audio(
            midi_path, mp3_path, cfg,
            instrument=inst,
            explicit_sf2=args.sf2,
            work_dir=work_dir / "audio",
            title=title,
            also_flac_path=None if args.no_video else flac_for_video,
        )
        default_emblem = preset.fallboard_emblem
        subtitle_vid = args.subtitle or preset.name_en

    # 4. 1080p60 Photorealistic Waterfall Video
    if not args.no_video:
        emblem = args.emblem or default_emblem
        mp4_path = out_dir / f"{safe_stem}_1080p60_动态视频.mp4"
        render_waterfall_video(
            midi_path,
            flac_for_video if flac_for_video.exists() else mp3_path,
            mp4_path,
            cfg,
            title=title,
            subtitle=subtitle_vid,
            credit_line=args.credit or f"orangepyt-music  ·  {emblem}",
            fallboard_emblem=emblem,
            workers=args.workers,
        )

    print(f"\nAll deliverables saved under: {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="orangepyt-music",
        description="AI High-Resolution Piano Transcription -> Vector Sheet Music PDF -> Multi-Piano / Multi-Instrument / Ensemble Studio Audio -> 1080p60 Photorealistic Piano Waterfall Video.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--config", help="Path to YAML config file (default: configs/default.yaml)")

    sub = p.add_subparsers(dest="command", required=True)

    # list-instruments
    sp = sub.add_parser("list-instruments", help="List all piano styles, solo instruments, and GM 0-127 support")
    sp.set_defaults(func=_cmd_list_instruments)

    # list-ensembles
    sp = sub.add_parser("list-ensembles", help="List all multi-instrument ensemble presets")
    sp.set_defaults(func=_cmd_list_ensembles)

    # setup
    sp = sub.add_parser("setup", help="Download open-source transcription model, SoundFonts, and FluidSynth")
    sp.add_argument("--only", nargs="+", choices=list(SOUNDFONT_CATALOG.keys()), help="Download only specific catalog items")
    sp.add_argument("--keep-archives", action="store_true", help="Keep downloaded .tar.xz / .zip archives after extraction")
    sp.set_defaults(func=_cmd_setup)

    # transcribe
    sp = sub.add_parser("transcribe", help="Transcribe local audio/video or Bilibili URL to high-res MIDI + JSON")
    sp.add_argument("source", help="Local audio/video path, Bilibili URL/BV ID, or yt-dlp URL")
    sp.add_argument("-o", "--output", default="./outputs/transcribed", help="Output directory")
    sp.add_argument("--title", default="", help="Track title")
    sp.add_argument("--start", type=float, default=None, help="Optional trim start in seconds")
    sp.add_argument("--end", type=float, default=None, help="Optional trim end in seconds")
    sp.add_argument("--device", choices=["cpu", "cuda"], default=None, help="Inference device")
    sp.add_argument("--checkpoint", default=None, help="Explicit path to ByteDance .pth checkpoint")
    sp.set_defaults(func=_cmd_transcribe)

    # score
    sp = sub.add_parser("score", help="Engrave A4 vector grand-staff piano sheet music PDF from MIDI or JSON")
    sp.add_argument("input", help="Input .mid or transcription_events.json")
    sp.add_argument("-o", "--output", required=True, help="Output .pdf path")
    sp.add_argument("--title", default="", help="Sheet music title")
    sp.add_argument("--subtitle", default="AI High-Resolution Piano Transcription", help="Subtitle")
    sp.add_argument("--source-note", default="Generated by orangepyt-music", help="Top-left source credit")
    sp.add_argument("--key", default=None, help="Override key signature (e.g. G, e, F#, Bb)")
    sp.add_argument("--bpm", type=float, default=None, help="Override tempo BPM")
    sp.set_defaults(func=_cmd_score)

    # render
    sp = sub.add_parser("render", help="Render MIDI to studio MP3/FLAC/WAV with any piano style, instrument, or ensemble")
    sp.add_argument("midi", help="Input .mid path")
    sp.add_argument("-o", "--output", required=True, help="Output audio path (.mp3, .flac, .wav)")
    sp.add_argument("--instrument", default=None, help="Piano style / solo instrument preset or gm:0..127 (default: yamaha_c5)")
    sp.add_argument("--ensemble", default=None, choices=list(ENSEMBLE_PRESETS.keys()), help="Multi-instrument ensemble preset")
    sp.add_argument("--sf2", default=None, help="Explicit custom SoundFont (.sf2) override")
    sp.add_argument("--title", default="", help="Audio metadata title")
    sp.add_argument("--bpm", type=float, default=None, help="Optional BPM hint for ensemble arrangement")
    sp.set_defaults(func=_cmd_render)

    # video
    sp = sub.add_parser("video", help="Render 1080p60 photorealistic 3D 88-key piano waterfall MP4 (or preview PNG)")
    sp.add_argument("midi", help="Input .mid path")
    sp.add_argument("audio", help="Input mastered audio path (.flac, .wav, .mp3)")
    sp.add_argument("-o", "--output", required=True, help="Output .mp4 path (or .png with --preview)")
    sp.add_argument("--title", default="", help="Opening title")
    sp.add_argument("--subtitle", default="Concert Grand Piano Solo", help="Opening subtitle")
    sp.add_argument("--credit", default="orangepyt-music  ·  Yamaha C5 Concert Grand", help="Opening credit line")
    sp.add_argument("--emblem", default="Yamaha C5", help="Piano fallboard emblem text")
    sp.add_argument("--workers", type=int, default=None, help="Parallel frame rendering workers (default: 6)")
    sp.add_argument("--preview", action="store_true", help="Render a single preview PNG instead of full MP4")
    sp.add_argument("--preview-sec", type=float, default=2.5, help="Timestamp in seconds for --preview")
    sp.set_defaults(func=_cmd_video)

    # pipeline
    sp = sub.add_parser("pipeline", help="End-to-end one-command pipeline: Video/Audio/MIDI -> PDF + Studio Audio + 1080p60 Video")
    sp.add_argument("source", help="Local audio/video/MIDI path or Bilibili URL/BV ID")
    sp.add_argument("-o", "--output", default="./outputs/song", help="Output directory")
    sp.add_argument("--title", default="", help="Song title")
    sp.add_argument("--subtitle", default="", help="Subtitle")
    sp.add_argument("--credit", default="", help="Video opening credit line")
    sp.add_argument("--emblem", default="", help="Override fallboard emblem text")
    sp.add_argument("--instrument", default=None, help="Piano style or solo instrument (e.g. yamaha_c5, steinway_d, felt_piano, rhodes_ep, lofi_upright, music_box, cello, gm:24)")
    sp.add_argument("--ensemble", default=None, choices=list(ENSEMBLE_PRESETS.keys()), help="Multi-instrument ensemble (e.g. piano_strings, piano_cello, rnb_trio, lofi_chill, cinematic_orchestra, music_box_lullaby)")
    sp.add_argument("--sf2", default=None, help="Explicit custom .sf2 SoundFont override")
    sp.add_argument("--start", type=float, default=None, help="Optional trim start in seconds")
    sp.add_argument("--end", type=float, default=None, help="Optional trim end in seconds")
    sp.add_argument("--key", default=None, help="Override key signature")
    sp.add_argument("--bpm", type=float, default=None, help="Override BPM")
    sp.add_argument("--device", choices=["cpu", "cuda"], default=None, help="Transcription device")
    sp.add_argument("--checkpoint", default=None, help="Explicit ByteDance .pth checkpoint")
    sp.add_argument("--workers", type=int, default=None, help="Video worker processes")
    sp.add_argument("--no-score", action="store_true", help="Skip PDF sheet music generation")
    sp.add_argument("--no-video", action="store_true", help="Skip 1080p60 video rendering")
    sp.set_defaults(func=_cmd_pipeline)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    return int(args.func(args, cfg))
