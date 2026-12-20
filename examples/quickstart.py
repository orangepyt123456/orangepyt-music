"""Quickstart Python API example for orangepyt-music.

Demonstrates generating:
  1. Grand-staff A4 vector sheet music PDF
  2. Multi-style piano renders (Yamaha C5, Felt Piano, Vintage Rhodes EP)
  3. Multi-instrument ensemble render (Piano + Lush Strings + Cello)
  4. 1080p60 photorealistic waterfall preview & video
"""

from pathlib import Path

from orangepyt_music.audio import render_ensemble_audio, render_instrument_audio
from orangepyt_music.config import load_config
from orangepyt_music.score import engrave_piano_pdf
from orangepyt_music.video import render_waterfall_preview


def main() -> None:
    cfg = load_config()
    midi_file = Path("outputs/sample.mid")
    out_dir = Path("outputs/quickstart_demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Engrave A4 vector piano sheet music PDF
    engrave_piano_pdf(
        midi_file,
        out_dir / "demo_score.pdf",
        cfg,
        title="Demo Piano Piece",
        subtitle="orangepyt-music Python API",
    )

    # 2. Render with different piano styles
    for style in ("yamaha_c5", "felt_piano", "rhodes_ep", "lofi_upright"):
        render_instrument_audio(
            midi_file,
            out_dir / f"demo_{style}.mp3",
            cfg,
            instrument=style,
            title=f"Demo ({style})",
        )

    # 3. Render multi-instrument ensemble (Piano + Strings + Cello)
    mp3_ens, emblem = render_ensemble_audio(
        midi_file,
        out_dir / "demo_piano_strings.mp3",
        cfg,
        ensemble_id="piano_strings",
        title="Demo Ensemble",
    )

    # 4. Generate 1080p60 photorealistic waterfall preview frame
    render_waterfall_preview(
        midi_file,
        mp3_ens,
        out_dir / "demo_preview.png",
        cfg,
        at_sec=2.0,
        title="Demo Ensemble",
        subtitle="Concert Grand + Lush Strings & Cello",
        fallboard_emblem=emblem,
    )


if __name__ == "__main__":
    main()
