from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mido
import soundfile as sf

from .config import ProjectConfig
from .ensemble import StemSpec, build_ensemble_stems
from .soundbanks import InstrumentPreset, get_instrument_preset, resolve_preset_soundfont


def prepare_midi_for_preset(
    input_midi_path: Path,
    out_midi_path: Path,
    preset: InstrumentPreset,
    is_percussion: bool = False,
) -> Path:
    """Clone a MIDI file while applying the preset's GM bank/program change and
    expressive velocity sculpting (e.g., triggering soft velocity layers for Felt Piano).
    """
    mid = mido.MidiFile(str(input_midi_path))
    out = mido.MidiFile(ticks_per_beat=mid.ticks_per_beat)

    for tr in mid.tracks:
        new_tr = mido.MidiTrack()
        injected_program = False
        for msg in tr:
            if not is_percussion and not injected_program and not msg.is_meta:
                ch = getattr(msg, "channel", 0)
                if ch != 9:
                    if preset.gm_bank > 0:
                        new_tr.append(mido.Message("control_change", control=0, value=preset.gm_bank, channel=ch, time=0))
                    new_tr.append(mido.Message("program_change", program=preset.gm_program, channel=ch, time=0))
                    injected_program = True

            if not is_percussion and msg.type == "program_change" and getattr(msg, "channel", 0) != 9:
                new_tr.append(msg.copy(program=preset.gm_program))
            elif msg.type == "note_on" and msg.velocity > 0 and not is_percussion:
                v = int(round(msg.velocity * preset.velocity_scale + preset.velocity_bias))
                v = max(preset.velocity_min, min(preset.velocity_max, v))
                new_tr.append(msg.copy(velocity=v))
            else:
                new_tr.append(msg.copy())
        out.tracks.append(new_tr)

    out_midi_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(str(out_midi_path))
    return out_midi_path


def run_fluidsynth_wav(
    midi_path: Path,
    sf2_path: Path,
    out_wav_path: Path,
    cfg: ProjectConfig,
    preset: InstrumentPreset,
) -> Path:
    if not cfg.fluidsynth:
        raise FileNotFoundError(
            "FluidSynth executable not found. Run `orangepyt-music setup` or set paths.fluidsynth / ORANGEPYT_FLUIDSYNTH."
        )
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(cfg.fluidsynth),
        "-ni",
        "-g", f"{preset.gain:.2f}",
        "-r", str(cfg.sample_rate),
        "-O", "s24",
        "-R", "1",
        "-C", "1" if preset.chorus_enabled else "0",
        "-o", f"synth.reverb.room-size={preset.reverb_room:.2f}",
        "-o", f"synth.reverb.damp={preset.reverb_damp:.2f}",
        "-o", f"synth.reverb.width={preset.reverb_width:.2f}",
        "-o", f"synth.reverb.level={preset.reverb_level:.2f}",
        "-F", str(out_wav_path),
        str(sf2_path),
        str(midi_path),
    ]
    subprocess.run(cmd, check=True)
    return out_wav_path


def _master_audio_file(
    in_wav: Path,
    out_path: Path,
    cfg: ProjectConfig,
    fx_chain: str,
    title: str = "",
    artist: str = "",
    fade_out_sec: float = 2.0,
) -> Path:
    if not cfg.ffmpeg:
        raise FileNotFoundError("FFmpeg not found. Install FFmpeg or set paths.ffmpeg / ORANGEPYT_FFMPEG.")
    info = sf.info(str(in_wav))
    fade_start = max(0.0, info.duration - fade_out_sec - 0.2)

    filters = []
    if fx_chain:
        filters.append(fx_chain)
    filters.append(f"loudnorm=I={cfg.target_lufs:.1f}:TP={cfg.true_peak_db:.1f}:LRA=11")
    if info.duration > fade_out_sec + 1.0:
        filters.append(f"afade=t=out:st={fade_start:.2f}:d={fade_out_sec:.2f}")
    af = ",".join(filters)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()
    cmd = [
        str(cfg.ffmpeg), "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(in_wav),
        "-af", af,
        "-ar", str(cfg.sample_rate), "-ac", "2",
    ]
    if ext == ".mp3":
        cmd += ["-c:a", "libmp3lame", "-b:a", cfg.mp3_bitrate]
    elif ext == ".flac":
        cmd += ["-c:a", "flac"]
    elif ext == ".wav":
        cmd += ["-c:a", "pcm_s24le"]
    elif ext in (".m4a", ".aac"):
        cmd += ["-c:a", "aac", "-profile:a", "aac_low", "-b:a", "256k"]
    else:
        cmd += ["-c:a", "libmp3lame", "-b:a", cfg.mp3_bitrate]

    if title:
        cmd += ["-metadata", f"title={title}"]
    if artist:
        cmd += ["-metadata", f"artist={artist}"]
    cmd.append(str(out_path))
    subprocess.run(cmd, check=True)
    return out_path


def render_instrument_audio(
    midi_path: Path,
    out_audio_path: Path,
    cfg: ProjectConfig,
    instrument: str = "yamaha_c5",
    explicit_sf2: Optional[str] = None,
    work_dir: Optional[Path] = None,
    title: str = "",
    also_flac_path: Optional[Path] = None,
) -> Tuple[Path, InstrumentPreset]:
    """Render a MIDI file using any piano style or solo instrument preset into studio-mastered audio."""
    preset = get_instrument_preset(instrument)
    sf2 = resolve_preset_soundfont(preset, cfg, explicit_sf2=explicit_sf2)
    tmp_dir = work_dir or (out_audio_path.parent / "_audio_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    prepped_mid = tmp_dir / f"{midi_path.stem}_{preset.id.replace(':', '_')}.mid"
    raw_wav = tmp_dir / f"{midi_path.stem}_{preset.id.replace(':', '_')}_raw.wav"

    print(f"[audio] Instrument: {preset.name_zh} ({preset.id}) | SF2: {sf2.name}", flush=True)
    prepare_midi_for_preset(midi_path, prepped_mid, preset)
    run_fluidsynth_wav(prepped_mid, sf2, raw_wav, cfg, preset)

    artist = preset.name_en
    _master_audio_file(raw_wav, out_audio_path, cfg, preset.ffmpeg_fx, title=title or midi_path.stem, artist=artist)
    if also_flac_path is not None:
        _master_audio_file(raw_wav, also_flac_path, cfg, preset.ffmpeg_fx, title=title or midi_path.stem, artist=artist)

    raw_wav.unlink(missing_ok=True)
    print(f"[audio] Rendered mastered audio: {out_audio_path} ({out_audio_path.stat().st_size/1e6:.2f} MB)", flush=True)
    return out_audio_path, preset


def render_ensemble_audio(
    midi_path: Path,
    out_audio_path: Path,
    cfg: ProjectConfig,
    ensemble_id: str,
    lead_instrument_override: Optional[str] = None,
    explicit_lead_sf2: Optional[str] = None,
    work_dir: Optional[Path] = None,
    title: str = "",
    bpm_override: Optional[float] = None,
    also_flac_path: Optional[Path] = None,
) -> Tuple[Path, str]:
    """Arrange a solo MIDI into multi-instrument stems, render each stem through its
    optimal SoundFont (e.g., Salamander V3 for Piano + GeneralUser-GS for Strings/Cello/Bass/Drums),
    and mix/master them cleanly in FFmpeg.
    """
    if not cfg.ffmpeg:
        raise FileNotFoundError("FFmpeg not found. Install FFmpeg or set paths.ffmpeg / ORANGEPYT_FFMPEG.")

    tmp_dir = work_dir or (out_audio_path.parent / f"_ensemble_{ensemble_id}")
    ens_preset, stems = build_ensemble_stems(
        midi_path,
        ensemble_id=ensemble_id,
        stems_dir=tmp_dir / "stems",
        lead_instrument_override=lead_instrument_override,
        bpm_override=bpm_override,
    )

    print(f"[ensemble] {ens_preset.name_zh} ({len(stems)} stems)", flush=True)
    rendered_stems: List[Tuple[StemSpec, Path, InstrumentPreset]] = []
    max_dur = 0.0

    for idx, stem in enumerate(stems):
        inst_preset = get_instrument_preset(stem.instrument_id)
        sf2 = resolve_preset_soundfont(
            inst_preset, cfg,
            explicit_sf2=explicit_lead_sf2 if idx == 0 else None,
        )
        prepped = tmp_dir / f"{stem.name}_prepped.mid"
        wav = tmp_dir / f"{stem.name}_raw.wav"
        prepare_midi_for_preset(stem.midi_path, prepped, inst_preset, is_percussion=stem.is_percussion)
        print(f"  -> stem [{stem.name}] preset={inst_preset.id} gain={stem.gain_db:+.1f}dB sf2={sf2.name}", flush=True)
        run_fluidsynth_wav(prepped, sf2, wav, cfg, inst_preset)
        dur = sf.info(str(wav)).duration
        if dur > max_dur:
            max_dur = dur
        rendered_stems.append((stem, wav, inst_preset))

    # Build FFmpeg multi-stem filter_complex with per-stem EQ, panning, and gain
    cmd = [str(cfg.ffmpeg), "-y", "-hide_banner", "-loglevel", "warning"]
    for _, wav, _ in rendered_stems:
        cmd += ["-i", str(wav)]

    fc_parts: List[str] = []
    mix_labels: List[str] = []
    for i, (stem, _, inst_preset) in enumerate(rendered_stems):
        chain: List[str] = []
        if inst_preset.ffmpeg_fx and not stem.is_percussion:
            chain.append(inst_preset.ffmpeg_fx)
        if stem.stem_fx:
            chain.append(stem.stem_fx)
        if abs(stem.pan) > 0.01:
            # Gentle stereo balance pan (-1..+1)
            l_gain = math.cos((stem.pan + 1.0) * math.pi / 4.0) * 1.414
            r_gain = math.sin((stem.pan + 1.0) * math.pi / 4.0) * 1.414
            chain.append(f"pan=stereo|c0={l_gain:.3f}*c0|c1={r_gain:.3f}*c1")
        if abs(stem.gain_db) > 0.01:
            chain.append(f"volume={stem.gain_db:+.2f}dB")
        label = f"s{i}"
        fc_parts.append(f"[{i}:a]{','.join(chain) if chain else 'anull'}[{label}]")
        mix_labels.append(f"[{label}]")

    fade_start = max(0.0, max_dur - 2.2)
    master_tail = f"amix=inputs={len(rendered_stems)}:duration=longest:normalize=0,loudnorm=I={cfg.target_lufs:.1f}:TP={cfg.true_peak_db:.1f}:LRA=11"
    if max_dur > 3.0:
        master_tail += f",afade=t=out:st={fade_start:.2f}:d=2.0"
    fc_parts.append(f"{''.join(mix_labels)}{master_tail}[outa]")
    fc = ";".join(fc_parts)

    mixed_wav = tmp_dir / "ensemble_mixed.wav"
    subprocess.run(
        cmd + ["-filter_complex", fc, "-map", "[outa]", "-ar", str(cfg.sample_rate), "-ac", "2", "-c:a", "pcm_s24le", str(mixed_wav)],
        check=True,
    )

    # Encode final deliverable(s) without double loudnorm
    for target in [p for p in (out_audio_path, also_flac_path) if p is not None]:
        target.parent.mkdir(parents=True, exist_ok=True)
        ext = target.suffix.lower()
        enc = [str(cfg.ffmpeg), "-y", "-hide_banner", "-loglevel", "warning", "-i", str(mixed_wav), "-ar", str(cfg.sample_rate), "-ac", "2"]
        if ext == ".mp3":
            enc += ["-c:a", "libmp3lame", "-b:a", cfg.mp3_bitrate]
        elif ext == ".flac":
            enc += ["-c:a", "flac"]
        elif ext == ".wav":
            enc += ["-c:a", "pcm_s24le"]
        else:
            enc += ["-c:a", "libmp3lame", "-b:a", cfg.mp3_bitrate]
        enc += [
            "-metadata", f"title={title or midi_path.stem} ({ens_preset.name_en})",
            "-metadata", f"artist={ens_preset.name_en}",
            str(target),
        ]
        subprocess.run(enc, check=True)

    for _, wav, _ in rendered_stems:
        wav.unlink(missing_ok=True)
    mixed_wav.unlink(missing_ok=True)

    print(f"[ensemble] Saved mastered mix: {out_audio_path} ({out_audio_path.stat().st_size/1e6:.2f} MB)", flush=True)
    return out_audio_path, ens_preset.fallboard_emblem
