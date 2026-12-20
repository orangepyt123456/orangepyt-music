from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mido

from .transcribe import estimate_bpm, load_notes_and_pedals_from_midi


@dataclass(frozen=True)
class StemSpec:
    """One rendered stem inside a multi-instrument ensemble."""
    name: str
    midi_path: Path
    instrument_id: str          # Key into INSTRUMENT_PRESETS, or "gm:<n>", or "drums"
    gain_db: float = 0.0
    pan: float = 0.0            # -1.0 (left) .. +1.0 (right)
    stem_fx: str = ""
    is_percussion: bool = False


@dataclass(frozen=True)
class EnsemblePreset:
    id: str
    name_zh: str
    name_en: str
    description: str
    lead_instrument: str
    fallboard_emblem: str


ENSEMBLE_PRESETS: Dict[str, EnsemblePreset] = {
    "piano_strings": EnsemblePreset(
        id="piano_strings",
        name_zh="钢琴 + 交响弦乐铺底 + 大提琴",
        name_en="Concert Grand + Lush Strings & Cello",
        description="Yamaha C5 三角钢琴主奏，叠加温暖交响弦乐和声铺底与歌唱性大提琴低音声部，影视抒情大片质感。",
        lead_instrument="yamaha_c5",
        fallboard_emblem="Yamaha C5",
    ),
    "piano_cello": EnsemblePreset(
        id="piano_cello",
        name_zh="室内乐二重奏（施坦威钢琴 + 独奏大提琴）",
        name_en="Chamber Duet (Steinway Grand + Solo Cello)",
        description="温暖浑厚的施坦威三角钢琴与深情独奏大提琴对话，适合古典抒情与温柔慢歌。",
        lead_instrument="steinway_d",
        fallboard_emblem="Steinway & Sons",
    ),
    "rnb_trio": EnsemblePreset(
        id="rnb_trio",
        name_zh="R&B / Neo-Soul 三重奏（Rhodes 电钢 + 电贝斯 + 轻鼓点）",
        name_en="R&B / Neo-Soul Trio (Rhodes EP + Bass + Soft Groove)",
        description="复古 Rhodes 电钢琴主奏，配以温润指弹电贝斯律动与柔和摇摆 R&B 轻鼓点，极适合《红豆》等 R&B 改编。",
        lead_instrument="rhodes_ep",
        fallboard_emblem="Rhodes Mk I",
    ),
    "lofi_chill": EnsemblePreset(
        id="lofi_chill",
        name_zh="深夜治愈 Lo-Fi 合奏（毛毡钢琴 + 暖贝斯 + 轻刷鼓点）",
        name_en="Midnight Lo-Fi Ensemble (Felt Piano + Warm Bass + Brushed Beat)",
        description="贴耳柔和的毛毡/复古立式钢琴，融合温暖次低音贝斯与慵懒轻刷鼓点，治愈助眠氛围。",
        lead_instrument="felt_piano",
        fallboard_emblem="Felt Piano",
    ),
    "cinematic_orchestra": EnsemblePreset(
        id="cinematic_orchestra",
        name_zh="电影原声管弦合奏（大三角 + 弦乐团 + 大提琴 + 竖琴）",
        name_en="Cinematic Orchestra (Grand Piano + Strings + Cello + Harp)",
        description="全编配影视原声质感：钢琴主奏 + 宽广弦乐铺底 + 大提琴低音线条 + 乐句重拍竖琴琶音点缀。",
        lead_instrument="steinway_d",
        fallboard_emblem="Steinway & Sons",
    ),
    "music_box_lullaby": EnsemblePreset(
        id="music_box_lullaby",
        name_zh="童话摇篮曲（八音盒主旋律 + 竖琴伴奏）",
        name_en="Fairy-Tale Lullaby (Music Box + Concert Harp)",
        description="自动拆分右手高音为晶莹八音盒主旋律、左手低音为柔和竖琴和声床，纯净空灵。",
        lead_instrument="music_box",
        fallboard_emblem="Music Box",
    ),
}


def list_ensemble_presets() -> List[EnsemblePreset]:
    return list(ENSEMBLE_PRESETS.values())


def _save_single_track_midi(
    out_path: Path,
    notes: List[Tuple[float, float, int, int]],
    program: int = 0,
    channel: int = 0,
    pedals: Optional[List[Dict]] = None,
    track_name: str = "stem",
    total_dur_sec: float = 0.0,
) -> Path:
    """Write a millisecond-accurate single-channel MIDI stem."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpm = 125.0
    tpb = 480
    sec_per_tick = (60.0 / bpm) / tpb  # 1.0 ms/tick

    mid = mido.MidiFile(ticks_per_beat=tpb)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("track_name", name=track_name, time=0))
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    if channel != 9:
        tr.append(mido.Message("program_change", program=program, channel=channel, time=0))
    tr.append(mido.Message("control_change", control=7, value=115, channel=channel, time=0))
    tr.append(mido.Message("control_change", control=11, value=115, channel=channel, time=0))

    events: List[Tuple[int, int, mido.Message]] = []
    max_t = total_dur_sec
    for on_t, off_t, pitch, vel in notes:
        p = max(21, min(108, int(pitch))) if channel != 9 else max(27, min(87, int(pitch)))
        v = max(1, min(127, int(vel)))
        t0 = max(0.0, float(on_t))
        t1 = max(t0 + 0.04, float(off_t))
        events.append((int(round(t0 / sec_per_tick)), 1, mido.Message("note_on", note=p, velocity=v, channel=channel, time=0)))
        events.append((int(round(t1 / sec_per_tick)), 0, mido.Message("note_off", note=p, velocity=0, channel=channel, time=0)))
        if t1 > max_t:
            max_t = t1

    if pedals and channel != 9:
        for pd in pedals:
            p0 = max(0.0, float(pd["onset"]))
            p1 = max(p0 + 0.05, float(pd["offset"]))
            events.append((int(round(p0 / sec_per_tick)), 2, mido.Message("control_change", control=64, value=104, channel=channel, time=0)))
            events.append((int(round(p1 / sec_per_tick)), 0, mido.Message("control_change", control=64, value=0, channel=channel, time=0)))
            if p1 > max_t:
                max_t = p1

    eot_tick = int(round((max_t + 2.5) / sec_per_tick))
    events.sort(key=lambda x: (x[0], x[1]))
    cur = 0
    for tick, _, msg in events:
        msg.time = max(0, tick - cur)
        tr.append(msg)
        cur = tick
    tr.append(mido.MetaMessage("end_of_track", time=max(0, eot_tick - cur)))
    mid.save(str(out_path))
    return out_path


def _extract_harmonic_windows(
    notes: List[Dict],
    window_sec: float,
) -> List[Tuple[float, float, int, List[int], float]]:
    """Slice piece into musical harmonic windows (half-bar or bar).
    Returns list of (start_t, end_t, bass_midi, chord_midis_in_pad_range, avg_vel).
    """
    if not notes:
        return []
    t_start = min(float(n["onset"]) for n in notes)
    t_end = max(float(n["offset"]) for n in notes)
    n_win = max(1, int(math.ceil((t_end - t_start) / window_sec)))
    windows = []

    for w in range(n_win):
        w0 = t_start + w * window_sec
        w1 = w0 + window_sec
        in_win = [n for n in notes if float(n["onset"]) < w1 and float(n["offset"]) > w0 + 0.02]
        if not in_win:
            continue

        # Weight each pitch class by overlap duration * velocity
        pc_weight: Dict[int, float] = {}
        lowest_midi = 127
        vel_sum = 0.0
        for n in in_win:
            ov = min(w1, float(n["offset"])) - max(w0, float(n["onset"]))
            ov = max(0.05, ov)
            vel = float(n.get("velocity", 64))
            m = int(n["midi"])
            if m < lowest_midi:
                lowest_midi = m
            pc = m % 12
            pc_weight[pc] = pc_weight.get(pc, 0.0) + ov * (vel / 64.0)
            vel_sum += vel

        avg_vel = vel_sum / len(in_win)
        # Pick top 3 pitch classes (preferring harmony, avoiding adjacent semitone clashes)
        ranked_pcs = [pc for pc, _ in sorted(pc_weight.items(), key=lambda kv: kv[1], reverse=True)]
        chosen_pcs: List[int] = []
        for pc in ranked_pcs:
            if any(min((pc - c) % 12, (c - pc) % 12) == 1 for c in chosen_pcs):
                continue
            chosen_pcs.append(pc)
            if len(chosen_pcs) >= 3:
                break

        # Place pad voicings warmly in C4..G5 (MIDI 60..79) or C3..E4 depending on root
        pad_midis: List[int] = []
        base_oct = 56  # Ab3
        for idx, pc in enumerate(chosen_pcs):
            cand = base_oct + ((pc - (base_oct % 12)) % 12)
            if idx == 2 and cand < 64:
                cand += 12
            pad_midis.append(max(52, min(76, cand)))
        pad_midis = sorted(set(pad_midis))

        windows.append((w0, w1, lowest_midi, pad_midis, avg_vel))
    return windows


def _fit_pitch_range(midi: int, lo: int, hi: int) -> int:
    m = int(midi)
    while m < lo:
        m += 12
    while m > hi:
        m -= 12
    return m


def build_ensemble_stems(
    input_midi_path: Path,
    ensemble_id: str,
    stems_dir: Path,
    lead_instrument_override: Optional[str] = None,
    bpm_override: Optional[float] = None,
) -> Tuple[EnsemblePreset, List[StemSpec]]:
    """Transform a solo piano MIDI into a musically arranged multi-instrument stem set."""
    key = ensemble_id.strip().lower()
    if key not in ENSEMBLE_PRESETS:
        valid = ", ".join(sorted(ENSEMBLE_PRESETS.keys()))
        raise KeyError(f"Unknown ensemble '{ensemble_id}'. Available ensembles: {valid}")

    preset = ENSEMBLE_PRESETS[key]
    lead_inst = lead_instrument_override or preset.lead_instrument
    notes, pedals = load_notes_and_pedals_from_midi(input_midi_path)
    if not notes:
        raise ValueError(f"No notes found in {input_midi_path}")

    bpm = float(bpm_override or estimate_bpm(notes))
    beat_sec = 60.0 / bpm
    bar_sec = 4.0 * beat_sec
    t_first = min(float(n["onset"]) for n in notes)
    t_last = max(float(n["offset"]) for n in notes)

    stems_dir.mkdir(parents=True, exist_ok=True)
    lead_tuples = [(float(n["onset"]), float(n["offset"]), int(n["midi"]), int(n.get("velocity", 68))) for n in notes]

    # Common harmonic analysis windows
    win_half_bar = _extract_harmonic_windows(notes, window_sec=2.0 * beat_sec)
    win_full_bar = _extract_harmonic_windows(notes, window_sec=bar_sec)

    stems: List[StemSpec] = []

    if key == "piano_strings":
        lead_mid = _save_single_track_midi(
            stems_dir / "stem_01_piano.mid", lead_tuples, program=0, channel=0,
            pedals=pedals, track_name="Piano Lead", total_dur_sec=t_last,
        )
        stems.append(StemSpec(
            name="piano", midi_path=lead_mid, instrument_id=lead_inst,
            gain_db=0.0, pan=0.0,
        ))

        str_notes: List[Tuple[float, float, int, int]] = []
        cello_notes: List[Tuple[float, float, int, int]] = []
        for w0, w1, bass_m, pad_ms, avg_v in win_full_bar:
            pad_vel = int(max(34, min(68, round(avg_v * 0.68))))
            for pm in pad_ms:
                str_notes.append((w0 + 0.03, w1 - 0.04, pm, pad_vel))
            c_pitch = _fit_pitch_range(bass_m, 36, 55)
            c_vel = int(max(42, min(78, round(avg_v * 0.78))))
            cello_notes.append((w0 + 0.01, w1 - 0.05, c_pitch, c_vel))

        str_mid = _save_single_track_midi(
            stems_dir / "stem_02_strings.mid", str_notes, program=48, channel=1,
            track_name="String Ensemble Pad", total_dur_sec=t_last,
        )
        cello_mid = _save_single_track_midi(
            stems_dir / "stem_03_cello.mid", cello_notes, program=42, channel=2,
            track_name="Warm Cello Bass", total_dur_sec=t_last,
        )
        stems.append(StemSpec(
            name="strings", midi_path=str_mid, instrument_id="strings",
            gain_db=-9.5, pan=0.12,
            stem_fx="highpass=f=180,lowpass=f=6500",
        ))
        stems.append(StemSpec(
            name="cello", midi_path=cello_mid, instrument_id="cello",
            gain_db=-7.5, pan=-0.18,
            stem_fx="highpass=f=50,lowpass=f=3200",
        ))

    elif key == "piano_cello":
        lead_mid = _save_single_track_midi(
            stems_dir / "stem_01_piano.mid", lead_tuples, program=0, channel=0,
            pedals=pedals, track_name="Steinway Grand", total_dur_sec=t_last,
        )
        cello_notes = []
        for w0, w1, bass_m, _, avg_v in win_half_bar:
            c_pitch = _fit_pitch_range(bass_m, 38, 57)
            c_vel = int(max(46, min(84, round(avg_v * 0.84))))
            cello_notes.append((w0 + 0.01, w1 - 0.04, c_pitch, c_vel))
        cello_mid = _save_single_track_midi(
            stems_dir / "stem_02_cello.mid", cello_notes, program=42, channel=1,
            track_name="Solo Cello", total_dur_sec=t_last,
        )
        stems.append(StemSpec(name="piano", midi_path=lead_mid, instrument_id=lead_inst, gain_db=0.0, pan=-0.08))
        stems.append(StemSpec(
            name="cello", midi_path=cello_mid, instrument_id="cello",
            gain_db=-6.0, pan=0.22,
            stem_fx="highpass=f=55,lowpass=f=4500",
        ))

    elif key in ("rnb_trio", "lofi_chill"):
        is_rnb = (key == "rnb_trio")
        lead_mid = _save_single_track_midi(
            stems_dir / "stem_01_keys.mid", lead_tuples, program=4 if is_rnb else 0, channel=0,
            pedals=pedals, track_name="Keys Lead", total_dur_sec=t_last,
        )
        stems.append(StemSpec(name="keys", midi_path=lead_mid, instrument_id=lead_inst, gain_db=0.0, pan=0.0))

        # Electric Bass (GM 33 Fingered Electric Bass)
        bass_notes: List[Tuple[float, float, int, int]] = []
        for w0, w1, bass_m, _, avg_v in win_half_bar:
            bp = _fit_pitch_range(bass_m, 28, 45)
            bv = int(max(55, min(92, round(avg_v * 0.90))))
            dur = w1 - w0
            if is_rnb and dur >= 1.4 * beat_sec:
                # Warm R&B pocket: beat 1 + subtle syncopated pickup on +1.5 beat
                bass_notes.append((w0, w0 + 1.35 * beat_sec, bp, bv))
                bass_notes.append((w0 + 1.50 * beat_sec, w1 - 0.04, bp, int(bv * 0.78)))
            else:
                bass_notes.append((w0, w1 - 0.05, bp, bv))
        bass_mid = _save_single_track_midi(
            stems_dir / "stem_02_bass.mid", bass_notes, program=33, channel=1,
            track_name="Electric Bass", total_dur_sec=t_last,
        )
        stems.append(StemSpec(
            name="bass", midi_path=bass_mid, instrument_id="gm:33",
            gain_db=-5.5 if is_rnb else -6.5, pan=0.0,
            stem_fx="highpass=f=32,lowpass=f=900,equalizer=f=90:t=q:w=1.0:g=2.5",
        ))

        # Soft Neo-Soul / Lo-Fi Drum Groove on GM Channel 9 (skip very first & final bar for tasteful intro/outro)
        drum_notes: List[Tuple[float, float, int, int]] = []
        n_bars = max(1, int((t_last - t_first) / bar_sec))
        start_bar = 1 if n_bars >= 4 else 0
        end_bar = max(start_bar + 1, n_bars - 1) if n_bars >= 4 else n_bars
        swing = 0.032 * beat_sec if is_rnb else 0.042 * beat_sec

        for b in range(start_bar, end_bar):
            bt = t_first + b * bar_sec
            # Kick (36): beat 1 + soft ghost kick on beat 3.5
            drum_notes.append((bt, bt + 0.12, 36, 74 if is_rnb else 64))
            drum_notes.append((bt + 2.5 * beat_sec + swing, bt + 2.62 * beat_sec, 36, 56 if is_rnb else 48))
            # Soft Rimshot (37) / Snare (38) on beats 2 & 4
            snare_note = 37 if is_rnb else 38
            snare_vel = 62 if is_rnb else 48
            drum_notes.append((bt + 1.0 * beat_sec, bt + 1.12 * beat_sec, snare_note, snare_vel))
            drum_notes.append((bt + 3.0 * beat_sec, bt + 3.12 * beat_sec, snare_note, int(snare_vel * 0.94)))
            # Gentle Closed Hi-Hat (42) on swung 8ths
            for eighth in range(8):
                ht = bt + eighth * 0.5 * beat_sec + (swing if eighth % 2 == 1 else 0.0)
                h_vel = (44 if eighth % 2 == 0 else 28) if is_rnb else (34 if eighth % 2 == 0 else 22)
                drum_notes.append((ht, ht + 0.08, 42, h_vel))

        drum_mid = _save_single_track_midi(
            stems_dir / "stem_03_drums.mid", drum_notes, program=0, channel=9,
            track_name="Soft Groove Drums", total_dur_sec=t_last,
        )
        stems.append(StemSpec(
            name="drums", midi_path=drum_mid, instrument_id="gm:0",
            gain_db=-10.0 if is_rnb else -11.5, pan=0.0,
            stem_fx="highpass=f=40,lowpass=f=6800" if is_rnb else "highpass=f=55,lowpass=f=3600",
            is_percussion=True,
        ))

    elif key == "cinematic_orchestra":
        lead_mid = _save_single_track_midi(
            stems_dir / "stem_01_piano.mid", lead_tuples, program=0, channel=0,
            pedals=pedals, track_name="Concert Grand", total_dur_sec=t_last,
        )
        stems.append(StemSpec(name="piano", midi_path=lead_mid, instrument_id=lead_inst, gain_db=0.0, pan=0.0))

        str_notes, cello_notes, harp_notes = [], [], []
        for idx, (w0, w1, bass_m, pad_ms, avg_v) in enumerate(win_full_bar):
            pv = int(max(36, min(70, round(avg_v * 0.70))))
            for pm in pad_ms:
                str_notes.append((w0 + 0.04, w1 - 0.04, pm, pv))
            cp = _fit_pitch_range(bass_m, 36, 54)
            cello_notes.append((w0 + 0.01, w1 - 0.05, cp, int(max(44, min(80, round(avg_v * 0.80))))))
            # Gentle upward harp arpeggio sparkle every 2 bars
            if idx % 2 == 0 and pad_ms:
                arp = sorted(set([_fit_pitch_range(bass_m, 48, 60)] + pad_ms + [pad_ms[0] + 12]))
                for k, hp in enumerate(arp[:5]):
                    ht = w0 + k * 0.065
                    harp_notes.append((ht, min(w1, ht + 1.4), hp, int(max(40, min(72, round(avg_v * 0.72))))))

        stems.append(StemSpec(
            name="strings",
            midi_path=_save_single_track_midi(stems_dir / "stem_02_strings.mid", str_notes, program=48, channel=1, track_name="Strings", total_dur_sec=t_last),
            instrument_id="strings", gain_db=-8.5, pan=0.14, stem_fx="highpass=f=180,lowpass=f=7000",
        ))
        stems.append(StemSpec(
            name="cello",
            midi_path=_save_single_track_midi(stems_dir / "stem_03_cello.mid", cello_notes, program=42, channel=2, track_name="Cello", total_dur_sec=t_last),
            instrument_id="cello", gain_db=-7.0, pan=-0.20, stem_fx="highpass=f=48,lowpass=f=3200",
        ))
        stems.append(StemSpec(
            name="harp",
            midi_path=_save_single_track_midi(stems_dir / "stem_04_harp.mid", harp_notes, program=46, channel=3, track_name="Harp", total_dur_sec=t_last),
            instrument_id="harp", gain_db=-9.0, pan=-0.28, stem_fx="highpass=f=140",
        ))

    elif key == "music_box_lullaby":
        rh_notes = [(t0, t1, m, v) for (t0, t1, m, v) in lead_tuples if m >= 60]
        lh_notes = [(t0, t1, m, int(v * 0.88)) for (t0, t1, m, v) in lead_tuples if m < 60]
        if not rh_notes:
            rh_notes = lead_tuples
        if not lh_notes:
            lh_notes = [(t0, t1, max(36, m - 12), int(v * 0.75)) for (t0, t1, m, v) in lead_tuples]

        mb_mid = _save_single_track_midi(
            stems_dir / "stem_01_musicbox.mid", rh_notes, program=10, channel=0,
            track_name="Music Box Melody", total_dur_sec=t_last,
        )
        hp_mid = _save_single_track_midi(
            stems_dir / "stem_02_harp.mid", lh_notes, program=46, channel=1,
            pedals=pedals, track_name="Concert Harp Bed", total_dur_sec=t_last,
        )
        stems.append(StemSpec(name="music_box", midi_path=mb_mid, instrument_id="music_box", gain_db=0.0, pan=0.06))
        stems.append(StemSpec(name="harp", midi_path=hp_mid, instrument_id="harp", gain_db=-3.5, pan=-0.10))

    return preset, stems
