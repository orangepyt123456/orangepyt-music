from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from orangepyt_music.config import load_config
from orangepyt_music.ensemble import ENSEMBLE_PRESETS, build_ensemble_stems
from orangepyt_music.score import engrave_piano_pdf
from orangepyt_music.soundbanks import INSTRUMENT_PRESETS, get_instrument_preset
from orangepyt_music.transcribe import (
    clean_transcribed_notes,
    estimate_bpm,
    estimate_key_signature,
    load_notes_and_pedals_from_midi,
    write_faithful_midi,
)


def _make_sample_notes():
    """4-bar C major / A minor lyrical progression (C -> G -> Am -> F at 100 BPM)."""
    beat = 0.60  # 100 BPM
    chords = [
        ([48, 55], [64, 67, 72]),  # C
        ([43, 50], [62, 67, 71]),  # G
        ([45, 52], [64, 69, 72]),  # Am
        ([41, 48], [65, 69, 72]),  # F
    ]
    notes = []
    pedals = []
    for bar_idx, (bass, rh) in enumerate(chords):
        t0 = bar_idx * 4.0 * beat
        pedals.append({"onset": t0, "offset": t0 + 3.8 * beat})
        for b in bass:
            notes.append({"onset": t0, "offset": t0 + 3.6 * beat, "midi": b, "velocity": 72})
        for step, pitch in enumerate(rh + [rh[1]]):
            nt = t0 + step * beat
            notes.append({"onset": nt, "offset": nt + 0.9 * beat, "midi": pitch, "velocity": 84})
    return notes, pedals


class TestOrangePytMusic(unittest.TestCase):
    def test_instrument_presets_and_gm_range(self):
        for name in ("yamaha_c5", "steinway_d", "felt_piano", "rhodes_ep", "wurlitzer_ep", "lofi_upright", "music_box", "cello", "guzheng"):
            self.assertIn(name, INSTRUMENT_PRESETS)
            p = get_instrument_preset(name)
            self.assertEqual(p.id, name)

        gm_clarinet = get_instrument_preset("gm:71")
        self.assertEqual(gm_clarinet.gm_program, 71)
        self.assertEqual(gm_clarinet.category, "gm")

        with self.assertRaises(ValueError):
            get_instrument_preset("gm:200")
        with self.assertRaises(KeyError):
            get_instrument_preset("nonexistent_synth")

    def test_clean_key_bpm_and_midi_roundtrip(self):
        notes, pedals = _make_sample_notes()
        # Add a weak octave harmonic ghost that should be dropped
        notes_with_ghost = list(notes) + [{"onset": 0.01, "offset": 0.30, "midi": 60, "velocity": 32}]
        cleaned, dropped = clean_transcribed_notes(notes_with_ghost)
        self.assertEqual(dropped, 1)
        self.assertEqual(len(cleaned), len(notes))

        key_name, label = estimate_key_signature(cleaned)
        self.assertIn(key_name, ("C", "a"))
        self.assertTrue(len(label) > 0)

        bpm = estimate_bpm(cleaned)
        self.assertGreaterEqual(bpm, 85.0)
        self.assertLessEqual(bpm, 115.0)

        with tempfile.TemporaryDirectory() as td:
            mid_p = Path(td) / "sample.mid"
            write_faithful_midi(cleaned, pedals, mid_p)
            loaded_notes, loaded_pedals = load_notes_and_pedals_from_midi(mid_p)
            self.assertEqual(len(loaded_notes), len(cleaned))
            self.assertEqual(len(loaded_pedals), len(pedals))

    def test_all_ensemble_presets_generate_valid_stems(self):
        notes, pedals = _make_sample_notes()
        with tempfile.TemporaryDirectory() as td:
            mid_p = Path(td) / "sample.mid"
            write_faithful_midi(notes, pedals, mid_p)
            for ens_id in ENSEMBLE_PRESETS:
                preset, stems = build_ensemble_stems(mid_p, ens_id, Path(td) / f"stems_{ens_id}")
                self.assertEqual(preset.id, ens_id)
                self.assertGreaterEqual(len(stems), 2)
                for st in stems:
                    self.assertTrue(st.midi_path.is_file(), f"Missing stem MIDI for {ens_id}/{st.name}")
                    self.assertGreater(st.midi_path.stat().st_size, 40)

    def test_vector_pdf_engraving(self):
        notes, pedals = _make_sample_notes()
        cfg = load_config()
        with tempfile.TemporaryDirectory() as td:
            mid_p = Path(td) / "sample.mid"
            pdf_p = Path(td) / "sample.pdf"
            write_faithful_midi(notes, pedals, mid_p)
            out_pdf, pages = engrave_piano_pdf(mid_p, pdf_p, cfg, title="Unit Test Piano Score")
            self.assertTrue(out_pdf.is_file())
            self.assertGreaterEqual(pages, 1)
            self.assertGreater(out_pdf.stat().st_size, 2000)


if __name__ == "__main__":
    unittest.main()
