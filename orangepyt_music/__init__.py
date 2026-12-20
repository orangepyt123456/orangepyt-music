"""orangepyt-music: End-to-end AI Piano Transcription, Sheet Music Engraving,
Multi-Style Piano / Multi-Instrument / Ensemble Studio Rendering,
and 1080p60 Photorealistic Piano Waterfall Video Generation.
"""

__version__ = "1.0.0"

from .config import ProjectConfig, load_config
from .soundbanks import (
    INSTRUMENT_PRESETS,
    SOUNDFONT_CATALOG,
    InstrumentPreset,
    get_instrument_preset,
    list_instrument_presets,
)
from .ensemble import (
    ENSEMBLE_PRESETS,
    EnsemblePreset,
    build_ensemble_stems,
    list_ensemble_presets,
)

__all__ = [
    "__version__",
    "ProjectConfig",
    "load_config",
    "INSTRUMENT_PRESETS",
    "SOUNDFONT_CATALOG",
    "InstrumentPreset",
    "get_instrument_preset",
    "list_instrument_presets",
    "ENSEMBLE_PRESETS",
    "EnsemblePreset",
    "build_ensemble_stems",
    "list_ensemble_presets",
]
