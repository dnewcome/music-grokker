"""
Hybrid-Net integration for Music Grokker.

Runs the DoMusic/Hybrid-Net models locally to extract structured musical data
(chords, key, BPM, beat, segment structure) from an audio file, then formats
that data as a text description for Claude to compile into a lead sheet.

Requirements:
  pip install torch torchaudio librosa

Model weights (not included in repo):
  Place .pth files in a directory and pass it as --hybrid-net MODELS_DIR:
    unet.pth    — source separation (U-Net)
    beat.pth    — beat / downbeat detection
    chord.pth   — chord recognition
    segment.pth — structure segmentation
    pitch.pth   — melody pitch tracking

  Models will load with random weights if .pth files are absent — useful for
  testing the pipeline, not for real analysis.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Path setup — adds hybrid_net/python to sys.path so aitabs.py imports work
# ---------------------------------------------------------------------------

_HYBRID_PYTHON = Path(__file__).parent / "hybrid_net" / "python"


def _ensure_path() -> None:
    p = str(_HYBRID_PYTHON)
    if p not in sys.path:
        sys.path.insert(0, p)


def _patch_lyrics() -> None:
    """Monkey-patch the unimplemented get_lyrics so the pipeline doesn't crash."""
    import utils  # noqa: PLC0415 — imported after path setup
    def _stub(waveform, sr, cfg):
        return [], None
    utils.get_lyrics = _stub


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------

_N_FFT = 4096
_HOP_LENGTH = 1024
_SAMPLE_RATE = 44100


def build_config(models_dir: Optional[str]) -> dict:
    """Build the AITabTranscription config, pointing at weights in models_dir."""
    md = Path(models_dir) if models_dir else None

    def _path(name: str) -> Optional[str]:
        if md:
            p = md / f"{name}.pth"
            if p.exists():
                return str(p)
        return None

    return {
        "n_channel": 2,
        "sources": 4,       # vocal, bass, drum, other
        "sample_rate": _SAMPLE_RATE,
        "spec": {
            "n_fft": _N_FFT,
            "hop_length": _HOP_LENGTH,
            "pad": True,
        },
        "tempo": {
            "hop_length": _HOP_LENGTH,
        },
        "separate": {
            "model_name": "unet",
            "model_path": _path("unet"),
            "model": {
                "sources": 4,
                "n_channel": 2,
            },
            "spec": {
                "n_fft": _N_FFT,
                "hop_length": _HOP_LENGTH,
                "pad": True,
                "n_time": 512,
            },
        },
        "beat": {
            "model_name": "beat",
            "model_path": _path("beat"),
            "model": {"source": 4},     # 4 source spectrograms passed by aitabs
        },
        "chord": {
            "model_name": "chord",
            "model_path": _path("chord"),
            "model": {},                 # defaults: n_freq=2048, n_classes=122
        },
        "segment": {
            "model_name": "segment",
            "model_path": _path("segment"),
            "model": {},                 # defaults: n_channel=2, n_freq=2048
        },
        "pitch": {
            "model_name": "pitch",
            "model_path": _path("pitch"),
            "model": {},
        },
        "lyrics": {},
    }


# ---------------------------------------------------------------------------
# Output formatter
# ---------------------------------------------------------------------------

def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def _compress_sequence(seq: list, seconds_per_frame: float) -> list[tuple[float, float, str]]:
    """
    Collapse a frame-indexed list into (start_s, end_s, label) run-length segments.
    Consecutive identical labels are merged.
    """
    if not seq:
        return []
    runs: list[tuple[float, float, str]] = []
    cur_label = seq[0]
    cur_start = 0.0
    for i, label in enumerate(seq[1:], start=1):
        if label != cur_label:
            runs.append((cur_start, i * seconds_per_frame, cur_label))
            cur_label = label
            cur_start = i * seconds_per_frame
    runs.append((cur_start, len(seq) * seconds_per_frame, cur_label))
    return runs


def format_analysis(result: dict) -> str:
    """Convert AITabTranscription output dict to human-readable text for Claude."""
    spf = _HOP_LENGTH / _SAMPLE_RATE  # seconds per frame ≈ 0.0232 s

    lines: list[str] = []

    # BPM
    bpm = result.get("bpm", [])
    bpm_val = bpm[0] if bpm else "unknown"
    lines.append(f"BPM: {bpm_val:.1f}" if isinstance(bpm_val, float) else f"BPM: {bpm_val}")

    # Key
    raw_key = result.get("key", "unknown")
    lines.append(f"Key: {raw_key}")

    # Song structure
    segments = result.get("segment", [])
    if segments:
        lines.append("\nSong Structure:")
        for start, end, label in _compress_sequence(segments, spf):
            if label in ("start", "end"):
                continue
            lines.append(f"  {_fmt_time(start)} – {_fmt_time(end)}: {label}")

    # Chord progression
    chords = result.get("chords", [])
    if chords:
        lines.append("\nChord Progression (time-stamped changes):")
        for start, end, chord in _compress_sequence(chords, spf):
            if chord in ("N", "X"):   # no-chord / unknown — skip
                continue
            # Normalise Hybrid-Net notation (C:maj → C, C:min → Cm, etc.)
            lines.append(f"  {_fmt_time(start)}: {_normalise_chord(chord)}")

    # Lyrics (if any came through)
    lyrics = result.get("lyrics", [])
    if lyrics:
        lines.append("\nLyrics:")
        for item in lyrics:
            lines.append(f"  {item}")

    return "\n".join(lines)


def _normalise_chord(chord: str) -> str:
    """Convert Hybrid-Net chord labels (e.g. 'C#:min7') to readable form."""
    if ":" not in chord:
        return chord
    root, quality = chord.split(":", 1)
    quality_map = {
        "maj": "",
        "min": "m",
        "7": "7",
        "maj7": "maj7",
        "min7": "m7",
        "6": "6",
        "m6": "m6",
        "sus2": "sus2",
        "sus4": "sus4",
        "5": "5",
    }
    return root + quality_map.get(quality, f"({quality})")


# ---------------------------------------------------------------------------
# Audio preparation
# ---------------------------------------------------------------------------

def _to_stereo_wav(src_path: str, dst_path: str) -> None:
    """Re-encode any audio file to stereo 44.1 kHz WAV using ffmpeg."""
    cmd = [
        "ffmpeg", "-i", src_path,
        "-f", "wav",
        "-ar", str(_SAMPLE_RATE),
        "-ac", "2",
        dst_path,
        "-y",
        "-loglevel", "quiet",
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed converting to stereo WAV:\n"
            f"{result.stderr.decode(errors='replace')}"
        )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_analysis(audio_path: str, models_dir: Optional[str] = None,
                 device: str = "cpu") -> str:
    """
    Run Hybrid-Net analysis on an audio file.

    Returns a formatted text description suitable for passing to Claude.
    Requires torch, torchaudio, librosa to be installed.
    """
    _ensure_path()
    _patch_lyrics()

    try:
        from aitabs import AITabTranscription  # noqa: PLC0415
    except ImportError as e:
        raise ImportError(
            "Cannot import Hybrid-Net. Ensure hybrid_net submodule is initialised "
            "and torch/torchaudio/librosa are installed.\n"
            f"  git submodule update --init\n"
            f"  pip install torch torchaudio librosa\n"
            f"Original error: {e}"
        ) from e

    config = build_config(models_dir)
    transcriber = AITabTranscription(config)

    # Hybrid-Net needs a stereo 44.1 kHz WAV file path
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        _to_stereo_wav(audio_path, tmp_path)
        result, _ = transcriber.transcribe(tmp_path, device=device)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return format_analysis(result)
