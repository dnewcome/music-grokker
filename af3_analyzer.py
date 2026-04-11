"""
Audio Flamingo 3 integration for Music Grokker.

Runs nvidia/audio-flamingo-3-hf locally to generate natural-language music
descriptions for each audio chunk, which Claude then compiles into a lead sheet.

Requirements:
  pip install torch transformers

Model is downloaded automatically from HuggingFace on first use (~several GB).
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Optional

DEFAULT_MODEL = "nvidia/audio-flamingo-3-hf"

# Prompt sent to AF3 for each audio chunk.
CHUNK_PROMPT = """\
You are an expert music analyst. Listen to this audio and describe:
1. Key and mode (e.g. A minor, Eb major)
2. Tempo feel and estimated BPM
3. Every instrument and voice you can identify
4. Genre and style
5. The structural section (intro / verse / chorus / bridge / solo / outro)
6. Chord progression — list chords in order using standard notation
7. Any lyrics you can make out (or "Instrumental" if none)

Be specific. Note uncertainty inline rather than omitting information.
"""


def load_model(model_name: str = DEFAULT_MODEL, device: str = "cpu"):
    """Load AF3 processor and model. Downloads from HuggingFace on first use."""
    try:
        from transformers import AutoModelForCausalLM, AutoProcessor  # noqa: PLC0415
    except ImportError as e:
        raise ImportError(
            "transformers is required for Audio Flamingo 3.\n"
            "  pip install torch transformers\n"
            f"Original error: {e}"
        ) from e

    print(f"Loading {model_name}…")
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map=device)
    model.eval()
    return processor, model


def describe_chunk(processor, model, wav_path: str, max_new_tokens: int = 400) -> str:
    """Run AF3 on a single WAV file and return its text description."""
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": CHUNK_PROMPT},
                {"type": "audio", "path": wav_path},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        conversation,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    ).to(model.device)

    import torch  # noqa: PLC0415
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)

    text = processor.batch_decode(
        outputs[:, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )[0]
    return text.strip()


def _write_chunk_wav(pcm_bytes: bytes, sample_rate: int, dst_path: str) -> None:
    """Write raw PCM bytes to a WAV file via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-f", "s16le",
        "-ar", str(sample_rate),
        "-ac", "1",
        "-i", "pipe:0",
        "-f", "wav",
        dst_path,
        "-y",
        "-loglevel", "quiet",
    ]
    result = subprocess.run(cmd, input=pcm_bytes, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed writing chunk WAV:\n"
            f"{result.stderr.decode(errors='replace')}"
        )


def analyze_file(
    audio_path: str,
    chunk_seconds: int = 30,
    model_name: str = DEFAULT_MODEL,
    device: str = "cpu",
) -> list[str]:
    """
    Analyze an audio file with AF3, returning one description string per chunk.

    Loads the model once then processes all chunks sequentially.
    """
    # Import here so the rest of music_grokker works without torch installed
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    # Reuse the PCM loading/chunking helpers from music_grokker
    from music_grokker import load_audio_file, chunk_pcm, SAMPLE_RATE  # noqa: PLC0415

    print(f"Loading audio: {audio_path}")
    pcm = load_audio_file(audio_path)
    chunks = chunk_pcm(pcm, chunk_seconds)
    duration = len(pcm) / (SAMPLE_RATE * 2)  # 2 bytes per sample (16-bit)
    print(f"Duration: {duration:.1f}s  →  {len(chunks)} chunk(s) of ~{chunk_seconds}s")

    processor, model = load_model(model_name, device)

    descriptions: list[str] = []
    for i, chunk in enumerate(chunks):
        print(f"\n── AF3 chunk {i + 1}/{len(chunks)} ──────────────────────────────────")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            _write_chunk_wav(chunk, SAMPLE_RATE, tmp_path)
            desc = describe_chunk(processor, model, tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
        print(desc)
        descriptions.append(desc)

    return descriptions
