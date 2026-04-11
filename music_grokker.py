#!/usr/bin/env python3
"""
Music Grokker - Real-time music analysis using Claude

Analyzes key, instruments, style, song sections, chord progressions,
and lyrics from audio — streaming output as it analyzes.

Usage:
  python music_grokker.py song.mp3                        # analyze with Claude audio
  python music_grokker.py --mic                           # live microphone input
  python music_grokker.py song.flac --chunk 20            # 20-second chunks
  python music_grokker.py song.mp3 --hybrid-net           # Hybrid-Net pre-analysis
  python music_grokker.py song.mp3 --hybrid-net ./models  # with model weights dir
"""

import anthropic
import argparse
import base64
import io
import os
import sys
import wave
from typing import Optional

# ---------------------------------------------------------------------------
# Audio config
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16_000   # 16 kHz — sufficient for analysis, keeps payload small
CHANNELS = 1           # mono
SAMPLE_WIDTH = 2       # 16-bit PCM

DEFAULT_CHUNK_SECONDS = 30

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You are an expert music analyst, transcriptionist, and lead sheet writer.
You will receive audio segments of a piece of music.

For each segment output the following sections (use these exact headers):

## Key
State the musical key and mode (e.g. "A minor", "Eb major", "D Dorian").

## Instruments
List every instrument and voice you can identify.

## Style
Describe the genre, subgenre, tempo feel, and any notable production style.
Include an estimated BPM if you can judge it.

## Song Section
Identify the structural section: intro / verse / pre-chorus / chorus /
bridge / solo / interlude / outro / tag. If you hear a transition, note both.

## Chord Progression
Write the chords in order as they occur, using standard notation
(e.g. Cmaj7 – Am7 – Fmaj7 – G7). Include repeats where it helps readability.
Bracket uncertain chords: [Dm?].

## Lyrics
Transcribe any vocals word for word. Mark unclear words [?].
If the segment is instrumental write "Instrumental".

---
Be specific. Make your best assessment even when uncertain — note uncertainty
inline rather than omitting the information.
"""

CONTINUATION_PROMPT = """\
Here is the next segment of the same song.

Previous analysis so far:
{previous}

Continue building the lead sheet for this new segment.
- Confirm or correct the key if anything has shifted.
- Note any instruments entering or leaving.
- Identify the current song section.
- Continue the chord progression.
- Transcribe lyrics.

Focus on what is *new or different* in this segment.
"""

COMPILE_PROMPT = """\
You have analyzed all segments of a song. Here are the per-segment analyses:

{segments}

Now compile a clean, complete, well-formatted lead sheet.
Include:
1. Song key and estimated tempo
2. Instrument list
3. Style / genre summary
4. Song structure map (e.g. Intro → Verse 1 → Chorus → ...)
5. Full chord chart organized by section with measure repeats
6. Full lyrics organized by section (if applicable)

Format it so a musician could sight-read from it.
"""

# ---------------------------------------------------------------------------
# Hybrid-Net prompts (used when --hybrid-net is passed)
# ---------------------------------------------------------------------------

HYBRID_SYSTEM_PROMPT = """\
You are an expert music analyst and lead sheet writer.
You will receive structured musical data extracted from an audio file by
Hybrid-Net — a specialized music information retrieval model.

The data includes: BPM, key, time-stamped chord changes, song structure
sections (intro/verse/chorus/bridge/etc.), and optionally lyrics.

From this data, produce a clean, complete lead sheet.
Include:

## Key & Tempo
State the key and BPM.

## Instruments / Style
Infer likely instrumentation and genre from the key, chord vocabulary, and
structure. Note this is inferred — you did not hear the audio directly.

## Song Structure
List sections in order with timestamps.

## Chord Chart
Organize chords by section. Use standard notation (e.g. Cmaj7, Am7, F, G).
Where chords repeat within a section, use bar lines or repeat signs.

## Lyrics
Include if provided in the input data. Otherwise write "Not available."

---
Be specific. Where the input data is ambiguous, make your best judgement and
note it.
"""

HYBRID_USER_PROMPT = """\
Here is the structured musical analysis from Hybrid-Net:

{analysis}

Please compile this into a complete lead sheet.
"""

# ---------------------------------------------------------------------------
# Audio utilities
# ---------------------------------------------------------------------------

def pcm_to_wav_b64(pcm_bytes: bytes) -> str:
    """Encode raw 16-bit mono PCM as a base64 WAV string."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm_bytes)
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


def load_audio_file(path: str) -> bytes:
    """
    Convert any audio file to raw 16-bit mono PCM at SAMPLE_RATE using ffmpeg.
    Returns raw PCM bytes.
    """
    import subprocess
    cmd = [
        "ffmpeg", "-i", path,
        "-f", "s16le",
        "-ar", str(SAMPLE_RATE),
        "-ac", str(CHANNELS),
        "-",
        "-loglevel", "quiet",
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace")
        raise RuntimeError(f"ffmpeg failed:\n{stderr}")
    return result.stdout


def chunk_pcm(pcm_bytes: bytes, chunk_seconds: int) -> list[bytes]:
    """Split PCM bytes into chunks of chunk_seconds each."""
    bytes_per_second = SAMPLE_RATE * SAMPLE_WIDTH
    chunk_size = chunk_seconds * bytes_per_second
    min_size = bytes_per_second  # discard chunks shorter than 1 second

    chunks = []
    for i in range(0, len(pcm_bytes), chunk_size):
        chunk = pcm_bytes[i : i + chunk_size]
        if len(chunk) >= min_size:
            chunks.append(chunk)
    return chunks


# ---------------------------------------------------------------------------
# Claude analysis
# ---------------------------------------------------------------------------

def analyze_chunk(
    client: anthropic.Anthropic,
    wav_b64: str,
    chunk_index: int,
    total_chunks: int | str,
    previous_analysis: Optional[str],
) -> str:
    """Stream analysis of one audio chunk. Returns the full response text."""
    start_s = chunk_index * DEFAULT_CHUNK_SECONDS  # approximate — display only

    print(f"\n{'━' * 64}")
    if isinstance(total_chunks, int):
        print(f"  Segment {chunk_index + 1} / {total_chunks}  (~{start_s}s)")
    else:
        print(f"  Segment {chunk_index + 1}  (~{start_s}s)")
    print(f"{'━' * 64}\n")

    if previous_analysis:
        user_text = CONTINUATION_PROMPT.format(previous=previous_analysis[-3000:])
    else:
        user_text = "Please analyze this music and build a lead sheet."

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "audio",
                    "source": {
                        "type": "base64",
                        "media_type": "audio/wav",
                        "data": wav_b64,
                    },
                },
                {"type": "text", "text": user_text},
            ],
        }
    ]

    full_text = ""
    with client.messages.stream(
        model="claude-opus-4-6",
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=messages,
    ) as stream:
        for delta in stream.text_stream:
            print(delta, end="", flush=True)
            full_text += delta

    print()  # trailing newline
    return full_text


def compile_lead_sheet(client: anthropic.Anthropic, segment_analyses: list[str]) -> None:
    """Ask Claude to compile all segment analyses into a final lead sheet."""
    segments_text = "\n\n".join(
        f"--- Segment {i + 1} ---\n{text}"
        for i, text in enumerate(segment_analyses)
    )

    print(f"\n{'━' * 64}")
    print("  FINAL COMPILED LEAD SHEET")
    print(f"{'━' * 64}\n")

    with client.messages.stream(
        model="claude-opus-4-6",
        max_tokens=4096,
        messages=[
            {
                "role": "user",
                "content": COMPILE_PROMPT.format(segments=segments_text),
            }
        ],
    ) as stream:
        for delta in stream.text_stream:
            print(delta, end="", flush=True)
    print()


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def run_file_mode(client: anthropic.Anthropic, path: str, chunk_seconds: int) -> None:
    print(f"\nLoading: {path}")
    try:
        pcm = load_audio_file(path)
    except FileNotFoundError:
        print("ffmpeg not found. Install it:")
        print("  macOS:  brew install ffmpeg")
        print("  Ubuntu: sudo apt install ffmpeg")
        sys.exit(1)
    except RuntimeError as e:
        print(f"Error loading audio: {e}")
        sys.exit(1)

    duration = len(pcm) / (SAMPLE_RATE * SAMPLE_WIDTH)
    chunks = chunk_pcm(pcm, chunk_seconds)
    print(f"Duration: {duration:.1f}s  →  {len(chunks)} segment(s) of ~{chunk_seconds}s each")

    analyses: list[str] = []
    previous: Optional[str] = None

    for i, chunk in enumerate(chunks):
        wav_b64 = pcm_to_wav_b64(chunk)
        analysis = analyze_chunk(client, wav_b64, i, len(chunks), previous)
        analyses.append(analysis)
        previous = analysis

    if len(analyses) > 1:
        compile_lead_sheet(client, analyses)


def run_mic_mode(client: anthropic.Anthropic, chunk_seconds: int) -> None:
    try:
        import sounddevice as sd  # type: ignore
        import numpy as np        # type: ignore
    except ImportError:
        print("Microphone mode requires extra packages:")
        print("  pip install sounddevice numpy")
        sys.exit(1)

    chunk_samples = SAMPLE_RATE * chunk_seconds
    print(f"\nListening via microphone — {chunk_seconds}s chunks. Ctrl+C to stop.\n")

    analyses: list[str] = []
    previous: Optional[str] = None
    chunk_index = 0

    try:
        while True:
            print(f"🎙  Recording chunk {chunk_index + 1}...")
            audio = sd.rec(
                chunk_samples,
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="int16",
            )
            sd.wait()

            pcm = audio.tobytes()
            wav_b64 = pcm_to_wav_b64(pcm)
            analysis = analyze_chunk(client, wav_b64, chunk_index, "?", previous)
            analyses.append(analysis)
            previous = analysis
            chunk_index += 1

    except KeyboardInterrupt:
        print("\n\nStopped.")
        if len(analyses) > 1:
            compile_lead_sheet(client, analyses)


# ---------------------------------------------------------------------------
# Hybrid-Net mode
# ---------------------------------------------------------------------------

def run_hybrid_net_mode(
    client: anthropic.Anthropic,
    path: str,
    models_dir: Optional[str],
    device: str,
) -> None:
    """Analyze a file with Hybrid-Net then compile a lead sheet with Claude."""
    from hybrid_net_analyzer import run_analysis

    print(f"\nLoading: {path}")
    print("Running Hybrid-Net analysis (this may take a while on CPU)…\n")

    try:
        structured = run_analysis(path, models_dir=models_dir, device=device)
    except ImportError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except RuntimeError as e:
        print(f"Error during Hybrid-Net analysis: {e}")
        sys.exit(1)

    print("── Hybrid-Net output ──────────────────────────────────────────────")
    print(structured)
    print("───────────────────────────────────────────────────────────────────\n")

    print(f"\n{'━' * 64}")
    print("  LEAD SHEET (compiled by Claude)")
    print(f"{'━' * 64}\n")

    with client.messages.stream(
        model="claude-opus-4-6",
        max_tokens=4096,
        system=HYBRID_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": HYBRID_USER_PROMPT.format(analysis=structured),
            }
        ],
    ) as stream:
        for delta in stream.text_stream:
            print(delta, end="", flush=True)
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Music Grokker — streaming music analysis with Claude",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("file", nargs="?", help="Audio file to analyze (mp3, wav, flac, …)")
    source.add_argument("--mic", action="store_true", help="Use microphone input")
    parser.add_argument(
        "--chunk",
        type=int,
        default=DEFAULT_CHUNK_SECONDS,
        metavar="SECONDS",
        help=f"Length of each analysis segment (default: {DEFAULT_CHUNK_SECONDS})",
    )
    parser.add_argument(
        "--hybrid-net",
        nargs="?",
        const="",           # flag present but no value
        metavar="MODELS_DIR",
        help=(
            "Use Hybrid-Net for local pre-analysis before Claude compiles the "
            "lead sheet. Optionally pass the directory containing .pth weight "
            "files (unet.pth, beat.pth, chord.pth, segment.pth, pitch.pth). "
            "Requires: pip install torch torchaudio librosa"
        ),
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="PyTorch device for Hybrid-Net (e.g. cpu, cuda, mps). Default: cpu",
    )

    args = parser.parse_args()

    if not args.file and not args.mic:
        parser.print_help()
        sys.exit(1)

    client = anthropic.Anthropic()

    if args.mic:
        if args.hybrid_net is not None:
            print("--hybrid-net is not supported with --mic (requires a file input)")
            sys.exit(1)
        run_mic_mode(client, args.chunk)
    else:
        if not os.path.exists(args.file):
            print(f"File not found: {args.file}")
            sys.exit(1)
        if args.hybrid_net is not None:
            models_dir = args.hybrid_net if args.hybrid_net else None
            run_hybrid_net_mode(client, args.file, models_dir, args.device)
        else:
            run_file_mode(client, args.file, args.chunk)


if __name__ == "__main__":
    main()
