#!/usr/bin/env python3
"""
Music Grokker — hybrid real-time analysis

Local DSP runs every ~93ms:  key · chord · BPM
Claude runs every 30s in background:  instruments · lyrics · style · lead sheet

System audio (Spotify, etc):
  1. python grokker.py --list          # find your monitor device
  2. python grokker.py --device N      # start with that device

File or mic:
  python grokker.py --file song.mp3
  python grokker.py --mic
"""

import argparse
import collections
import queue
import sys
import threading
import time

import numpy as np
import sounddevice as sd
import anthropic
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

try:
    import aubio                       # pip install aubio
    HAS_AUBIO = True
except ImportError:
    HAS_AUBIO = False

# ── constants ──────────────────────────────────────────────────────────────

HOP = 4096          # samples per DSP frame (~93 ms at 44100 Hz)
CLAUDE_SECS = 30    # seconds of audio buffered before each Claude call

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Schmuckler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52,
                   5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54,
                   4.75, 3.98, 2.69, 3.34, 3.17])

# Triad templates (root, third, fifth)
_MAJ_TMPL = np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0], dtype=float)
_MIN_TMPL = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0], dtype=float)

# ── shared state ───────────────────────────────────────────────────────────

class State:
    def __init__(self):
        self._lock = threading.Lock()
        self.key = "…"
        self.chord = "–"
        self.bpm = 0.0
        self.beat = False
        self.history: collections.deque = collections.deque(maxlen=24)
        self.claude_status = "waiting for 30s buffer"
        self.claude_text = ""

    # called from DSP thread
    def set_dsp(self, key, chord, bpm, beat):
        with self._lock:
            prev = self.chord
            self.key, self.bpm, self.beat = key, bpm, beat
            self.chord = chord
            if chord != prev and chord not in ("–", "N/C"):
                self.history.append(chord)

    # called from Claude thread
    def set_claude(self, status, text=None):
        with self._lock:
            self.claude_status = status
            if text is not None:
                self.claude_text = text

    def snapshot(self):
        with self._lock:
            return dict(
                key=self.key, chord=self.chord, bpm=self.bpm, beat=self.beat,
                history=list(self.history),
                claude_status=self.claude_status,
                claude_text=self.claude_text,
            )

# ── DSP helpers ────────────────────────────────────────────────────────────

def chroma_from_samples(samples: np.ndarray, sr: int) -> np.ndarray:
    """Compute a 12-bin chromagram from raw float32 mono samples."""
    window = np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(samples * window))
    freqs = np.fft.rfftfreq(len(samples), 1.0 / sr)

    chroma = np.zeros(12)
    for i in range(1, len(freqs)):
        f = freqs[i]
        if f < 27.5 or f > 4200.0:
            continue
        pc = int(round(12 * np.log2(f / 440.0) + 69)) % 12
        chroma[pc] += spectrum[i] ** 2

    mx = chroma.max()
    return chroma / mx if mx > 0 else chroma


def best_chord(chroma: np.ndarray) -> str:
    best, name = -1.0, "N/C"
    for root in range(12):
        for tmpl, suffix in ((_MAJ_TMPL, ""), (_MIN_TMPL, "m")):
            score = float(np.dot(chroma, np.roll(tmpl, root)))
            if score > best:
                best, name = score, NOTES[root] + suffix
    return name


def best_key(acc_chroma: np.ndarray) -> str:
    best, name = -np.inf, "C major"
    for root in range(12):
        for prof, label in ((_MAJOR, "major"), (_MINOR, "minor")):
            rotated = np.roll(prof, root)
            r = float(np.corrcoef(acc_chroma, rotated)[0, 1])
            if r > best:
                best, name = r, f"{NOTES[root]} {label}"
    return name

# ── Whisper + Claude background thread ────────────────────────────────────

CLAUDE_SYSTEM = """\
You are a music analyst. You will receive a text summary of a 30-second audio clip
extracted from a live stream (e.g. Spotify), including DSP-detected key, chords, BPM,
and a Whisper transcript of any vocals.

Produce a concise lead sheet update with these sections:

## Instruments
List everything you can identify from context and the transcript.

## Style
Genre, vibe, any notable production characteristics.

## Song Section
intro / verse / pre-chorus / chorus / bridge / solo / outro

## Chord Progression
Clean up and annotate the raw detected chords. Use standard notation (Am, Cmaj7, G7, etc).

## Lyrics
Clean up the Whisper transcript — fix obvious errors, add punctuation.
If instrumental write "Instrumental".
"""

def _load_whisper(model_size: str = "small"):
    import whisper
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return whisper.load_model(model_size, device=device)


def claude_thread(audio_q: queue.Queue, state: State, client: anthropic.Anthropic):
    try:
        _claude_thread_inner(audio_q, state, client)
    except Exception as exc:
        state.set_claude("thread crashed", text=f"CRASH: {exc}")


def _claude_thread_inner(audio_q: queue.Queue, state: State, client: anthropic.Anthropic):
    sr = getattr(claude_thread, "_sr", 44100)

    state.set_claude("loading Whisper model…")
    try:
        whisper_model = _load_whisper("small")
    except Exception as exc:
        state.set_claude("Whisper load failed", text=f"ERROR: {exc}")
        return

    state.set_claude("Whisper ready — buffering…")
    previous = ""
    chunk_n = 0

    while True:
        # Drain ~CLAUDE_SECS of audio
        clips, total_secs = [], 0.0
        while total_secs < CLAUDE_SECS:
            try:
                arr = audio_q.get(timeout=2.0)
                clips.append(arr)
                total_secs += len(arr) / sr
            except queue.Empty:
                if clips:
                    break

        if not clips:
            state.set_claude("no audio — is Spotify playing?")
            continue

        audio = np.concatenate(clips)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = np.clip(audio, -1.0, 1.0)

        chunk_n += 1

        # ── Whisper transcription ──
        state.set_claude(f"clip {chunk_n}: transcribing with Whisper…")
        try:
            import whisper as _whisper
            # Whisper wants float32 at 16kHz
            audio_16k = _whisper.audio.resample(audio.astype(np.float32), sr, 16000) \
                        if sr != 16000 else audio.astype(np.float32)
            result = whisper_model.transcribe(audio_16k, fp16=True, language="en")
            transcript = result["text"].strip() or "(no vocals detected)"
        except Exception as exc:
            transcript = f"(Whisper error: {exc})"

        # ── Snapshot current DSP state ──
        snap = state.snapshot()
        history = " → ".join(snap["history"][-16:]) or "–"
        bpm_str = f"{snap['bpm']:.0f} BPM" if snap["bpm"] > 10 else "unknown BPM"

        summary = (
            f"Clip {chunk_n} ({total_secs:.0f}s)\n"
            f"Key (DSP): {snap['key']}\n"
            f"Chords (DSP): {history}\n"
            f"Tempo (DSP): {bpm_str}\n"
            f"Whisper transcript: {transcript}\n"
        )

        user_text = (
            f"Previous analysis:\n{previous[-1200:]}\n\n"
            f"New clip data:\n{summary}\n\nContinue the lead sheet."
            if previous else
            f"Clip data:\n{summary}\n\nBuild a lead sheet from this."
        )

        # ── Stream Claude response ──
        state.set_claude(f"clip {chunk_n}: streaming…", text="")
        try:
            full = ""
            with client.messages.stream(
                model="claude-opus-4-6",
                max_tokens=1024,
                system=CLAUDE_SYSTEM,
                messages=[{"role": "user", "content": user_text}],
            ) as stream:
                for delta in stream.text_stream:
                    full += delta
                    state.set_claude(f"clip {chunk_n}: streaming…", text=full)
            if full:
                previous = full
                state.set_claude(f"clip {chunk_n}: done", text=full)
            else:
                state.set_claude(f"clip {chunk_n}: empty response", text="[no output]")
        except Exception as exc:
            state.set_claude(f"clip {chunk_n}: error", text=f"ERROR: {exc}")

# ── rich display ───────────────────────────────────────────────────────────

def render(snap: dict) -> Layout:
    beat_dot = "[bold red]●[/]" if snap["beat"] else "[dim]○[/]"
    bpm_str = f"{snap['bpm']:.0f}" if snap["bpm"] > 10 else "–"

    # ── top bar ──
    top = Layout(name="top", size=3)
    top.split_row(
        Layout(Panel(
            Text(snap["key"], justify="center", style="bold cyan"),
            title="Key", border_style="cyan"), name="k"),
        Layout(Panel(
            Text(snap["chord"], justify="center", style="bold yellow"),
            title="Chord", border_style="yellow"), name="c"),
        Layout(Panel(
            Text(f"{beat_dot}  {bpm_str} BPM", justify="center"),
            title="Tempo", border_style="green"), name="b"),
    )

    # ── progression strip ──
    prog = " → ".join(snap["history"][-14:]) or "–"
    prog_panel = Layout(Panel(
        Text(prog, style="white", no_wrap=True),
        title="Recent Chord Progression", border_style="dim"), size=3)

    # ── Claude panel ──
    body = snap["claude_text"][-1200:] if snap["claude_text"] else \
           "[dim]Waiting for first 30-second window…[/dim]"
    claude_panel = Layout(Panel(
        Text.from_markup(body),
        title=f"Claude — {snap['claude_status']}",
        border_style="magenta"))

    root = Layout()
    root.split_column(top, prog_panel, claude_panel)
    return root

# ── audio input modes ──────────────────────────────────────────────────────

def list_devices():
    print("\nAudio input devices:\n")
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] < 1:
            continue
        tag = "  ◀ monitor (use this for Spotify)" \
              if "monitor" in d["name"].lower() else ""
        print(f"  [{i:2d}] {d['name']}{tag}")
    print()
    print("On PulseAudio/PipeWire, look for a device with 'monitor' in its name.")
    print("If none appears, run:  pactl load-module module-null-sink")
    print("then set Spotify's output to that sink in pavucontrol.\n")


def auto_monitor() -> int | None:
    for i, d in enumerate(sd.query_devices()):
        if "monitor" in d["name"].lower() and d["max_input_channels"] > 0:
            return i
    return None


def open_stream(device, sr, hop, callback):
    info = sd.query_devices(device)
    channels = min(2, info["max_input_channels"])
    return sd.InputStream(
        device=device, samplerate=sr, channels=channels,
        blocksize=hop, dtype="float32", callback=callback,
    )


def load_file_audio(path: str) -> tuple[np.ndarray, int]:
    """Use ffmpeg to decode any audio file → float32 mono at 44100 Hz."""
    import subprocess
    cmd = ["ffmpeg", "-i", path, "-f", "f32le", "-ar", "44100",
           "-ac", "1", "-", "-loglevel", "quiet"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        sys.exit(f"ffmpeg error: {r.stderr.decode()}")
    return np.frombuffer(r.stdout, dtype=np.float32), 44100

# ── main ───────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--device", "-d", type=int, metavar="N",
                     help="Input device index for live capture")
    src.add_argument("--mic", action="store_true", help="Use default microphone")
    src.add_argument("--file", metavar="PATH", help="Analyze an audio file")
    ap.add_argument("--list", action="store_true", help="List input devices and exit")
    ap.add_argument("--no-claude", action="store_true",
                    help="Local DSP only — no Claude API calls")
    args = ap.parse_args()

    if args.list:
        list_devices()
        return

    # ── resolve device / audio source ──
    file_audio = None
    sr = 44100

    if args.file:
        file_audio, sr = load_file_audio(args.file)
        device = None
    elif args.mic:
        device = sd.default.device[0]
    else:
        device = args.device
        if device is None:
            device = auto_monitor()
            if device is None:
                sys.exit("No monitor device found.\n"
                         "Run with --list to see devices, then --device N.\n"
                         "Or use --mic for microphone input.")
            print(f"Using monitor device [{device}]: "
                  f"{sd.query_devices(device)['name']}\n")

    if device is not None:
        sr = int(sd.query_devices(device)["default_samplerate"])

    # ── queues and state ──
    dsp_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
    claude_q: queue.Queue[np.ndarray] = queue.Queue()
    state = State()
    client = anthropic.Anthropic()

    # Pass SR to claude_thread via attribute
    claude_thread._sr = sr  # type: ignore[attr-defined]

    # ── aubio tempo detector ──
    tempo_det = None
    if HAS_AUBIO:
        import aubio as _aubio
        tempo_det = _aubio.tempo("default", win_s=HOP * 2, hop_s=HOP,
                                 samplerate=sr)

    # ── audio callback ──
    def on_audio(indata, frames, t, status):
        mono = indata.mean(axis=1) if indata.ndim > 1 else indata[:, 0]
        try:
            dsp_q.put_nowait(mono.copy())
        except queue.Full:
            pass
        if not args.no_claude:
            # Store with SR info embedded via shape — just append
            try:
                claude_q.put_nowait(mono.copy())
            except queue.Full:
                pass

    # ── start Claude background thread ──
    if not args.no_claude:
        t = threading.Thread(target=claude_thread,
                             args=(claude_q, state, client), daemon=True)
        t.start()

    # ── DSP accumulators ──
    chroma_acc = np.zeros(12)
    key_hop_count = 0
    KEY_REFRESH_HOPS = max(1, int(sr * 4 / HOP))   # re-estimate key every ~4 s

    def feed_hop(hop: np.ndarray):
        nonlocal chroma_acc, key_hop_count

        # Chord
        chroma = chroma_from_samples(hop, sr)
        chord = best_chord(chroma)

        # Key (accumulate chroma, refresh every 4 s)
        chroma_acc += chroma
        key_hop_count += 1
        if key_hop_count % KEY_REFRESH_HOPS == 0:
            key = best_key(chroma_acc / key_hop_count)
        else:
            key = state.key

        # BPM
        bpm, beat = state.bpm, False
        if tempo_det is not None:
            hop_f32 = hop[:HOP].astype(np.float32) \
                      if len(hop) >= HOP \
                      else np.pad(hop.astype(np.float32), (0, HOP - len(hop)))
            hit = tempo_det(hop_f32 * 32767)
            bpm = float(tempo_det.get_bpm())
            beat = bool(hit[0] > 0)

        state.set_dsp(key, chord, bpm, beat)

    # ── run: live stream or file playback ──
    console = Console()

    with Live(render(state.snapshot()), refresh_per_second=10,
              console=console, screen=True) as live:

        if file_audio is not None:
            # Feed file frames into queues at real-time pace
            pos = 0
            hop_duration = HOP / sr
            while pos < len(file_audio):
                chunk = file_audio[pos: pos + HOP]
                pos += HOP
                if len(chunk) == 0:
                    break
                dsp_q.put(chunk)
                if not args.no_claude:
                    claude_q.put(chunk.copy())
                time.sleep(hop_duration)   # simulate real time
                try:
                    hop = dsp_q.get_nowait()
                    feed_hop(hop)
                except queue.Empty:
                    pass
                live.update(render(state.snapshot()))
        else:
            with open_stream(device, sr, HOP, on_audio):
                while True:
                    try:
                        hop = dsp_q.get(timeout=0.5)
                        feed_hop(hop)
                    except queue.Empty:
                        pass
                    live.update(render(state.snapshot()))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
