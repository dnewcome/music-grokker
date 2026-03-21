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

# ── pure-numpy tempo detector (fallback when aubio unavailable) ─────────────

class SimpleTempoDet:
    """Onset detector using short/long energy ratio. Drop-in aubio.tempo fallback."""

    def __init__(self, sr: int, hop: int):
        self._sr = sr
        self._hop = hop
        self._short = 0.0   # ~180ms smoothing
        self._long = 0.0    # ~2s smoothing
        self._onset_frames: collections.deque = collections.deque(maxlen=32)
        self._frame = 0
        self._bpm = 0.0
        self._cooldown = 0
        self._min_interval = max(1, int(sr * 0.35 / hop))  # ~170 BPM max

    def __call__(self, samples: np.ndarray) -> np.ndarray:
        self._frame += 1
        audio = samples.astype(np.float32) / 32768.0
        energy = float(np.mean(audio ** 2))

        self._short = 0.4 * energy + 0.6 * self._short   # ~2-3 hop window
        self._long  = 0.05 * energy + 0.95 * self._long  # ~20 hop window

        # onset: local energy spike above the long-term average
        is_onset = (self._short > 1.4 * self._long + 1e-6
                    and self._cooldown == 0
                    and self._frame > 10)  # skip warmup frames

        if is_onset:
            self._onset_frames.append(self._frame)
            # cooldown: full beat interval so we can't fire twice per beat
            beat_frames = (int(60.0 * self._sr / (self._bpm * self._hop))
                           if self._bpm > 0 else self._min_interval)
            self._cooldown = max(self._min_interval, beat_frames - 1)

            if len(self._onset_frames) >= 4:
                intervals = np.diff(list(self._onset_frames))
                med = float(np.median(intervals))
                if med > 0:
                    bpm = 60.0 * self._sr / (med * self._hop)
                    while bpm > 240:
                        bpm /= 2
                    while bpm < 40:
                        bpm *= 2
                    self._bpm = bpm

        if self._cooldown > 0:
            self._cooldown -= 1

        return np.array([1.0 if is_onset else 0.0])

    def get_bpm(self) -> float:
        return self._bpm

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
        self.af3_text = ""
        self.af3_status = "…"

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

    def set_af3(self, status, text=None):
        with self._lock:
            self.af3_status = status
            if text is not None:
                self.af3_text = text

    def snapshot(self):
        with self._lock:
            return dict(
                key=self.key, chord=self.chord, bpm=self.bpm, beat=self.beat,
                history=list(self.history),
                claude_status=self.claude_status,
                claude_text=self.claude_text,
                af3_text=self.af3_text,
                af3_status=self.af3_status,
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

# ── Audio Flamingo 2 + Claude background thread ───────────────────────────

CLAUDE_SYSTEM_BASE = """\
You are a music analyst. You will receive a summary of a 30-second audio clip
extracted from a live stream (e.g. Spotify), including DSP-detected key, chords, BPM,
and an Audio Flamingo 2 description of the audio content.

Produce a concise lead sheet update with these sections:

## Instruments
List everything you can identify.

## Style
Genre, vibe, any notable production characteristics.

## Song Section
intro / verse / pre-chorus / chorus / bridge / solo / outro

## Chord Progression
Clean up and annotate the raw detected chords. Use standard notation (Am, Cmaj7, G7, etc).
"""

CLAUDE_SYSTEM_WITH_LYRICS = CLAUDE_SYSTEM_BASE + """\

## Lyrics
Clean up the Whisper transcript — fix obvious errors, add punctuation.
If instrumental write "Instrumental".
"""

AF3_MODEL_IDS = {
    "3": "nvidia/audio-flamingo-3-hf",
}

AF3_PROMPT = (
    "This is a 30-second clip of music. Describe: what instruments are playing, "
    "the genre and style, the energy and mood, and any other notable musical characteristics. "
    "Be concise."
)


def _load_flamingo(model_size: str = "3"):
    from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor
    model_id = AF3_MODEL_IDS.get(model_size, AF3_MODEL_IDS["3"])
    processor = AutoProcessor.from_pretrained(model_id)
    model = AudioFlamingo3ForConditionalGeneration.from_pretrained(model_id, device_map="auto")
    return processor, model


def _flamingo_describe(processor, model, wav_path: str) -> str:
    conversation = [{
        "role": "user",
        "content": [
            {"type": "text", "text": AF3_PROMPT},
            {"type": "audio", "path": wav_path},
        ],
    }]
    inputs = processor.apply_chat_template(
        conversation, tokenize=True,
        add_generation_prompt=True, return_dict=True,
    ).to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=300)
    return processor.batch_decode(
        outputs[:, inputs.input_ids.shape[1]:],
        skip_special_tokens=True,
    )[0].strip()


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
    import tempfile, wave as _wave
    sr = getattr(claude_thread, "_sr", 44100)
    flamingo_model_size = getattr(claude_thread, "_flamingo_model", "3")
    use_whisper = getattr(claude_thread, "_use_whisper", False)

    state.set_af3("loading AF3 (first run may download ~6GB)…")
    try:
        af2_processor, af2_model = _load_flamingo(flamingo_model_size)
    except Exception as exc:
        state.set_af3("load failed", text=f"ERROR: {exc}")
        return

    whisper_model = None
    if use_whisper:
        state.set_claude("loading Whisper model…")
        try:
            whisper_model = _load_whisper("small")
        except Exception as exc:
            state.set_claude("Whisper load failed (continuing without lyrics)",
                             text=f"WARNING: {exc}")

    claude_system = CLAUDE_SYSTEM_WITH_LYRICS if whisper_model else CLAUDE_SYSTEM_BASE

    state.set_af3("buffering…")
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

        # ── Write chunk to temp WAV for AF3 ──
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            import soundfile as _sf
            _sf.write(tmp_path, audio, sr)
        except ImportError:
            # fallback: write raw PCM via wave module
            import wave as _wave_mod
            pcm = (audio * 32767).astype(np.int16)
            with _wave_mod.open(tmp_path, "w") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())

        # ── AF3 music description ──
        state.set_af3(f"clip {chunk_n}: analyzing…")
        try:
            af2_description = _flamingo_describe(af2_processor, af2_model, tmp_path)
            state.set_af3(f"clip {chunk_n}: done", text=af2_description)
        except Exception as exc:
            import traceback
            af2_description = None
            state.set_af3(f"clip {chunk_n}: error", text=f"ERROR:\n{traceback.format_exc()}")
        finally:
            import os; os.unlink(tmp_path)

        # ── Optional Whisper lyrics ──
        transcript = None
        if whisper_model is not None:
            state.set_claude(f"clip {chunk_n}: Whisper transcribing…")
            try:
                import whisper as _whisper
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

        if af2_description is None:
            continue  # error already displayed, wait for next clip

        summary = (
            f"Clip {chunk_n} ({total_secs:.0f}s)\n"
            f"Key (DSP): {snap['key']}\n"
            f"Chords (DSP): {history}\n"
            f"Tempo (DSP): {bpm_str}\n"
            f"AF3 description: {af2_description}\n"
        )
        if transcript is not None:
            summary += f"Whisper transcript: {transcript}\n"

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
                system=claude_system,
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

    # ── AF3 panel ──
    af3_body = snap["af3_text"][-600:] if snap["af3_text"] else \
               "[dim]Waiting for first 30-second window…[/dim]"
    af3_panel = Layout(Panel(
        Text.from_markup(af3_body),
        title=f"AF3 — {snap['af3_status']}",
        border_style="blue"))

    # ── Claude panel ──
    claude_body = snap["claude_text"][-600:] if snap["claude_text"] else \
                  "[dim]Waiting for AF3 analysis…[/dim]"
    claude_panel = Layout(Panel(
        Text.from_markup(claude_body),
        title=f"Claude — {snap['claude_status']}",
        border_style="magenta"))

    bottom = Layout(name="bottom")
    bottom.split_row(af3_panel, claude_panel)

    root = Layout()
    root.split_column(top, prog_panel, bottom)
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
                    help="Local DSP only — no Claude/AF3 calls")
    ap.add_argument("--flamingo-model", default="3",
                    choices=["3"],
                    help="Audio Flamingo model version (default: 3)")
    ap.add_argument("--whisper", action="store_true",
                    help="Also run Whisper for lyrics (adds Lyrics section to lead sheet)")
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

    # Pass config to claude_thread via attributes
    claude_thread._sr = sr  # type: ignore[attr-defined]
    claude_thread._flamingo_model = args.flamingo_model  # type: ignore[attr-defined]
    claude_thread._use_whisper = args.whisper  # type: ignore[attr-defined]

    # ── tempo detector (aubio if available, otherwise pure-numpy fallback) ──
    if HAS_AUBIO:
        import aubio as _aubio
        tempo_det = _aubio.tempo("default", HOP * 2, HOP, sr)
    else:
        tempo_det = SimpleTempoDet(sr, HOP)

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
