# Music Grokker

Real-time music analysis from your terminal. Pipe system audio (Spotify, YouTube, anything)
directly — no DAW, no virtual cables needed on Linux.

Two tools:

| Tool | What it does |
|---|---|
| `grokker.py` | Live chord/key/BPM display + AF3 and Claude analysis every 30s |
| `music_grokker.py` | Deep Claude-only analysis of a file or mic input, chunk by chunk |

---

## How it works

**Local DSP (~93ms)** — every hop, the audio buffer runs through a chromagram to detect
the current chord and key (Krumhansl-Schmuckler algorithm), plus beat tracking for BPM
(aubio if available, otherwise a pure-numpy energy onset detector).

**Background analysis (every 30s)** — a separate thread:
1. Buffers 30 seconds of audio
2. Writes it to a temp WAV and runs **Audio Flamingo 3** locally on your GPU — a
   music-understanding model that describes instruments, genre, mood, and musical character
3. Snapshots the current DSP state (key, chord history, BPM)
4. Sends the AF3 description + DSP data to **Claude**, which streams back a formatted
   lead sheet (instruments, style, song section, cleaned-up chord progression)

Optionally add `--whisper` to also run Whisper for vocal transcription, which adds a
Lyrics section to the Claude lead sheet.

**Terminal layout:**
```
┌ Key ──────────┬ Chord ─────────┬ Tempo ──────────────┐
│   A minor     │      Em        │   ●  124 BPM        │
└───────────────┴────────────────┴─────────────────────┘
 Recent Chord Progression
 Am → F → C → G → Am → F → C → G → Em → C

┌ AF3 ──────────────────────────┬ Claude ──────────────┐
│ Acoustic guitar, upright bass,│ ## Instruments       │
│ brushed drums. Folk-pop feel, │ Acoustic guitar,     │
│ intimate and warm. Melancholic│ upright bass, snare  │
│ mood, moderate tempo.         │                      │
│                               │ ## Style             │
│                               │ Folk-pop, ~124 BPM   │
│                               │                      │
│                               │ ## Chord Progression │
│                               │ Am–F–C–G             │
└───────────────────────────────┴──────────────────────┘
```

Key and chord update every ~93ms. AF3 and Claude panels update every 30 seconds —
AF3 appears first (local inference), then Claude streams in once AF3 finishes.

---

## Requirements

### Python version

**Python 3.12 is recommended.** aubio (the best BPM detector) fails to build on Python 3.13
due to a GCC 14 incompatibility. The fallback pure-numpy detector works but is less accurate.

With pyenv:
```bash
pyenv install 3.12
pyenv local 3.12   # writes .python-version, scoped to this directory
```

### Installing dependencies

`run.sh` handles everything automatically:

```bash
./run.sh --list   # creates venv, installs all deps, lists audio devices
```

On first run it installs PyTorch (CUDA), all pip dependencies, and aubio (with the GCC 14
workaround). PyTorch alone is ~2GB. AF3 model weights (~6GB) download on first inference
and are cached in `~/.cache/huggingface/hub/`.

Manual install if needed:
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
CFLAGS="-Wno-incompatible-pointer-types" .venv/bin/pip install aubio
```

To enable lyrics via `--whisper` (optional):
```bash
.venv/bin/pip install openai-whisper
```

### System dependencies

```bash
# Ubuntu/Debian
sudo apt install ffmpeg
```

ffmpeg is only needed for `--file` mode.

### API key

`run.sh` sources `~/.secret/claude-code-experiments.env` automatically. Add your key there:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

Or export it in your shell environment directly.

---

## grokker.py — Live analysis

### System audio (Spotify, YouTube, etc.)

On Linux with PulseAudio/PipeWire, point the tool at the monitor source of your output
device — this captures everything playing through your speakers without a loopback cable.

**Step 1** — find your monitor source:

```bash
pactl list sources short
# Look for something like:
# alsa_output.pci-0000_00_1f.3.analog-stereo.monitor   PipeWire   RUNNING
```

**Step 2** — set it as the default capture source:

```bash
pactl set-default-source alsa_output.pci-0000_00_1f.3.analog-stereo.monitor
```

**Step 3** — find the device index grokker uses:

```bash
./run.sh --list
# Look for:  [14] pulse
```

**Step 4** — start with Spotify playing:

```bash
./run.sh --device 14
```

### Other input modes

```bash
./run.sh --mic                          # microphone
./run.sh --file song.mp3               # audio file (any format ffmpeg handles)
./run.sh --device 14 --no-claude       # local DSP only, no AF3 or Claude
./run.sh --device 14 --whisper         # also run Whisper for lyrics
```

### Options

```
--device N           Input device index (from --list)
--mic                Use default microphone
--file PATH          Analyze an audio file
--list               Show available input devices and exit
--no-claude          Local DSP only — skip AF3 and Claude
--flamingo-model X   AF3 model version (currently only: 3)
--whisper            Also run Whisper for lyrics (adds Lyrics section to Claude output)
```

---

## music_grokker.py — Deep file analysis

Sends audio to Claude chunk by chunk and builds a complete lead sheet. Good for analyzing
a full track offline when you don't need real-time feedback.

```bash
python music_grokker.py song.mp3
python music_grokker.py --mic
python music_grokker.py song.mp3 --chunk 20   # 20-second chunks
```

After all chunks are processed, Claude compiles a final clean lead sheet with the chord
chart organized by section and complete lyrics.

---

## GPU support

AF3 and aubio/Whisper all benefit from a CUDA GPU. Tested on RTX 4070 Super (12GB VRAM) —
AF3 fits comfortably with room to spare.

| Component | VRAM | Cache location |
|-----------|------|----------------|
| AF3 model | ~6GB | `~/.cache/huggingface/hub/` |
| Whisper small (optional) | ~500MB | `~/.cache/whisper/` |

PyTorch CUDA is installed automatically by `run.sh` via the cu128 wheel index.

To verify GPU is active:
```bash
.venv/bin/python3 -c "import torch; print(torch.cuda.is_available())"
```

---

## Troubleshooting

**No monitor device in `--list`**
Run `pactl list sources short` to confirm the monitor source exists, then
`pactl set-default-source <name>` and point `--device` at the `pulse` entry.

**Getting microphone feedback instead of system audio**
Do not use `pactl load-module module-loopback` — that routes your mic to speakers.
Use the monitor source approach above instead.

**AF3 not using GPU**
Check CUDA: `.venv/bin/python3 -c "import torch; print(torch.cuda.is_available())"`.
If False, reinstall PyTorch: `.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128`.

**BPM shows `–` or seems wrong**
If aubio isn't installed, the fallback numpy detector is used — it's less accurate,
especially for songs with subtle transients. Install aubio via `run.sh` on Python 3.12.

**aubio fails to build**
Use Python 3.12 (not 3.13) and let `run.sh` handle the install — it passes the required
`CFLAGS="-Wno-incompatible-pointer-types"` workaround for GCC 14 automatically.

**ffmpeg not found**
`sudo apt install ffmpeg`. Only needed for `--file` mode.

**AF3 stuck on first run**
The model is downloading ~6GB in the background. The AF3 panel will show
`loading AF3 (first run may download ~6GB)…` — just wait it out.
