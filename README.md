# Music Grokker

Real-time music analysis from your terminal. Pipe system audio (Spotify, YouTube, anything)
directly — no DAW, no virtual cables needed on Linux.

Two tools:

| Tool | What it does |
|---|---|
| `grokker.py` | Live chord/key/BPM display every ~93ms + streaming lead sheet every 30s |
| `music_grokker.py` | Deep Claude-only analysis of a file or mic input, chunk by chunk |

---

## How it works

**Local DSP (~93ms)** — every hop, the audio buffer is run through a chromagram to detect
the current chord and key (Krumhansl-Schmuckler algorithm), plus beat tracking for BPM.

**Background analysis (every 30s)** — a separate thread:
1. Buffers 30 seconds of audio
2. Runs **Whisper** locally on your GPU to transcribe any vocals
3. Snapshots the current DSP state (key, chord history, BPM)
4. Sends the combined text summary to **Claude**, which streams back instruments, style,
   song section, cleaned-up chords, and corrected lyrics

---

## Requirements

### Python packages

```bash
./run.sh --list   # handles everything automatically on first run
```

The script creates a virtualenv, installs PyTorch with CUDA, then installs all other
dependencies. First run takes a few minutes while PyTorch downloads (~2GB).

Manual install if needed:

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -r requirements.txt
```

### System dependencies

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg
```

ffmpeg is only needed for `--file` mode.

### API key

```bash
# Add to ~/.bashrc or ~/.zshrc, or put in a .env file (see run.sh)
export ANTHROPIC_API_KEY=sk-ant-...
```

The repo includes a `run.sh` that sources `~/.secret/claude-code-experiments.env`
automatically before launching.

---

## grokker.py — Live analysis

### System audio (Spotify, YouTube, etc.)

On Linux with PulseAudio/PipeWire, point the tool at the monitor source of your output
device — this captures everything playing through your speakers.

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

**Step 3** — find the pulse device index:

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
./run.sh --mic                 # microphone
./run.sh --file song.mp3       # audio file (any format ffmpeg handles)
./run.sh --device 14 --no-claude   # local DSP only, no API calls
```

### Terminal display

```
┌ Key ───────────┬ Chord ──────────┬ Tempo ───────────────┐
│   A minor      │      Em         │   ●  124 BPM         │
└────────────────┴─────────────────┴──────────────────────┘
Recent Chord Progression
Am → F → C → G → Am → F → C → G → Em → C

Claude — clip 2: done
## Instruments
Acoustic guitar, upright bass, brushed snare, male vocals

## Style
Folk-pop, intimate production, around 124 BPM

## Song Section
Verse

## Chord Progression
Am – F – C – G (i – VI – III – VII in A minor)

## Lyrics
"Wise men say only fools rush in
but I can't help falling in love with you"
```

Chord and key update every ~93ms. The Whisper transcription and Claude panel update
every 30 seconds.

### Options

```
--device N      Input device index (from --list)
--mic           Use default microphone
--file PATH     Analyze an audio file
--list          Show available input devices and exit
--no-claude     Local DSP only — skip Whisper and Claude
```

---

## music_grokker.py — Deep file analysis

Sends audio to Claude chunk by chunk and builds a complete lead sheet. Good for analyzing
a full track when you don't need real-time feedback.

```bash
python music_grokker.py song.mp3
python music_grokker.py --mic
python music_grokker.py song.mp3 --chunk 20   # 20-second chunks
```

After all chunks are processed, Claude compiles a final clean lead sheet with the chord
chart organized by section and complete lyrics.

---

## GPU support

Whisper runs on your NVIDIA GPU automatically if PyTorch detects CUDA. The `small` model
transcribes 30 seconds of audio in well under a second on a modern GPU. On CPU it still
works but takes a few seconds per clip.

The Whisper model is downloaded on first use (~500MB for `small`) and cached locally.

---

## Troubleshooting

**No monitor device in `--list`**
Run `pactl list sources short` to confirm the monitor source exists, then use
`pactl set-default-source <name>` and point `--device` at the `pulse` entry.

**Getting microphone feedback**
Do not use `pactl load-module module-loopback` — that routes your mic to your speakers.
Use the monitor source approach above instead.

**Whisper not using GPU**
Check that PyTorch was installed with CUDA: `.venv/bin/python3 -c "import torch; print(torch.cuda.is_available())"`.
If False, reinstall: `.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128`.

**ffmpeg not found**
Install ffmpeg (see Requirements above). Only needed for `--file` mode.
