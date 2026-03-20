# Music Grokker

Real-time music analysis from your terminal. Two tools depending on what you need:

| Tool | Latency | What it does |
|---|---|---|
| `grokker.py` | ~93ms local + 30s Claude | Live chord/key/BPM display + streaming lead sheet |
| `music_grokker.py` | 30s per chunk | Deep Claude-only analysis of a file or mic input |

Pipe system audio (Spotify, YouTube, anything) directly — no DAW, no virtual cables needed on Linux.

---

## Requirements

```bash
pip install anthropic sounddevice numpy rich aubio
```

System dependency for file decoding:

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg
```

`aubio` is optional but adds beat detection and BPM. If it won't install, everything else still works.

Set your Anthropic API key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

---

## grokker.py — Hybrid real-time tool

Local DSP runs every ~93ms giving you chord, key, and BPM. Claude runs in the background every 30 seconds and streams back instruments, lyrics, style, and song section into the same terminal view.

### System audio (Spotify, YouTube, etc.)

On Linux with PulseAudio or PipeWire, a **monitor source** captures everything playing through your speakers. Find it:

```bash
python grokker.py --list
```

Output will look something like:

```
Audio input devices:

  [ 0] HDA Intel PCH: ALC3204 Analog (hw:0,0)
  [ 1] pulse
  [ 3] Monitor of Built-in Audio Analog Stereo  ◀ monitor (use this for Spotify)
```

Start Spotify, play something, then:

```bash
python grokker.py --device 3
```

If no monitor device appears, try:

```bash
# Check if PipeWire/PulseAudio has a monitor source
pactl list sources short | grep monitor

# If nothing, load a loopback module then re-run --list
pactl load-module module-loopback
```

### Other input modes

```bash
# Microphone
python grokker.py --mic

# Audio file (mp3, flac, wav, ogg, anything ffmpeg handles)
python grokker.py --file song.mp3

# Local DSP only — no Claude API calls
python grokker.py --device 3 --no-claude
```

### Terminal display

```
┌ Key ───────────┬ Chord ──────────┬ Tempo ───────────────┐
│   A minor      │      Em         │   ●  124 BPM         │
└────────────────┴─────────────────┴──────────────────────┘
Recent Chord Progression
Am → F → C → G → Am → F → C → G → Em → C

Claude — streaming (clip 2)…
## Key & Chord Progression
A minor · Am – F – C – G repeating (i–VI–III–VII)

## Instruments
Acoustic guitar, upright bass, brushed snare, male vocals

## Style
Folk-pop, ~124 BPM, intimate production

## Song Section
Verse

## Lyrics
"Wise men say only fools rush in…"
```

Chord and key update every ~93ms. The Claude panel updates word-by-word as it streams.

### Options

```
--device N      Input device index (from --list)
--mic           Use default microphone
--file PATH     Analyze an audio file
--list          Show available input devices and exit
--no-claude     Local DSP only, skip Claude API calls
```

---

## music_grokker.py — Deep file analysis

Sends audio to Claude in chunks and builds a complete lead sheet. Better for analyzing a track from start to finish when you don't need real-time feedback.

```bash
# Analyze a file
python music_grokker.py song.mp3

# Live microphone
python music_grokker.py --mic

# Shorter chunks (more frequent updates, higher API cost)
python music_grokker.py song.mp3 --chunk 20
```

After processing all chunks, Claude compiles a final lead sheet with the full chord chart organized by section and complete lyrics.

---

## How the local DSP works

Each 4096-sample hop (~93ms at 44100 Hz):

1. **Chroma** — FFT → bin energies mapped to 12 pitch classes
2. **Chord** — dot product against major/minor triad templates for all 12 roots, best match wins
3. **Key** — Krumhansl-Schmuckler algorithm: correlate accumulated chroma against major/minor key profiles, re-estimated every ~4 seconds
4. **BPM** — aubio's onset-based beat tracker (if installed)

This is algorithmic, not ML — it's fast and runs entirely offline. Chord detection is decent on music with clear harmony; it struggles with dense or highly chromatic material. The Claude layer is what gives you nuanced chord names, instrument identification, and lyrics.

---

## How the Claude layer works

A background thread accumulates 30 seconds of audio, encodes it as a base64 WAV, and sends it to `claude-opus-4-6` with the previous analysis as context. The response streams directly into the terminal panel. Each clip builds on the last so the lead sheet grows coherently over time.

Audio content block format used:

```python
{
    "type": "audio",
    "source": {
        "type": "base64",
        "media_type": "audio/wav",
        "data": "<base64>"
    }
}
```

---

## Troubleshooting

**No monitor device found**
Run `pactl list sources short` and look for a source with `monitor` in the name. If you're on PipeWire and nothing shows up, `pavucontrol` lets you set recording sources manually.

**aubio won't install**
Skip it — BPM display will be absent but everything else works. On some systems `pip install aubio` needs build tools: `sudo apt install build-essential`.

**Claude returns an error on audio blocks**
Make sure your API key has access to `claude-opus-4-6`. Audio input is supported on current Claude models.

**File mode: ffmpeg not found**
Install ffmpeg (see Requirements above). The `--file` flag in both tools depends on it.
