# Music Grokker — Plan

## Replace Whisper with Audio Flamingo 2

**Status:** Implemented

**Goal:** Music understanding (instruments, chords, style, song section) is the priority.
Lyrics are secondary and can be enabled optionally via `--whisper`.

### Why AF2 over Whisper

Whisper does ASR — it transcribes vocals. AF2 does audio *understanding* — it can describe
instruments, genre, mood, and musical content directly from raw audio. That aligns better
with the lead sheet goal.

### New architecture

Current flow:
```
audio chunk → Whisper (transcribe vocals) → text summary → Claude (lead sheet)
```

New flow:
```
audio chunk → AF2 (music description) → description → Claude (lead sheet)
```

With optional lyrics:
```
audio chunk → AF2 (music description) + Whisper (transcript, if --whisper) → Claude
```

### Implementation steps

1. **Remove Whisper** — delete `_load_whisper()` and the transcription block in `_claude_thread_inner`  ✓ (done as part of AF2 integration)
2. **Add AF2 loader** — `AutoModelForCausalLM` + `AutoProcessor` from transformers
3. **AF2 inference step** — write 30s chunk to temp WAV, prompt AF2 to describe the music
4. **Update Claude system prompt** — replace "Whisper transcript" with "AF2 audio description"; drop Lyrics section by default
5. **`--whisper` flag** — if passed, also run Whisper and include transcript; Claude adds Lyrics section
6. **`--flamingo-model` flag** — choose model size (default: `0.5B`)

### AF2 API (verified)

```python
from transformers import AutoModelForCausalLM, AutoProcessor

processor = AutoProcessor.from_pretrained("nvidia/audio-flamingo-2-0.5B")
model = AutoModelForCausalLM.from_pretrained("nvidia/audio-flamingo-2-0.5B", device_map="auto")

conversation = [{
    "role": "user",
    "content": [
        {"type": "text", "text": "Describe the music..."},
        {"type": "audio", "path": "/tmp/chunk.wav"},
    ],
}]
inputs = processor.apply_chat_template(conversation, tokenize=True,
    add_generation_prompt=True, return_dict=True).to(model.device)
outputs = model.generate(**inputs, max_new_tokens=300)
text = processor.batch_decode(outputs[:, inputs.input_ids.shape[1]:],
    skip_special_tokens=True)[0]
```

Note: processor requires a file path, not a raw array — write chunk to temp WAV first.

### Model

`nvidia/audio-flamingo-3-hf` — AF3 is the first version with proper Transformers integration.
AF2 (`nvidia/audio-flamingo-2-*`) models are missing the processor class registration and
cannot be loaded via `AutoProcessor`.

### License

Model checkpoints: non-commercial use only (NVIDIA OneWay Noncommercial License).
