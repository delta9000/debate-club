# debate-club

Two LLMs argue a topic. A third LLM judges. The judge art-directs a comic book.
Images, voiceover, and video are generated automatically.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- ffmpeg and ffprobe on your PATH
- An OpenAI-compatible server with:
  - Text generation models (for the debate)
  - Image generation endpoint (`/v1/images/generations`)
  - TTS endpoint (`/v1/audio/speech`)

Works with [llama-swap](https://github.com/mostlygeek/llama-swap),
[llama.cpp](https://github.com/ggml-org/llama.cpp), or any OpenAI-compatible stack
that serves text, image, and TTS models.

## Install

```bash
git clone https://github.com/delta9000/debate-club.git
cd debate-club
uv sync
```

## Quick start

```bash
# Topic as a string (uses default models/voices)
debate-club run "Is a hot dog a sandwich?"

# From a YAML config
debate-club run examples/hotdog.yaml

# Override the topic from a config
debate-club run examples/default.yaml --topic "Should pineapple go on pizza?"

# Don't auto-open the video
debate-club run "Tabs vs spaces" --no-open
```

The video lands in `output/<slugified-topic>/debate.mp4`.

## Config

Everything is optional except `topic`. Defaults are in `examples/default.yaml`.

```yaml
server:
  base_url: http://localhost:8001/v1
  api_key: not-needed

debaters:
  - model: gpt-oss-120b
    voice: am_michael
    look: a confident man in a sharp blue suit with slicked-back dark hair
    color: blue and gold tones
  - model: Qwen3-VL-30B-A3B-Instruct
    voice: af_sky
    look: a fierce woman in a red blazer with short black hair
    color: red and black tones

judge:
  model: MiniMax-M2.5-Q4
  voice: bm_george

image_model: z-image
tts_model: kokoro-tts
rounds: 2
output_dir: output

topic: Is a hot dog a sandwich?
```

| Field | What it does |
|-------|-------------|
| `server.base_url` | OpenAI-compatible API endpoint |
| `server.api_key` | API key (use `not-needed` for local servers) |
| `debaters` | List of two debaters with `model`, TTS `voice`, comic book `look`, and panel `color` |
| `judge` | The judge `model` and TTS `voice` |
| `image_model` | Model name for image generation |
| `tts_model` | Model name for text-to-speech |
| `rounds` | Number of debate rounds (default 2) |
| `output_dir` | Where to save output (default `output/`) |
| `topic` | The debate question |

Debaters are randomly assigned to FOR/AGAINST each run. The judge determines the
two sides, runs the debate, writes the verdict, then art-directs all the comic
panels with full knowledge of how the debate went.

## How it works

1. The judge LLM reads the topic and identifies the two opposing positions
2. Two debater LLMs argue back and forth for N rounds with structured arguments
3. The judge evaluates the transcript and declares a winner
4. The judge writes scene directions for each comic panel (action, expression, background gag, speech bubble) with full context of what was funny
5. Scene directions combine with fixed character descriptions for consistent image prompts
6. Images and TTS audio are generated for each panel
7. ffmpeg stitches everything into a video

## License

MIT
