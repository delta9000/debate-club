"""TTS generation and audio utilities."""

import subprocess
import time
from pathlib import Path

import requests

_MAX_RETRIES = 1
_RETRY_DELAY = 2


def generate_speech(
    base_url: str, model: str, text: str, voice: str, path: Path,
    api_key: str | None = None,
) -> Path:
    """Generate speech via an OpenAI-compatible TTS endpoint."""
    print(f"    Generating audio: {path.name} ({voice})...")
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    for attempt in range(_MAX_RETRIES + 1):
        try:
            resp = requests.post(
                f"{base_url}/audio/speech",
                json={"model": model, "input": text, "voice": voice},
                headers=headers,
                timeout=120,
            )
            resp.raise_for_status()
            break
        except requests.RequestException as exc:
            if attempt < _MAX_RETRIES:
                print(f"    TTS failed, retrying in {_RETRY_DELAY}s...")
                time.sleep(_RETRY_DELAY)
            else:
                raise RuntimeError(
                    f"TTS generation failed for {path.name} — is your server running at {base_url}? "
                    f"Original error: {exc}"
                ) from exc
    path.write_bytes(resp.content)
    return path


def get_audio_duration(path: Path) -> float:
    """Get duration of an audio file in seconds using ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed for {path.name} (exit code {result.returncode}). "
            f"Is ffprobe installed and is the audio file valid?"
        )
    output = result.stdout.strip()
    if not output:
        raise RuntimeError(
            f"ffprobe returned no duration for {path.name}. The file may be corrupt."
        )
    return float(output)
