"""TTS generation and audio utilities."""

import subprocess
from pathlib import Path

import requests


def generate_speech(base_url: str, model: str, text: str, voice: str, path: Path) -> Path:
    """Generate speech via an OpenAI-compatible TTS endpoint."""
    print(f"    Generating audio: {path.name} ({voice})...")
    resp = requests.post(
        f"{base_url}/audio/speech",
        json={"model": model, "input": text, "voice": voice},
        timeout=120,
    )
    resp.raise_for_status()
    path.write_bytes(resp.content)
    return path


def get_audio_duration(path: Path) -> float:
    """Get duration of an audio file in seconds using ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    return float(result.stdout.strip())
