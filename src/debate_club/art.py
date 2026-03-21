"""Image generation and prompt building."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import TYPE_CHECKING

import requests

from .config import DebaterConfig

if TYPE_CHECKING:
    from .types import PanelScene

_MAX_RETRIES = 1
_RETRY_DELAY = 2


def generate_image(
    base_url: str, model: str, prompt: str, path: Path,
    size: str = "1024x1024", api_key: str | None = None,
) -> Path:
    """Generate an image via an OpenAI-compatible image generation endpoint."""
    print(f"    Generating image: {path.name}...")
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    for attempt in range(_MAX_RETRIES + 1):
        try:
            resp = requests.post(
                f"{base_url}/images/generations",
                json={"model": model, "prompt": prompt, "size": size},
                headers=headers,
                timeout=300,
            )
            resp.raise_for_status()
            break
        except requests.RequestException as exc:
            if attempt < _MAX_RETRIES:
                print(f"    Image generation failed, retrying in {_RETRY_DELAY}s...")
                time.sleep(_RETRY_DELAY)
            else:
                raise RuntimeError(
                    f"Image generation failed for {path.name} — is your server running at {base_url}? "
                    f"Original error: {exc}"
                ) from exc
    data = resp.json()["data"][0]
    if "b64_json" in data:
        path.write_bytes(base64.b64decode(data["b64_json"]))
    elif "url" in data:
        path.write_bytes(requests.get(data["url"], timeout=60).content)
    return path


def build_panel_prompt(scene: "PanelScene", debater: DebaterConfig) -> str:
    return (
        f"Graphic novel panel, bold comic book art style, dramatic lighting, "
        f"thick ink outlines, halftone dots, high contrast, {debater.color}. "
        f"A dramatic courtroom setting. "
        f"{debater.look}, {scene.action}, {scene.expression}. "
        f"In the background: {scene.background_gag}. "
        f"Speech bubble: \"{scene.speech_snippet}\". "
        f"Panel border, dynamic angle."
    )


def build_title_prompt(gag: str) -> str:
    return (
        f"Graphic novel cover page, bold comic book style, dramatic lighting. "
        f"Title text 'DEBATE CLUB' in huge block letters at the top. "
        f"{gag}. "
        f"Two silhouettes face off on either side. "
        f"Courtroom backdrop, dramatic rays of light, halftone dots, "
        f"vibrant colors, thick ink outlines."
    )


def build_verdict_prompt(gag: str) -> str:
    return (
        f"Graphic novel final panel, bold comic book style. "
        f"A judge slams a gavel, dramatic impact lines radiating outward. "
        f"{gag}. "
        f"Confetti and dramatic lighting, gold and purple tones, "
        f"thick ink outlines, halftone dots."
    )
