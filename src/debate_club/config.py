"""YAML config loading with sensible defaults."""

from pathlib import Path

import yaml
from pydantic import BaseModel


class DebaterConfig(BaseModel):
    model: str
    voice: str
    look: str
    color: str


class JudgeConfig(BaseModel):
    model: str = "MiniMax-M2.5-Q4"
    voice: str = "bm_george"


class ServerConfig(BaseModel):
    base_url: str = "http://localhost:8001/v1"
    api_key: str = "not-needed"


class Config(BaseModel):
    server: ServerConfig = ServerConfig()
    debaters: list[DebaterConfig] = [
        DebaterConfig(
            model="gpt-oss-120b",
            voice="am_michael",
            look="a confident man in a sharp blue suit with slicked-back dark hair",
            color="blue and gold tones",
        ),
        DebaterConfig(
            model="Qwen3-VL-30B-A3B-Instruct",
            voice="af_sky",
            look="a fierce woman in a red blazer with short black hair",
            color="red and black tones",
        ),
    ]
    judge: JudgeConfig = JudgeConfig()
    image_model: str = "z-image"
    tts_model: str = "kokoro-tts"
    rounds: int = 2
    output_dir: str = "output"
    topic: str = "Is a hot dog a sandwich?"


def load_config(path: Path | None = None, topic: str | None = None) -> Config:
    """Load config from YAML file, with optional topic override."""
    if path is not None:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        config = Config(**data)
    else:
        config = Config()

    if topic is not None:
        config = config.model_copy(update={"topic": topic})

    return config
