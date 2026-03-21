"""Pydantic models for debate structure, art direction, and video panels."""

from pathlib import Path

from pydantic import BaseModel, Field


class DebateArgument(BaseModel):
    argument: str = Field(description="Your main argument in 2-3 sentences")
    evidence: list[str] = Field(description="2-3 pieces of supporting evidence")
    snark_level: int = Field(ge=1, le=10, description="How snarky, 1-10")
    confidence: float = Field(ge=0, le=1, description="How confident, 0-1")


class Verdict(BaseModel):
    winner: str = Field(description="FOR or AGAINST")
    reasoning: str = Field(description="Why this side won, 2-3 sentences")
    score_for: int = Field(ge=1, le=10)
    score_against: int = Field(ge=1, le=10)
    best_moment: str = Field(description="Best line from the debate")


class DebateSides(BaseModel):
    side_for: str = Field(description="The FOR position, one sentence")
    side_against: str = Field(description="The AGAINST position, one sentence")


class PanelScene(BaseModel):
    action: str = Field(description="What the character is physically doing, 5-10 words")
    expression: str = Field(description="Facial expression, 3-5 words")
    background_gag: str = Field(description="A funny visual detail in the background, 5-15 words")
    speech_snippet: str = Field(description="The funniest 8-12 words from this argument for the speech bubble")


class AllScenes(BaseModel):
    title_gag: str = Field(description="A funny visual concept for the cover image, 10-20 words")
    panels: list[PanelScene] = Field(
        description="Scene directions for each debate panel, in order: "
        "round 1 FOR, round 1 AGAINST, round 2 FOR, round 2 AGAINST, etc."
    )
    verdict_gag: str = Field(description="A funny visual for the verdict panel, 10-20 words")


class Panel(BaseModel):
    image_path: Path
    audio_path: Path
    speaker: str
    text: str
