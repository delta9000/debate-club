"""Main debate pipeline. Orchestrates LLM debate, art direction, and video generation."""

import random
import re
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from .art import build_panel_prompt, build_title_prompt, build_verdict_prompt, generate_image
from .audio import generate_speech
from .config import Config, DebaterConfig
from .types import AllScenes, DebateArgument, DebateSides, Panel, PanelScene, Verdict
from .video import compose_video


def _make_model(config: Config, model_name: str) -> OpenAIChatModel:
    return OpenAIChatModel(
        model_name,
        provider=OpenAIProvider(base_url=config.server.base_url, api_key=config.server.api_key),
    )


def _make_out_dir(config: Config) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "_", config.topic.lower()).strip("_")[:60]
    out = Path(config.output_dir) / slug
    out.mkdir(parents=True, exist_ok=True)
    return out


def _gen_image(config: Config, prompt: str, path: Path) -> Path:
    return generate_image(
        config.server.base_url, config.image_model, prompt, path,
        api_key=config.server.api_key,
    )


def _gen_speech(config: Config, text: str, voice: str, path: Path) -> Path:
    return generate_speech(
        config.server.base_url, config.tts_model, text, voice, path,
        api_key=config.server.api_key,
    )


def run_debate(config: Config) -> Path:
    """Run the full debate pipeline and return the path to the output video."""
    out = _make_out_dir(config)
    topic = config.topic

    # Randomly assign debaters to sides
    pair = list(config.debaters)
    random.shuffle(pair)
    d_for, d_against = pair[0], pair[1]

    print(f"\nTopic:   {topic}")
    print(f"FOR:     {d_for.model}")
    print(f"AGAINST: {d_against.model}")
    print(f"JUDGE:   {config.judge.model}")
    print(f"Output:  {out}/")

    # Step 1: Determine the two sides
    sides_agent = Agent(
        _make_model(config, config.judge.model),
        output_type=DebateSides,
        instructions="Given a debate topic, identify the two opposing positions. Be concise.",
    )
    print("\n[1/5] Determining debate sides...")
    sides = sides_agent.run_sync(f"What are the two sides of this debate: {topic}").output
    print(f"    FOR:     {sides.side_for}")
    print(f"    AGAINST: {sides.side_against}")

    # Build debate agents
    debater_for = Agent(
        _make_model(config, d_for.model),
        output_type=DebateArgument,
        instructions=(
            f"You are debating: {topic}. "
            f"Your position: {sides.side_for}. "
            "Be persuasive, cite evidence, and be witty. "
            "Keep your argument to 2-3 sentences. Be opinionated."
        ),
    )
    debater_against = Agent(
        _make_model(config, d_against.model),
        output_type=DebateArgument,
        instructions=(
            f"You are debating: {topic}. "
            f"Your position: {sides.side_against}. "
            "Be persuasive, cite evidence, and be witty. "
            "Keep your argument to 2-3 sentences. Be opinionated."
        ),
    )
    judge = Agent(
        _make_model(config, config.judge.model),
        output_type=Verdict,
        instructions=(
            "You are a distinguished debate judge. "
            "Evaluate arguments on logic, evidence, style, and humor. "
            "Be fair but entertaining in your verdict."
        ),
    )

    # Step 2: Run the full debate (text only)
    print("\n[2/5] Running debate...")
    history_for: list[DebateArgument] = []
    history_against: list[DebateArgument] = []

    for round_num in range(1, config.rounds + 1):
        print(f"\n  Round {round_num}:")

        # FOR
        if round_num == 1:
            prompt = f"Make your opening argument: {topic}"
        else:
            prev = history_against[-1]
            prompt = (
                f"Your opponent argued: \"{prev.argument}\" "
                f"with evidence: {prev.evidence}. Counter them."
            )
        print(f"    {d_for.model} is arguing...")
        arg = debater_for.run_sync(prompt).output
        history_for.append(arg)
        print(f"    > {arg.argument[:100]}...")

        # AGAINST
        if round_num == 1:
            prompt = f"Make your opening argument: {topic}"
        else:
            prev = history_for[-1]
            prompt = (
                f"Your opponent argued: \"{prev.argument}\" "
                f"with evidence: {prev.evidence}. Counter them."
            )
        print(f"    {d_against.model} is arguing...")
        arg = debater_against.run_sync(prompt).output
        history_against.append(arg)
        print(f"    > {arg.argument[:100]}...")

    # Step 3: Judge verdict
    print("\n[3/5] Judge is deliberating...")
    transcript = ""
    for i, (a, b) in enumerate(zip(history_for, history_against)):
        transcript += f"\nRound {i+1}:\n"
        transcript += f"FOR ({sides.side_for}): {a.argument} (evidence: {a.evidence})\n"
        transcript += f"AGAINST ({sides.side_against}): {b.argument} (evidence: {b.evidence})\n"

    verdict = judge.run_sync(
        f"Judge this debate about '{topic}'.\n"
        f"FOR ({d_for.model}): {sides.side_for}\n"
        f"AGAINST ({d_against.model}): {sides.side_against}\n"
        f"\nTranscript:{transcript}"
    ).output
    print(f"    Winner: {verdict.winner}")
    print(f"    Best moment: {verdict.best_moment}")

    # Step 4: Art direction (judge writes scene directions with full context)
    print("\n[4/5] Art-directing panels and generating assets...")
    num_panels = config.rounds * 2
    art_director = Agent(
        _make_model(config, config.judge.model),
        output_type=AllScenes,
        instructions=(
            "You are a comic book art director. "
            "Given a debate transcript, write scene directions for each panel. "
            f"You must produce exactly {num_panels} panel scenes in the panels list "
            f"({config.rounds} rounds x 2 sides, alternating FOR then AGAINST each round). "
            "Focus on physical comedy, exaggerated reactions, and visual gags. "
            "You only describe ACTION, EXPRESSION, BACKGROUND GAG, and the FUNNIEST LINE for the speech bubble. "
            "Do NOT describe what the characters look like (that's handled separately). "
            "Be specific and visual. 'Pointing at a chart' is boring. "
            "'Surfing on a giant rubber duck while pointing at a chart' is good."
        ),
    )

    scenes = art_director.run_sync(
        f"Write scene directions for each panel of this debate graphic novel.\n"
        f"\nTopic: {topic}\n"
        f"FOR position: {sides.side_for}\n"
        f"AGAINST position: {sides.side_against}\n"
        f"\nFull transcript:{transcript}\n"
        f"\nVerdict: {verdict.winner} wins. {verdict.reasoning}\n"
        f"Best moment: {verdict.best_moment}"
    ).output

    # Generate all images and audio
    panels: list[Panel] = []

    # Title
    img = _gen_image(config, build_title_prompt(scenes.title_gag), out / "00_title.png")
    audio = _gen_speech(
        config,
        f"Welcome to the Debate Club! Tonight's question: {topic} "
        f"Arguing FOR: {d_for.model}. {sides.side_for}. "
        f"Arguing AGAINST: {d_against.model}. {sides.side_against}. "
        f"And presiding as judge, {config.judge.model}!",
        config.judge.voice, out / "00_title.mp3",
    )
    panels.append(Panel(image_path=img, audio_path=audio, speaker="NARRATOR", text=topic))

    # Debate panels — built dynamically from however many rounds were configured
    scene_list: list[tuple[PanelScene, DebateArgument, DebaterConfig, str]] = []
    for r in range(config.rounds):
        scene_list.append((scenes.panels[r * 2], history_for[r], d_for, f"r{r+1}_for"))
        scene_list.append((scenes.panels[r * 2 + 1], history_against[r], d_against, f"r{r+1}_against"))

    for idx, (scene, arg, debater, label) in enumerate(scene_list, start=1):
        img_prompt = build_panel_prompt(scene, debater)
        img = _gen_image(config, img_prompt, out / f"{idx:02d}_{label}.png")
        narration = f"{arg.argument} Evidence: {'. '.join(arg.evidence)}"
        audio = _gen_speech(config, narration, debater.voice, out / f"{idx:02d}_{label}.mp3")
        panels.append(Panel(image_path=img, audio_path=audio, speaker=debater.model, text=arg.argument))

    # Verdict
    verdict_idx = len(scene_list) + 1
    img = _gen_image(config, build_verdict_prompt(scenes.verdict_gag), out / f"{verdict_idx:02d}_verdict.png")
    verdict_text = (
        f"The verdict is in! {verdict.winner} wins! "
        f"{verdict.reasoning} "
        f"Final score: FOR {verdict.score_for} out of 10, AGAINST {verdict.score_against} out of 10. "
        f"Best moment of the debate: {verdict.best_moment}"
    )
    audio = _gen_speech(config, verdict_text, config.judge.voice, out / f"{verdict_idx:02d}_verdict.mp3")
    panels.append(Panel(image_path=img, audio_path=audio, speaker="JUDGE", text=verdict.reasoning))

    # Step 5: Composite video
    print("\n[5/5] Compositing video with ffmpeg...")
    video_path = compose_video(panels, out)
    print(f"\nDone! Video saved to {video_path}")
    return video_path
