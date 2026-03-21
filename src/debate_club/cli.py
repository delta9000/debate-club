"""CLI entry point for debate-club."""

import argparse
import platform
import subprocess
import sys
from pathlib import Path

from .config import load_config
from .debate import run_debate


def main():
    parser = argparse.ArgumentParser(
        prog="debate-club",
        description="AI debate club: two LLMs argue, a third judges, illustrated as a graphic novel video.",
    )
    sub = parser.add_subparsers(dest="command")

    run_parser = sub.add_parser("run", help="Run a debate")
    run_parser.add_argument(
        "input",
        nargs="?",
        help="Path to a YAML config file, or a debate topic string. "
             "If omitted, uses default config.",
    )
    run_parser.add_argument(
        "--topic",
        help="Override the topic (works with or without a config file).",
    )
    run_parser.add_argument(
        "--no-open",
        action="store_true",
        help="Don't open the video after generation.",
    )

    args = parser.parse_args()

    if args.command != "run":
        parser.print_help()
        sys.exit(1)

    # Figure out if input is a YAML file or a topic string
    config_path = None
    topic_override = args.topic

    if args.input:
        p = Path(args.input)
        if p.suffix in (".yaml", ".yml") and p.exists():
            config_path = p
        else:
            topic_override = args.input

    config = load_config(path=config_path, topic=topic_override)
    video = run_debate(config)

    if not args.no_open:
        system = platform.system()
        if system == "Darwin":
            subprocess.run(["open", str(video)])
        elif system == "Linux":
            subprocess.run(["xdg-open", str(video)])
        elif system == "Windows":
            subprocess.run(["start", "", str(video)], shell=True)


if __name__ == "__main__":
    main()
