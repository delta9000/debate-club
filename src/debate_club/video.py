"""Video compositing with ffmpeg."""

import subprocess
from pathlib import Path

from .audio import get_audio_duration
from .types import Panel


def compose_video(panels: list[Panel], out: Path) -> Path:
    """Stitch panels into a video. Each image shows for the duration of its audio."""
    concat_file = out / "concat.txt"
    segments: list[Path] = []

    for i, panel in enumerate(panels):
        duration = get_audio_duration(panel.audio_path)
        seg_path = out / f"seg_{i:02d}.mp4"
        subprocess.run([
            "ffmpeg", "-y",
            "-loop", "1", "-i", str(panel.image_path),
            "-i", str(panel.audio_path),
            "-c:v", "libx264", "-tune", "stillimage",
            "-c:a", "aac", "-b:a", "192k",
            "-pix_fmt", "yuv420p",
            "-vf", "scale=1024:1024:force_original_aspect_ratio=decrease,pad=1024:1024:(ow-iw)/2:(oh-ih)/2:black",
            "-shortest",
            "-t", str(duration + 0.5),
            str(seg_path),
        ], capture_output=True, check=True)
        segments.append(seg_path)

    with open(concat_file, "w") as f:
        for seg in segments:
            f.write(f"file '{seg.name}'\n")

    output = out / "debate.mp4"
    subprocess.run([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_file),
        "-c", "copy",
        str(output),
    ], capture_output=True, check=True)

    for seg in segments:
        seg.unlink()
    concat_file.unlink()

    return output
