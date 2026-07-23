"""Render one compact evaluation video for each method/environment pair."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from train_cartpole import draw_cartpole, load_font


ROOT = Path(__file__).resolve().parent
GENERATED = ROOT / "generated"
VIDEO_DIR = GENERATED / "videos"
COLORS = {"A2C": "#19A36F", "PPO": "#F05A43", "Discrete SAC": "#3973D6"}


def mountain_height(position: float) -> float:
    return math.sin(3.0 * position) * 0.45 + 0.55


def draw_mountaincar(
    draw: ImageDraw.ImageDraw,
    state: list[float],
    bounds: tuple[int, int, int, int],
    color: str,
) -> None:
    left, top, right, bottom = bounds

    def point(position: float) -> tuple[int, int]:
        px = left + int((position + 1.2) / 1.8 * (right - left))
        height = mountain_height(position)
        py = bottom - int((height - 0.08) / 0.92 * (bottom - top))
        return px, py

    positions = np.linspace(-1.2, 0.6, 180)
    track = [point(float(position)) for position in positions]
    landscape = [(left, bottom), *track, (right, bottom)]
    draw.polygon(landscape, fill="#E4E8E2")
    draw.line(track, fill="#6F7872", width=4, joint="curve")

    goal_x, goal_y = point(0.5)
    draw.line((goal_x, goal_y, goal_x, goal_y - 70), fill="#171A18", width=3)
    draw.polygon(
        [(goal_x + 2, goal_y - 68), (goal_x + 35, goal_y - 56), (goal_x + 2, goal_y - 44)],
        fill="#F0C54A",
        outline="#171A18",
    )

    position, velocity = state
    cart_x, cart_y = point(position)
    slope = math.cos(3.0 * position) * 1.35
    angle = math.atan(slope)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    local = [(-28, -13), (28, -13), (28, 13), (-28, 13)]
    polygon = [
        (
            cart_x + dx * cos_a - dy * sin_a,
            cart_y - 17 + dx * sin_a + dy * cos_a,
        )
        for dx, dy in local
    ]
    draw.polygon(polygon, fill=color, outline="#171A18", width=2)
    for wheel_dx in (-18, 18):
        wx = cart_x + wheel_dx * cos_a
        wy = cart_y - 2 + wheel_dx * sin_a
        draw.ellipse((wx - 7, wy - 7, wx + 7, wy + 7), fill="#171A18")

    direction = "RIGHT" if velocity >= 0 else "LEFT"
    draw.text((left + 8, top + 8), f"MOMENTUM {direction}", fill="#707973", font=load_font(12, True))


def render_video(
    environment: str,
    result: dict[str, object],
    output: Path,
    poster: Path,
    fps: int = 30,
) -> None:
    width, height = 640, 360
    frames = 240
    name = str(result["name"])
    color = COLORS[name]
    states = result["states"]
    final_return = float(result["rollout_return"])
    title_font = load_font(23, True)
    label_font = load_font(13, True)
    body_font = load_font(12)
    mono_font = load_font(13, True)

    with tempfile.TemporaryDirectory(prefix="rl_video_frames_") as temp_dir:
        frame_dir = Path(temp_dir)
        for frame_index in range(frames):
            progress = frame_index / (frames - 1)
            state_index = min(len(states) - 1, int(progress * (len(states) - 1)))
            image = Image.new("RGB", (width, height), "#F2F3EF")
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, width, 52), fill="#171A18")
            draw.rectangle((0, 0, 7, height), fill=color)
            draw.text((23, 13), name.upper(), fill="#F7F8F4", font=title_font)
            env_label = environment.replace("-v0", "").replace("-v1", "")
            env_width = draw.textlength(env_label, font=label_font)
            draw.text((width - 22 - env_width, 19), env_label, fill="#AEB7B1", font=label_font)

            if environment.startswith("CartPole"):
                draw_cartpole(draw, states[state_index], (22, 65, width - 18, 285), color)
                score = min(state_index, int(final_return))
                status = f"STEP {score:03d} / 500"
            else:
                draw_mountaincar(draw, states[state_index], (37, 80, width - 30, 282), color)
                score = -state_index
                status = f"RETURN {score:04d}"

            draw.line((25, 307, width - 25, 307), fill="#D3D8D4", width=2)
            draw.line(
                (25, 307, 25 + int((width - 50) * progress), 307),
                fill=color,
                width=5,
            )
            draw.text((25, 324), status, fill="#171A18", font=mono_font)
            family = str(result["family"]).upper()
            family_width = draw.textlength(family, font=body_font)
            draw.text((width - 25 - family_width, 326), family, fill="#68716B", font=body_font)

            frame_path = frame_dir / f"frame_{frame_index:04d}.png"
            image.save(frame_path, optimize=True)
            if frame_index == 0:
                image.save(poster, quality=88, optimize=True)

        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(fps),
                "-i", str(frame_dir / "frame_%04d.png"),
                "-c:v", "libx264", "-preset", "slow", "-crf", "25",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(output),
            ],
            check=True,
        )


def slug(name: str) -> str:
    return "sac" if "SAC" in name else name.lower()


def main() -> None:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    datasets = [
        json.loads((GENERATED / "results.json").read_text(encoding="utf-8")),
        json.loads((GENERATED / "mountaincar_results.json").read_text(encoding="utf-8")),
    ]
    for dataset in datasets:
        environment = dataset["environment"]
        env_slug = "cartpole" if environment.startswith("CartPole") else "mountaincar"
        for result in dataset["results"]:
            stem = f"{env_slug}_{slug(result['name'])}"
            print(f"Rendering {stem}")
            render_video(
                environment,
                result,
                VIDEO_DIR / f"{stem}.mp4",
                VIDEO_DIR / f"{stem}.jpg",
            )


if __name__ == "__main__":
    main()
