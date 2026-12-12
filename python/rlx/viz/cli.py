"""Command line: ``python -m rlx.viz {maze,compare} --out FILE``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

from rlx.viz.encode import VizError, find_ffmpeg, write_video
from rlx.viz.runs import count_outcomes, run_compare, run_maze

SCENES = {
    "maze": ("value iteration fills a maze, then the agent follows the policy", "maze.mp4"),
    "compare": ("100 agents cross FrozenLake, at random and with the learned policy", "lake.mp4"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rlx.viz", description="Make neon videos of real RLX runs."
    )
    sub = parser.add_subparsers(dest="scene", required=True)
    for name, (help_text, default) in SCENES.items():
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.add_argument("--out", type=Path, default=Path(default), help=f"default: {default}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        make_video(args.scene, args.out)
    except VizError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def make_video(scene: str, out: Path) -> None:
    find_ffmpeg()  # fail now rather than after a minute of drawing
    try:
        from rlx.viz import scenes
        from rlx.viz.draw import FPS, HEIGHT, WIDTH
    except ModuleNotFoundError as exc:
        if exc.name != "PIL":
            raise
        raise VizError(
            'Pillow is missing. From the RLX folder run: pip install -e ".[viz]"'
        ) from exc

    if scene == "maze":
        maze = run_maze()
        print(f"value iteration converged in {maze.sweeps} sweeps")
        for i, ep in enumerate(maze.episodes, start=1):
            print(f"run {i}: {ep.length} steps, return {ep.ret:g}")
        frames = scenes.maze_frames(maze)
    else:
        lake = run_compare()
        for name, paths in (("random moves", lake.random), ("learned policy", lake.learned)):
            reached, fell = count_outcomes(lake.env, paths, max(map(len, paths)))
            n = len(paths)
            print(f"{name}: {reached}/{n} reached the goal, {fell} fell in, "
                  f"{n - reached - fell} ran out of steps")  # fmt: skip
        frames = scenes.compare_frames(lake)

    n = write_video(_progress(frames), out, WIDTH, HEIGHT, FPS)
    print(f"{out}: {n} frames, {n / FPS:.1f} s")


def _progress(frames: Iterable[bytes]) -> Iterator[bytes]:
    show = sys.stderr.isatty()
    for i, frame in enumerate(frames, start=1):
        if show and i % 10 == 0:
            print(f"\r{i} frames", end="", file=sys.stderr, flush=True)
        yield frame
    if show:
        print("\r", end="", file=sys.stderr)
