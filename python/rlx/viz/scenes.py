"""Turn a recorded run into the frames of a video."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from rlx.envs import GridEnv
from rlx.envs.grid import MOVES
from rlx.viz import style
from rlx.viz.draw import FPS, HEIGHT, WIDTH, Frame, Point
from rlx.viz.runs import CompareRun, MazeRun, Path, count_outcomes

SWEEP_FRAMES = 7  # about 230 ms
STEP_FRAMES = 5  # about 165 ms
RING_FRAMES = 20  # about 650 ms


def smooth(t: float) -> float:
    return t * t * (3 - 2 * t)


def lerp(a: Point, b: Point, t: float) -> Point:
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def hold(frame: Frame, seconds: float) -> Iterator[bytes]:
    """The same picture for a while."""
    data = frame.to_bytes()
    for _ in range(round(seconds * FPS)):
        yield data


class Grid:
    """Where the cells of ``env`` are on screen."""

    def __init__(self, env: GridEnv, x0: float, y0: float, cell: float) -> None:
        self.env, self.x0, self.y0, self.cell = env, x0, y0, cell
        self.width = env.n_cols * cell
        self.height = env.n_rows * cell
        tiles = "".join(env.layout)
        self.tiles = list(enumerate(tiles))
        self.free = np.array([ch in ".S" for ch in tiles])

    def corner(self, s: int) -> Point:
        r, c = self.env.to_cell(s)
        return self.x0 + c * self.cell, self.y0 + r * self.cell

    def center(self, s: int) -> Point:
        x, y = self.corner(s)
        return x + self.cell / 2, y + self.cell / 2


# ---------------------------------------------------------------- maze
def maze_frames(run: MazeRun) -> Iterator[bytes]:
    """Values filling the maze sweep by sweep, then the agent following the policy."""
    cell = 66
    x0 = (WIDTH - run.env.n_cols * cell) / 2
    y0 = (HEIGHT - run.env.n_rows * cell) / 2 + 23  # leaves room for the header
    grid = Grid(run.env, x0, y0, cell)
    colors = [_cell_colors(grid, v) for v in run.values]

    def board(rgb: np.ndarray, sweep: int) -> Frame:
        return _maze_board(grid, rgb, run.values[sweep], run.policies[sweep])

    start = board(colors[0], 0)
    _header(start, grid, "VALUE ITERATION", "sweep 0")
    yield from hold(start, 1.0)
    for k in range(1, run.sweeps + 1):
        for f in range(1, SWEEP_FRAMES + 1):
            t = smooth(f / SWEEP_FRAMES)
            frame = board(colors[k - 1] + (colors[k] - colors[k - 1]) * t, k)
            _header(frame, grid, "VALUE ITERATION", f"sweep {k}")
            yield frame.to_bytes()

    solved = board(colors[-1], run.sweeps)
    found = Frame(solved)
    _header(found, grid, "POLICY FOUND", f"{run.sweeps} sweeps")
    yield from hold(found, 1.3)

    for i, episode in enumerate(run.episodes, start=1):
        yield from _follow(solved, grid, episode.states, f"run {i}")
        yield from _arrive(solved, grid, episode.states, f"run {i}", last=i == len(run.episodes))


def _cell_colors(grid: Grid, values: np.ndarray) -> np.ndarray:
    xs = style.scale_values(values, grid.free)
    return np.array([style.cell_color(x) for x in xs], dtype=float)


def _maze_board(grid: Grid, rgb: np.ndarray, values: np.ndarray, policy: np.ndarray) -> Frame:
    frame = Frame()
    size = grid.cell - 4  # 2 px of margin on every side
    for s, ch in grid.tiles:
        x, y = grid.corner(s)
        x, y = x + 2, y + 2
        if ch == "#":
            frame.rect(x, y, size, size, style.WALL, style.WALL_EDGE)
            continue
        if not grid.free[s]:
            frame.rect(x, y, size, size, style.TILE)
            (frame.goal if ch == "G" else frame.hole)(*grid.center(s))
            continue
        r, g, b = (int(v) for v in rgb[s])
        edge = style.CYAN if ch == "S" else None
        frame.rect(x, y, size, size, (r, g, b), edge)
        greedy = np.flatnonzero(policy[s] >= policy[s].max() - 1e-6)
        # No arrow where no value has arrived yet: that "policy" only says what to avoid.
        if len(greedy) < 4 and abs(values[s]) > style.EPS:
            for a in greedy:
                dy, dx = MOVES[a]
                frame.arrow(*grid.center(s), dx, dy, centred=len(greedy) == 1)
    return frame


def _header(frame: Frame, grid: Grid, left: str, right: str) -> None:
    y = grid.y0 - 33
    frame.text(grid.x0, y, left, style.TEXT, 24, bold=True)
    frame.text(grid.x0 + grid.width, y, right, style.CYAN, 20, anchor="rm")


def _follow(board: Frame, grid: Grid, states: Path, label: str) -> Iterator[bytes]:
    cells = [grid.center(s) for s in states]
    for i in range(1, len(cells)):
        for f in range(1, STEP_FRAMES + 1):
            here = lerp(cells[i - 1], cells[i], smooth(f / STEP_FRAMES))
            frame = Frame(board)
            frame.trail([*cells[:i], here])
            frame.agent(*here)
            _header(frame, grid, "FOLLOWING THE POLICY", f"{label} · step {i}")
            yield frame.to_bytes()


def _arrive(board: Frame, grid: Grid, states: Path, label: str, last: bool) -> Iterator[bytes]:
    tile = grid.env.tile(states[-1])
    cells = [grid.center(s) for s in states]
    end = Frame(board)
    end.trail(cells)
    end.agent(*cells[-1])
    title = {"G": "GOAL", "H": "FELL IN"}.get(tile, "OUT OF STEPS")
    _header(end, grid, title, f"{label} · {len(states) - 1} steps")
    if tile == "G":
        for f in range(RING_FRAMES):
            frame = Frame(end)
            frame.ring(*cells[-1], f / RING_FRAMES)
            yield frame.to_bytes()
    yield from hold(end, 1.5 if last else 0.6)


# ------------------------------------------------------------- compare
CROWD_STEP_FRAMES = 3  # up to 200 steps: 100 ms each


def compare_frames(run: CompareRun) -> Iterator[bytes]:
    """Two crowds crossing the lake side by side: random moves against the learned policy."""
    cell, y0 = 54, 151
    margin = 122
    left = Grid(run.env, margin, y0, cell)
    right = Grid(run.env, WIDTH - margin - left.width, y0, cell)
    # Only for drawing: spreads the agents over their cell so that they can all be seen.
    n = max(len(run.random), len(run.learned))
    spread = np.random.default_rng(7).uniform(-16, 16, size=(n, 2))

    board = Frame()
    for grid, title, color in (
        (left, "RANDOM MOVES", style.MAGENTA),
        (right, "LEARNED POLICY", style.CYAN),
    ):
        _lake_board(board, grid)
        board.text(grid.x0, y0 - 31, title, color, 24, bold=True)

    def picture(step: int, t: float) -> Frame:
        frame = Frame(board)
        _crowd(frame, left, run.random, spread, step, t, style.MAGENTA)
        _crowd(frame, right, run.learned, spread, step, t, style.CYAN)
        return frame

    yield from hold(picture(0, 0), 1.0)
    n_steps = max(len(p) - 1 for p in [*run.random, *run.learned])
    for step in range(n_steps):
        for f in range(1, CROWD_STEP_FRAMES):
            yield picture(step, f / CROWD_STEP_FRAMES).to_bytes()
        yield picture(step + 1, 0).to_bytes()
    yield from hold(picture(n_steps, 0), 2.5)


def _lake_board(frame: Frame, grid: Grid) -> None:
    m = 1.5
    size = grid.cell - 2 * m
    for s, ch in grid.tiles:
        x, y = grid.corner(s)
        if ch == "H":
            edge = style.mix(style.PIT, style.MAGENTA, 0.65)
            pit = style.mix(style.BG, style.PIT, 0.5)  # darker, so the fallen stand out
            frame.rect(x + m, y + m, size, size, pit, edge, 2)
        elif ch == "G":
            fill = style.mix(style.BG, style.YELLOW, 0.2)
            frame.rect(x + m, y + m, size, size, fill, style.YELLOW, 3)
        else:
            frame.rect(x + m, y + m, size, size, style.TILE)


def _crowd(
    frame: Frame, grid: Grid, paths: list[Path], spread: np.ndarray, step: int, t: float,
    color: style.Color,
) -> None:  # fmt: skip
    """Every agent after ``step`` moves and a fraction ``t`` of the next one, and the score."""
    for path, (jx, jy) in zip(paths, spread, strict=False):
        last = len(path) - 1
        a, b = path[min(step, last)], path[min(step + 1, last)]
        x, y = lerp(grid.center(a), grid.center(b), smooth(t))
        dot = color
        if step >= last:
            fallen = style.mix(style.PIT, style.MAGENTA, 0.65)
            dot = {"G": style.YELLOW, "H": fallen}.get(grid.env.tile(a), color)
        frame.circle(x + jx, y + jy, 4.5, dot)

    reached, fell = count_outcomes(grid.env, paths, step)
    y = grid.y0 + grid.height + 24
    gold = style.YELLOW if reached else style.MUTED
    frame.text(grid.x0, y, f"{reached:>3} reached the goal", gold, 20, bold=True)
    red = style.MAGENTA if fell else style.MUTED
    frame.text(grid.x0 + grid.width, y, f"{fell} fell in", red, 20, bold=True, anchor="rm")
