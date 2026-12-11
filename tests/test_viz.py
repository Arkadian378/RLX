import re
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import pytest

import rlx.dashboard
from rlx.viz import cli, encode, style
from rlx.viz.encode import VizError
from rlx.viz.runs import count_outcomes, run_compare, run_maze

STATIC = Path(rlx.dashboard.__file__).parent / "static"


@pytest.fixture(scope="module")
def maze():
    return run_maze()


@pytest.fixture(scope="module")
def lake():
    return run_compare()


# -------------------------------------------------------------- colours
def test_value_colors_go_from_magenta_through_dark_to_cyan():
    assert style.value_color(0) == style.TILE
    assert style.value_color(1) == style.VALUE_HIGH
    r, _, b = style.value_color(-1)
    assert r > 200 and r > 2 * b
    assert style.value_color(5) == style.value_color(1)  # out of range is clamped


def test_mixed_signs_keep_zero_dark_and_negatives_negative():
    x = style.scale_values(np.array([-2.0, 0.0, 4.0]), np.ones(3, bool))
    assert x.tolist() == [-0.5, 0.0, 1.0]


def test_one_sign_never_goes_magenta_and_best_is_cyan():
    # CliffWalking: every value is negative.
    x = style.scale_values(np.array([-13.0, -7.0, -1.0]), np.ones(3, bool))
    assert x[0] == pytest.approx(style.LOW) and x[2] == pytest.approx(1)
    assert (np.diff(x) > 0).all()
    # Positive and close together: stretched as well.
    x = style.scale_values(np.array([8.0, 9.0, 10.0]), np.ones(3, bool))
    assert x[0] == pytest.approx(style.LOW) and x[2] == pytest.approx(1)


def test_cells_without_a_value_stay_dark():
    assert not style.scale_values(np.zeros(4), np.ones(4, bool)).any()
    # Terminals (always 0) are not free cells: they neither count nor get a colour.
    x = style.scale_values(np.array([-5.0, -1.0, 0.0]), np.array([True, True, False]))
    assert x[1] == pytest.approx(1) and x[2] == 0.0


def test_dashboard_and_videos_share_the_palette():
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    triples = {
        name: tuple(int(v) for v in rgb.split(","))
        for name, rgb in re.findall(r"--([\w-]+): (\d+, \d+, \d+);", css)
    }
    for name in ["bg", "tile", "wall", "wall-edge", "text", "muted", "cyan", "magenta", "yellow"]:
        assert triples[name] == getattr(style, name.upper().replace("-", "_")), name
    for name in ["violet", "value-high", "arrow", "pit", "shine", "agent-edge"]:
        assert triples[name] == getattr(style, name.upper().replace("-", "_")), name


# ----------------------------------------------------------------- runs
def test_maze_converges_and_both_episodes_reach_the_goal(maze):
    assert maze.sweeps == 46
    assert not maze.values[0].any() and maze.values[1].any()
    assert [maze.env.tile(ep.states[-1]) for ep in maze.episodes] == ["G", "G"]


def test_compare_final_score(lake):
    assert count_outcomes(lake.env, lake.random, 200) == (0, 100)
    assert count_outcomes(lake.env, lake.learned, 200) == (88, 0)


def test_score_is_counted_at_the_moment_shown(lake):
    assert count_outcomes(lake.env, lake.learned, 0) == (0, 0)
    reached = [count_outcomes(lake.env, lake.learned, t)[0] for t in range(201)]
    assert reached == sorted(reached) and 0 < reached[100] < 88
    # The goal is 14 moves away: nobody can be there sooner.
    assert reached[13] == 0


# -------------------------------------------------------------- drawing
def test_frames_have_the_size_ffmpeg_is_told(maze, lake):
    pytest.importorskip("PIL")
    from rlx.viz import draw, scenes

    size = draw.WIDTH * draw.HEIGHT * 3
    for frames in (scenes.maze_frames(maze), scenes.compare_frames(lake)):
        assert [len(f) for f in islice(frames, 33)] == [size] * 33


def test_glow_lights_up_the_surroundings():
    pytest.importorskip("PIL")
    from rlx.viz.draw import Frame

    blank, lit = Frame(), Frame()
    lit.goal(640, 360)
    near, far = (640, 390), (100, 100)
    assert sum(lit.render().getpixel(near)) > sum(blank.render().getpixel(near)) + 15
    assert lit.render().getpixel(far) == blank.render().getpixel(far)


def test_missing_fonts_fall_back(monkeypatch):
    pytest.importorskip("PIL")
    from rlx.viz import draw

    monkeypatch.setattr(draw, "FONTS", {False: [("no-such-font.ttf", 0)], True: []})
    draw.font.cache_clear()
    frame = draw.Frame()
    frame.text(100, 100, "sweep 1", style.CYAN, 20, anchor="rm")
    draw.font.cache_clear()
    assert len(frame.image.getcolors(10_000)) > 1


# ------------------------------------------------- encoding (no ffmpeg)
def test_missing_ffmpeg_is_a_clear_error(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(encode.shutil, "which", lambda _: None)
    assert cli.main(["maze", "--out", str(tmp_path / "maze.mp4")]) == 1
    assert "ffmpeg was not found" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_ffmpeg_command_matches_the_spec():
    cmd = " ".join(encode.ffmpeg_command("ffmpeg", Path("a.mp4"), 1280, 720, 30))
    for part in ["-s 1280x720 -r 30", "libx264", "-pix_fmt yuv420p", "-movflags +faststart"]:
        assert part in cmd


def fake_ffmpeg(monkeypatch, script):
    """Replaces ffmpeg with a Python one-liner that gets the output path as argv[1]."""
    monkeypatch.setattr(encode, "find_ffmpeg", lambda: sys.executable)
    monkeypatch.setattr(
        encode, "ffmpeg_command", lambda exe, out, *_: [exe, "-c", script, str(out)]
    )


def test_frames_are_piped_to_ffmpeg(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch, "import sys; open(sys.argv[1], 'wb').write(sys.stdin.buffer.read())")
    out = tmp_path / "out.mp4"
    assert encode.write_video([b"one", b"two"], out, 1, 1, 30) == 2
    assert out.read_bytes() == b"onetwo"
    assert list(tmp_path.iterdir()) == [out]


def test_ffmpeg_failure_is_reported_and_leaves_nothing_behind(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch, "import sys; open(sys.argv[1], 'w').close(); sys.exit('bad codec')")
    frames = (b"x" * 1_000_000 for _ in range(20))
    with pytest.raises(VizError, match="bad codec"):
        encode.write_video(frames, tmp_path / "out.mp4", 1, 1, 30)
    assert not list(tmp_path.iterdir())


def test_output_folder_must_exist(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch, "")
    with pytest.raises(VizError, match="does not exist"):
        encode.write_video([], tmp_path / "nope" / "out.mp4", 1, 1, 30)
