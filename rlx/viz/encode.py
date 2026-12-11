"""Pipe raw frames into ffmpeg."""

from __future__ import annotations

import contextlib
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path


class VizError(RuntimeError):
    """A problem the user can fix: shown as a message, without a traceback."""


def find_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise VizError(
            "ffmpeg was not found on your PATH. It is needed to write the video.\n"
            "Install it (https://ffmpeg.org/download.html) with one of:\n"
            "  Windows  winget install ffmpeg\n"
            "  macOS    brew install ffmpeg\n"
            "  Linux    sudo apt install ffmpeg"
        )
    return path


def ffmpeg_command(ffmpeg: str, out: Path, width: int, height: int, fps: int) -> list[str]:
    return [
        *(ffmpeg, "-y", "-loglevel", "error"),
        *("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps)),
        *("-i", "-", "-an"),
        *("-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p"),
        *("-movflags", "+faststart", "-f", "mp4", str(out)),
    ]


def write_video(frames: Iterable[bytes], out: Path, width: int, height: int, fps: int) -> int:
    """Encode raw RGB ``frames`` to an H.264 MP4 and return how many were written."""
    ffmpeg = find_ffmpeg()
    if not out.parent.is_dir():
        raise VizError(f"The folder {out.parent} does not exist.")
    # Written next to the target and renamed at the end: a failure never leaves a broken video.
    part = out.with_name(out.name + ".part")
    n = 0
    try:
        with tempfile.TemporaryFile() as log:
            cmd = ffmpeg_command(ffmpeg, part, width, height, fps)
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log)
            assert proc.stdin is not None
            try:
                for frame in frames:
                    try:
                        proc.stdin.write(frame)
                    except OSError:
                        break  # ffmpeg died: its own message, below, says why
                    n += 1
                with contextlib.suppress(OSError):
                    proc.stdin.close()
            except BaseException:
                proc.kill()
                raise
            finally:
                code = proc.wait()
            log.seek(0)
            message = log.read().decode(errors="replace").strip()
        if code != 0:
            raise VizError(f"ffmpeg failed (exit code {code}):\n{message}")
        part.replace(out)
    finally:
        part.unlink(missing_ok=True)
    return n
