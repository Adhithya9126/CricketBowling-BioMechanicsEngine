"""Download the sample Wikimedia Commons cricket bowling clip and convert to MP4."""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

import cv2

WIKIMEDIA_PAGE = "https://commons.wikimedia.org/wiki/File:Ben_Stokes_bowling,_2012.ogv"
USER_AGENT = "Mozilla/5.0 (compatible; BowlingBiomechanicsEngine/1.1)"


def find_video_url(html: str) -> str | None:
    pattern = r'href="(https://upload\.wikimedia\.org/wikipedia/commons/[^"]+Ben_Stokes_bowling[^"]+)"'
    matches = re.findall(pattern, html)
    if not matches:
        broad = r'"(https://upload\.wikimedia\.org/wikipedia/commons/[^"]+)"'
        matches = [m for m in re.findall(broad, html) if "Ben_Stokes" in m and m.endswith(".ogv")]
    if not matches:
        return None
    return matches[0].replace("&amp;", "&")


def transcode_to_mp4(src_path: Path, dst_path: Path) -> None:
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open downloaded video: {src_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dst_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to initialize MP4 writer at: {dst_path}")

    frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        frames += 1

    cap.release()
    writer.release()
    print(f"Converted {frames} frames -> {dst_path} ({width}x{height} @ {fps:.2f} FPS)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download sample fast-bowling video clip.")
    parser.add_argument("--output", default="test_bowler.mp4", help="Output MP4 file path.")
    args = parser.parse_args()

    print(f"Fetching Wikimedia metadata: {WIKIMEDIA_PAGE}")
    req = urllib.request.Request(WIKIMEDIA_PAGE, headers={"User-Agent": USER_AGENT})
    html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="ignore")
    download_url = find_video_url(html)
    if not download_url:
        print("Error: Could not find video URL on Wikimedia page.", file=sys.stderr)
        return 1

    print(f"Downloading source clip: {download_url}")
    req_dl = urllib.request.Request(download_url, headers={"User-Agent": USER_AGENT})
    with tempfile.NamedTemporaryFile(suffix=".ogv", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        with urllib.request.urlopen(req_dl, timeout=60) as resp:
            tmp.write(resp.read())

    try:
        transcode_to_mp4(tmp_path, Path(args.output))
    finally:
        tmp_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
