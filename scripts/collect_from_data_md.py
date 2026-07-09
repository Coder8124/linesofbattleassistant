"""scripts/collect_from_data_md.py — one-shot collector for the URLs in data.md.

Downloads each YouTube video (yt-dlp format 18, no ffmpeg needed), extracts
frames with OpenCV at a fixed interval, then runs the CV parser to produce
(state, action) .npz training samples.

    python -m scripts.collect_from_data_md --data-md ../data.md --interval 0.5
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2

from config import DATA_CFG
from data_collection.parse_game_state import GameStateParser


def read_urls(data_md: Path) -> list[str]:
    urls = []
    for line in data_md.read_text().splitlines():
        line = line.strip()
        if line.startswith("http"):
            urls.append(line.split("&")[0])   # drop &t=… trailing params
    return urls


def download(url: str, out_dir: Path) -> Path | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    vid_id = url.rsplit("=", 1)[-1]
    dest = out_dir / f"{vid_id}.mp4"
    if dest.exists():
        print(f"  [skip] {vid_id} already downloaded")
        return dest
    # format 18 = 360p mp4 muxed (no ffmpeg merge needed)
    cmd = ["yt-dlp", "-f", "18/worst[height<=360]/worst",
           "-o", str(dest), "--no-warnings", url]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not dest.exists():
        print(f"  [FAIL] {vid_id}: {r.stderr.strip().splitlines()[-1:]}")
        return None
    print(f"  [ok]   {vid_id}  ({dest.stat().st_size/1e6:.1f} MB)")
    return dest


def extract_frames(video: Path, frames_root: Path, interval_sec: float) -> Path:
    out = frames_root / video.stem
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.png")):
        print(f"  [skip] frames for {video.stem} exist")
        return out
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(fps * interval_sec))
    idx = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            cv2.imwrite(str(out / f"{saved:06d}.png"), frame)
            saved += 1
        idx += 1
    cap.release()
    print(f"  [ok]   {video.stem}: {saved} frames")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-md", default="../data.md")
    ap.add_argument("--interval", type=float, default=0.5)
    args = ap.parse_args()

    urls = read_urls(Path(args.data_md))
    print(f"[collect] {len(urls)} URLs from {args.data_md}")

    videos_dir = Path(DATA_CFG.video_dir)
    frames_dir = Path(DATA_CFG.frames_dir)

    frame_dirs = []
    for url in urls:
        print(f"[download] {url}")
        v = download(url, videos_dir)
        if v is None:
            continue
        frame_dirs.append(extract_frames(v, frames_dir, args.interval))

    print("[parse] running CV parser on all frame dirs…")
    parser = GameStateParser()
    total = 0
    for fd in frame_dirs:
        n = parser.process_video_frames(str(fd), outcome=0.0)
        print(f"  {fd.name}: {n} samples")
        total += n
    print(f"[collect] DONE — {total} training samples in {DATA_CFG.datasets_dir}")


if __name__ == "__main__":
    main()
