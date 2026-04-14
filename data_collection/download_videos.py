"""
data_collection/download_videos.py — Download Lines of Battle gameplay videos.

Uses yt-dlp to download from:
  • @TheSophieGames YouTube channel (official)
  • YouTube search results for "Lines of Battle gameplay"

Downloaded videos are stored as mp4 files in DATA_CFG.video_dir.
A manifest JSON tracks what has been downloaded to avoid re-downloading.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

from config import DATA_CFG, DataConfig


# ---------------------------------------------------------------------------
# Downloader
# ---------------------------------------------------------------------------

class VideoDownloader:
    """
    Wrapper around yt-dlp for downloading gameplay footage.

    Usage:
        dl = VideoDownloader()
        dl.download_channel("https://www.youtube.com/@TheSophieGames")
        dl.download_search("Lines of Battle gameplay", max_results=20)
    """

    def __init__(self, cfg: DataConfig = DATA_CFG):
        self.cfg      = cfg
        self.out_dir  = Path(cfg.video_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.out_dir / "manifest.json"
        self.manifest: dict[str, dict] = self._load_manifest()
        self._check_ytdlp()

    # ------------------------------------------------------------------ #
    # Public
    # ------------------------------------------------------------------ #

    def download_all_configured(self) -> None:
        """Download everything specified in DataConfig."""
        for url in self.cfg.youtube_channels:
            self.download_channel(url, max_videos=self.cfg.max_videos_per_source)

        for term in self.cfg.youtube_search_terms:
            self.download_search(term, max_results=self.cfg.max_videos_per_source)

    def download_channel(self, channel_url: str, max_videos: int = 50) -> list[Path]:
        """Download up to `max_videos` videos from a YouTube channel."""
        print(f"[DL] Channel: {channel_url} (max {max_videos})")
        return self._run_ytdlp(
            url    = channel_url,
            extra  = [
                "--playlist-end", str(max_videos),
                "--match-filter", "duration > 60",  # skip shorts < 1 min
            ],
        )

    def download_search(self, query: str, max_results: int = 20) -> list[Path]:
        """Download top `max_results` YouTube search results for a query."""
        search_url = f"ytsearch{max_results}:{query}"
        print(f"[DL] Search: {query!r} (max {max_results})")
        return self._run_ytdlp(url=search_url, extra=[])

    def download_url(self, url: str) -> Optional[Path]:
        """Download a single video by URL."""
        paths = self._run_ytdlp(url=url, extra=[])
        return paths[0] if paths else None

    # ------------------------------------------------------------------ #
    # Internal
    # ------------------------------------------------------------------ #

    def _run_ytdlp(self, url: str, extra: list[str]) -> list[Path]:
        """Invoke yt-dlp and return paths of newly downloaded files."""
        output_template = str(self.out_dir / "%(id)s.%(ext)s")

        cmd = [
            sys.executable, "-m", "yt_dlp",
            "--format", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/mp4",
            "--merge-output-format", "mp4",
            "--output", output_template,
            "--no-playlist",          # handled by --playlist-end
            "--write-info-json",      # save metadata
            "--no-overwrites",        # skip already downloaded
            "--quiet",
            "--progress",
        ] + extra + [url]

        before = set(self.out_dir.glob("*.mp4"))
        try:
            result = subprocess.run(cmd, check=True, capture_output=False)
        except subprocess.CalledProcessError as e:
            print(f"[DL] yt-dlp error (exit {e.returncode}) — skipping")
            return []
        after = set(self.out_dir.glob("*.mp4"))
        new_files = sorted(after - before)

        # Update manifest
        for p in new_files:
            vid_id = p.stem
            info_path = p.with_suffix(".info.json")
            meta: dict = {}
            if info_path.exists():
                with open(info_path) as f:
                    raw = json.load(f)
                meta = {
                    "title":    raw.get("title", ""),
                    "uploader": raw.get("uploader", ""),
                    "duration": raw.get("duration", 0),
                    "url":      raw.get("webpage_url", url),
                }
            self.manifest[vid_id] = meta
        self._save_manifest()

        print(f"[DL] Downloaded {len(new_files)} new video(s).")
        return new_files

    def _load_manifest(self) -> dict:
        if self.manifest_path.exists():
            with open(self.manifest_path) as f:
                return json.load(f)
        return {}

    def _save_manifest(self) -> None:
        with open(self.manifest_path, "w") as f:
            json.dump(self.manifest, f, indent=2)

    @staticmethod
    def _check_ytdlp() -> None:
        try:
            subprocess.run(
                [sys.executable, "-m", "yt_dlp", "--version"],
                check=True, capture_output=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise RuntimeError(
                "yt-dlp not found. Install it with:\n"
                "    pip install yt-dlp"
            )

    # ------------------------------------------------------------------ #
    # Stats
    # ------------------------------------------------------------------ #

    @property
    def n_downloaded(self) -> int:
        return len(self.manifest)

    @property
    def downloaded_paths(self) -> list[Path]:
        return sorted(self.out_dir.glob("*.mp4"))
