from __future__ import annotations

import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests

from .config import ProjectConfig

BVID_RE = re.compile(r"(BV[0-9A-Za-z]{10})")


@dataclass
class IngestResult:
    media_path: Path
    wav_16k_path: Path
    title: str
    source_id: str
    uploader: str = ""


def extract_bvid(source: str) -> Optional[str]:
    m = BVID_RE.search(source)
    return m.group(1) if m else None


def download_bilibili_html5(
    bvid: str,
    work_dir: Path,
    threads: int = 12,
) -> tuple[Path, str, str]:
    """Fast 12-thread parallel HTTP Range downloader for public Bilibili videos using
    guest buvid3/buvid4 SPI cookies + HTML5 durl stream.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Referer": f"https://www.bilibili.com/video/{bvid}/",
    }
    session = requests.Session()
    session.headers.update(headers)

    spi = session.get("https://api.bilibili.com/x/frontend/finger/spi", timeout=15).json()
    if spi.get("code") == 0:
        session.cookies.set("buvid3", spi["data"]["b_3"], domain=".bilibili.com")
        session.cookies.set("buvid4", spi["data"]["b_4"], domain=".bilibili.com")

    view = session.get("https://api.bilibili.com/x/web-interface/view", params={"bvid": bvid}, timeout=15).json()
    if view.get("code") != 0:
        raise RuntimeError(f"Bilibili view API failed for {bvid}: {view}")

    vdata = view["data"]
    title = vdata.get("title", bvid)
    owner = vdata.get("owner", {}).get("name", "")
    cid = vdata["cid"]

    mp4_path = work_dir / f"{bvid}_source.mp4"
    if mp4_path.exists() and mp4_path.stat().st_size > 100_000:
        return mp4_path, title, owner

    play = session.get(
        "https://api.bilibili.com/x/player/playurl",
        params={"bvid": bvid, "cid": cid, "qn": 64, "fnval": 1, "platform": "html5", "high_quality": 1},
        timeout=15,
    ).json()
    if play.get("code") != 0:
        raise RuntimeError(f"Bilibili HTML5 playurl failed for {bvid}: {play}")

    durl = play["data"]["durl"][0]
    url = durl["url"]
    total_size = int(durl["size"])
    print(f"[download] Bilibili {bvid} ({title}) | {total_size/1e6:.2f} MB | {threads} threads", flush=True)

    chunk = (total_size + threads - 1) // threads
    ranges = [(i, i * chunk, min(total_size - 1, (i + 1) * chunk - 1)) for i in range(threads)]

    def _fetch_part(item: tuple[int, int, int]) -> Path:
        idx, a, b = item
        part_p = work_dir / f"{bvid}_part_{idx:02d}.bin"
        expected = b - a + 1
        for attempt in range(5):
            try:
                h = dict(headers)
                h["Range"] = f"bytes={a}-{b}"
                with requests.get(url, headers=h, stream=True, timeout=60) as r:
                    r.raise_for_status()
                    data = r.content
                    if len(data) == expected:
                        part_p.write_bytes(data)
                        return part_p
            except Exception as exc:
                if attempt == 4:
                    raise RuntimeError(f"Failed range chunk {idx} after 5 attempts: {exc}") from exc
        raise RuntimeError(f"Failed range chunk {idx}")

    with ThreadPoolExecutor(max_workers=threads) as ex:
        parts = list(ex.map(_fetch_part, ranges))

    with open(mp4_path, "wb") as out:
        for p in parts:
            out.write(p.read_bytes())
            p.unlink(missing_ok=True)

    return mp4_path, title, owner


def extract_wav_16k(
    media_path: Path,
    wav_16k_path: Path,
    cfg: ProjectConfig,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> Path:
    if not cfg.ffmpeg:
        raise FileNotFoundError("FFmpeg not found. Install FFmpeg or set paths.ffmpeg / ORANGEPYT_FFMPEG.")
    wav_16k_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(cfg.ffmpeg), "-y", "-hide_banner", "-loglevel", "error"]
    if start_sec is not None and start_sec > 0:
        cmd += ["-ss", f"{start_sec:.3f}"]
    cmd += ["-i", str(media_path)]
    if end_sec is not None and end_sec > 0:
        dur = end_sec - (start_sec or 0.0)
        if dur > 0:
            cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-vn", "-ar", "16000", "-ac", "1", str(wav_16k_path)]
    subprocess.run(cmd, check=True)
    return wav_16k_path


def ingest_source(
    source: str,
    work_dir: Path,
    cfg: ProjectConfig,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> IngestResult:
    """Ingest a local audio/video file, Bilibili URL/BVID, or yt-dlp-supported URL."""
    work_dir.mkdir(parents=True, exist_ok=True)
    local_p = Path(source).expanduser()

    if local_p.is_file():
        title = local_p.stem
        source_id = local_p.stem
        media_path = local_p
        uploader = ""
    else:
        bvid = extract_bvid(source)
        if bvid:
            media_path, title, uploader = download_bilibili_html5(bvid, work_dir)
            source_id = bvid
        elif source.startswith(("http://", "https://")):
            ytdlp = shutil.which("yt-dlp")
            if not ytdlp:
                raise RuntimeError(
                    f"URL '{source}' is not a Bilibili link and `yt-dlp` is not installed. "
                    "Install yt-dlp (`pip install yt-dlp`) or provide a local audio/video file."
                )
            out_tpl = str(work_dir / "url_source.%(ext)s")
            subprocess.run([ytdlp, "-f", "bestaudio/best", "-o", out_tpl, source], check=True)
            candidates = sorted(work_dir.glob("url_source.*"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not candidates:
                raise RuntimeError("yt-dlp completed but no output media file was found.")
            media_path = candidates[0]
            title = media_path.stem
            source_id = "url_source"
            uploader = ""
        else:
            raise FileNotFoundError(f"Input source not found as local file or supported URL: {source}")

    wav_16k = work_dir / f"{source_id}_16k.wav"
    extract_wav_16k(media_path, wav_16k, cfg, start_sec=start_sec, end_sec=end_sec)
    return IngestResult(
        media_path=media_path,
        wav_16k_path=wav_16k,
        title=title,
        source_id=source_id,
        uploader=uploader,
    )
