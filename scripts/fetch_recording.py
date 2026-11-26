"""Download one public RF recording into data/recordings/ and verify it.

    python -m scripts.fetch_recording                       # the Tampere Mambo clip
    python -m scripts.fetch_recording --id tampere_mambo_control_2g

Streams the file in 1 MiB chunks to <name>.sigmf-data.part while computing its
MD5, checks the byte count and the MD5 against the dataset record, and only then
renames it to <name>.sigmf-data and writes the <name>.sigmf-meta sidecar (source
URL, licence, authors, citation, checksum). A wrong size or checksum leaves no
data file behind. data/ is gitignored: the recording is never committed.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

from magnull.sources.recordings import RECORDINGS, Recording, write_sigmf_meta

CHUNK = 1 << 20


class FetchError(RuntimeError):
    pass


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(rec: Recording, data_dir: Path, url: str | None = None, quiet: bool = False) -> Path:
    """Download (or re-verify) `rec`; return the verified data path."""
    target = rec.data_path(data_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == rec.size_bytes and md5_of(target) == rec.md5:
        write_sigmf_meta(rec, data_dir)
        if not quiet:
            print(f"already present and verified: {target}")
        return target

    part = target.with_name(target.name + ".part")
    h, done = hashlib.md5(), 0
    req = urllib.request.Request(url or rec.url, headers={"User-Agent": "magnull-fetch"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
            for chunk in iter(lambda: resp.read(CHUNK), b""):
                out.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if not quiet and done % (50 * CHUNK) < CHUNK:
                    print(f"  {done / 1e6:7.0f} / {rec.size_bytes / 1e6:.0f} MB", flush=True)
        if done != rec.size_bytes:
            raise FetchError(f"size mismatch: got {done} bytes, expected {rec.size_bytes}")
        if h.hexdigest() != rec.md5:
            raise FetchError(f"MD5 mismatch: got {h.hexdigest()}, expected {rec.md5}")
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    part.replace(target)
    write_sigmf_meta(rec, data_dir)
    if not quiet:
        print(f"verified {done} bytes, MD5 {rec.md5}: {target}")
    return target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--id", default="tampere_mambo_control_2g", choices=sorted(RECORDINGS))
    ap.add_argument("--data-dir", default="data", type=Path)
    args = ap.parse_args(argv)
    rec = RECORDINGS[args.id]
    print(f"{rec.title}\n{rec.citation}")
    try:
        fetch(rec, args.data_dir)
    except FetchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
