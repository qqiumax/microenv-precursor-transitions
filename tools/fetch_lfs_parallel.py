#!/usr/bin/env python3
"""Resumable parallel HTTP Range downloader with SHA-256 verification.

Used because GitHub LFS media is reachable on this machine but a single
connection is slow and the git-lfs smudge process stalled.
"""
import argparse
import concurrent.futures as cf
import hashlib
import os
import sys
import threading
import time
from pathlib import Path

import requests


def sha256_file(path: Path, bufsize: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sha256", default="", help="expected sha256; if omitted, compute and record")
    ap.add_argument("--size", required=True, type=int)
    ap.add_argument("--chunk-mb", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    out = Path(args.out)
    parts = out.with_suffix(out.suffix + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    chunk = int(args.chunk_mb * 1024 * 1024)
    ranges = []
    idx = 0
    for start in range(0, args.size, chunk):
        end = min(start + chunk - 1, args.size - 1)
        ranges.append((idx, start, end))
        idx += 1

    print_lock = threading.Lock()
    done_count = 0
    done_bytes = 0
    t0 = time.time()

    def fetch(item):
        nonlocal done_count, done_bytes
        i, start, end = item
        expected = end - start + 1
        part = parts / f"part_{i:05d}"
        if part.exists() and part.stat().st_size == expected:
            with print_lock:
                done_count += 1
                done_bytes += expected
            return expected
        last_err = None
        for attempt in range(1, 9):
            try:
                tmp = parts / f"part_{i:05d}.tmp"
                headers = {"Range": f"bytes={start}-{end}", "User-Agent": "research-pilot/1.0"}
                with requests.get(args.url, headers=headers, stream=True, timeout=(20, 180)) as r:
                    if r.status_code != 206:
                        raise RuntimeError(f"expected HTTP 206, got {r.status_code}")
                    cr = r.headers.get("Content-Range", "")
                    if not cr.startswith(f"bytes {start}-{end}/"):
                        raise RuntimeError(f"unexpected Content-Range {cr!r}")
                    got = 0
                    with open(tmp, "wb") as fh:
                        for block in r.iter_content(chunk_size=262144):
                            if block:
                                fh.write(block)
                                got += len(block)
                if got != expected:
                    raise RuntimeError(f"short read {got}/{expected}")
                os.replace(tmp, part)
                with print_lock:
                    done_count += 1
                    done_bytes += expected
                    el = max(time.time() - t0, 1e-6)
                    if done_count % 5 == 0 or done_count == len(ranges):
                        print(
                            f"{done_count}/{len(ranges)} parts, "
                            f"{done_bytes/1e6:.1f}/{args.size/1e6:.1f} MB, "
                            f"avg {done_bytes/1e6/el:.3f} MB/s, elapsed {el:.0f}s",
                            flush=True,
                        )
                return expected
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(min(2 * attempt, 15))
        raise RuntimeError(f"part {i} failed after retries: {last_err}")

    print(f"downloading {args.size} bytes in {len(ranges)} parts with {args.workers} workers", flush=True)
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(fetch, item) for item in ranges]
        for fut in cf.as_completed(futures):
            fut.result()

    tmp_out = out.with_suffix(out.suffix + ".assembling")
    with open(tmp_out, "wb") as dst:
        for i, start, end in ranges:
            part = parts / f"part_{i:05d}"
            with open(part, "rb") as src:
                while True:
                    b = src.read(8 * 1024 * 1024)
                    if not b:
                        break
                    dst.write(b)
    print("assembled; computing sha256 ...", flush=True)
    got_sha = sha256_file(tmp_out)
    if args.sha256 and got_sha.lower() != args.sha256.lower():
        print(f"SHA256 MISMATCH got={got_sha} expected={args.sha256}", file=sys.stderr)
        return 2
    os.replace(tmp_out, out)
    with open(str(out) + ".sha256", "w", encoding="utf-8") as fh:
        fh.write(got_sha + "\n")
    import shutil
    shutil.rmtree(parts, ignore_errors=True)
    print(f"OK {out} sha256={got_sha} elapsed={time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
