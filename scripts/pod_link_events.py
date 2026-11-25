"""Pod-side setup for an events dir whose replay parts already sit on the shared volume, then run
the trainer (user, 2026-11-25: the 60 GB volume is full; don't upload what is already there).

- replay parts (<events>/replay_parts.txt) are symlinked from --link-from after their md5 matches
  the local manifest (<events>/replay_md5.txt); an uploaded copy (or a partial one) is replaced by
  the link, a source that differs from the manifest stops the run;
- <events>/cache becomes a symlink to pod-local --cache-dir (the cache is as big as the events);
- every other argument goes to --then unchanged.

    python scripts/pod_link_events.py --events artifacts/fragevents_ftmore \
        --link-from artifacts/fragevents_full/events --then scripts/train_fragcurve.py \
        --out ... <trainer args>
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path


def md5(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--link-from", required=True)
    ap.add_argument("--cache-dir", default="/tmp/events_cache")
    ap.add_argument("--then", required=True)
    a, rest = ap.parse_known_args()
    ev, src = Path(a.events), Path(a.link_from)
    want = dict(line.split()[::-1] for line in (ev / "replay_md5.txt").read_text().splitlines())
    for name in (ev / "replay_parts.txt").read_text().split():
        s, d = src / name, ev / "events" / name
        if md5(s) != want[name]:
            sys.exit(f"{s}: md5 differs from the local manifest")
        if d.is_symlink():
            continue
        if d.exists():
            if md5(d) != want[name]:
                print(f"{d}: partial upload, replaced by the link", flush=True)
            d.unlink()  # duplicate (or partial copy) of the volume's own, verified file
        d.symlink_to(s.resolve())
    print(f"linked {len(want)} replay parts from {src}", flush=True)
    c = ev / "cache"
    if not c.is_symlink():
        if c.exists():
            c.rmdir()  # empty placeholder; fails loudly if it holds anything
        Path(a.cache_dir).mkdir(parents=True, exist_ok=True)
        c.symlink_to(a.cache_dir)
    os.execv(sys.executable, [sys.executable, a.then, "--events", a.events, *rest])


if __name__ == "__main__":
    main()
