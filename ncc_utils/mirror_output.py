"""Mirror the external output folder into the project's ``output/`` (structure + cheap files).

For every folder of ``SRC`` the same folder is created under ``DST`` with a ``.gitkeep`` (content
``GITKEEP``, never removed afterwards). Then the "cheap" files are copied:

* copied:  .json .png .pdf .csv .done .txt and zipped CSVs (``name.csv.zip``);
* skipped: .npy .npz (expensive, stay in ``SRC`` only);
* held:    any other extension, any other .zip, and any cheap file larger than ``MAX_BYTES``
           (100 MB, the per-file limit of git hosts) -> listed in the report for a manual check.

Existing files in ``DST`` are never overwritten: a destination file of the same size is
skipped; one of a different size is reported as a conflict. Nothing in ``SRC`` is modified.

Usage (from the project root)::

    python -m ncc_utils.mirror_output [--src D:/.../output] [--dst output] [--report held.csv]
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil

SRC = "D:/Universidad/2026_2/neuroia/output"
DST = "output"
GITKEEP = "# dummy file for keeping folder structure"
CHEAP = {".json", ".png", ".pdf", ".csv", ".done", ".txt"}
EXPENSIVE = {".npy", ".npz"}
MAX_BYTES = 100e6


def classify(name, size):
    low = name.lower()
    if low.endswith(".csv.zip"):
        kind = "cheap"
    else:
        ext = os.path.splitext(low)[1]
        kind = "cheap" if ext in CHEAP else "expensive" if ext in EXPENSIVE else "held"
    if kind == "cheap" and size > MAX_BYTES:
        return "held"
    return kind


def mirror(src=SRC, dst=DST):
    stats = dict(dirs=0, gitkeeps=0, copied=0, copied_bytes=0, skipped_existing=0, expensive=0)
    held, conflicts = [], []
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        out = os.path.normpath(os.path.join(dst, rel))
        os.makedirs(out, exist_ok=True)
        stats["dirs"] += 1
        keep = os.path.join(out, ".gitkeep")
        if not os.path.exists(keep):
            with open(keep, "w", encoding="utf-8", newline="") as f:
                f.write(GITKEEP)
            stats["gitkeeps"] += 1
        for name in files:
            p = os.path.join(root, name)
            size = os.path.getsize(p)
            kind = classify(name, size)
            relf = os.path.normpath(os.path.join(rel, name))
            if kind == "expensive":
                stats["expensive"] += 1
                continue
            if kind == "held":
                held.append((relf, size))
                continue
            q = os.path.join(out, name)
            if os.path.exists(q):
                if os.path.getsize(q) == size:
                    stats["skipped_existing"] += 1
                else:
                    conflicts.append((relf, size))
                continue
            shutil.copy2(p, q)
            stats["copied"] += 1
            stats["copied_bytes"] += size
    return stats, held, conflicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dst", default=DST)
    ap.add_argument("--report", default=None, help="CSV listing held files and conflicts")
    a = ap.parse_args()
    stats, held, conflicts = mirror(a.src, a.dst)
    print({k: (round(v / 1e6, 1) if k == "copied_bytes" else v) for k, v in stats.items()},
          "(copied_bytes in MB)")
    print(f"held for check: {len(held)} files, {sum(s for _, s in held) / 1e6:.1f} MB; "
          f"conflicts (not overwritten): {len(conflicts)}")
    if a.report:
        with open(a.report, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["status", "path", "bytes"])
            w.writerows([("held", p, s) for p, s in held] + [("conflict", p, s) for p, s in conflicts])
        print("report:", a.report)


if __name__ == "__main__":
    main()
