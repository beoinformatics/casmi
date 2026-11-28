"""Recompress stored (uncompressed) .npz files in place, streaming member by member (low RAM).

np.load reads deflated members unchanged; only mmap would break, and these caches are read whole.
Each file goes to <f>.tmp, its member CRCs are checked against the original, then it replaces it.

    python scripts/npz_recompress.py artifacts/fragevents_full/cache/rows.npz ...
"""

import os
import sys
import zipfile

for f in sys.argv[1:]:
    src = zipfile.ZipFile(f)
    if all(i.compress_type != zipfile.ZIP_STORED for i in src.infolist()):
        print(f"{f}: already compressed", flush=True)
        continue
    tmp = f + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as out:
        for i in src.infolist():
            with src.open(i) as r, out.open(i.filename, "w", force_zip64=True) as w:
                while b := r.read(1 << 24):
                    w.write(b)
    new = {i.filename: (i.CRC, i.file_size) for i in zipfile.ZipFile(tmp).infolist()}
    old = {i.filename: (i.CRC, i.file_size) for i in src.infolist()}
    if new != old:
        os.remove(tmp)
        sys.exit(f"{f}: CRC mismatch, original kept")
    a, b = os.path.getsize(f), os.path.getsize(tmp)
    os.replace(tmp, f)
    print(f"{f}: {a / 1e9:.2f} -> {b / 1e9:.2f} GB", flush=True)
