"""Exit 0 iff the packaged kernel's CFG uses the given ranker:  python scripts/check_kernel_cfg.py physics"""

import json
import re
import sys

nb = json.load(open("build/kaggle_kernel/inference.ipynb"))
src = "".join("".join(c["source"]) for c in nb["cells"])
m = re.search(r"CFG = json\.loads\('(.*?)'\)", src)
cfg = json.loads(m.group(1)) if m else {}
print("kernel cfg:", cfg)
sys.exit(0 if cfg.get("ranker") == sys.argv[1] else 1)
