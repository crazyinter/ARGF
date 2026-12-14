# -*- coding: utf-8 -*-
"""Verify in-text citation numbers match the reference list."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from argf.references import REFERENCES  # noqa: E402

md = (ROOT / "manuscript_working.md").read_text(encoding="utf-8")
body = md.split("## References")[0]

# expand ranges like [1,4,7] and [14,15,20,21]; skip math intervals such as [0,1]
cited = set()
for m in re.finditer(r"\[([0-9,\s\-]+)\]", body):
    grp = m.group(1)
    prefix = body[:m.start()].rstrip()
    if prefix.endswith("∈") or prefix.endswith("in"):
        continue
    nums = []
    for part in grp.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            nums.extend(range(int(a), int(b) + 1))
        elif part:
            nums.append(int(part))
    if 0 in nums:  # citation numbers start at 1, so this is a math interval
        continue
    cited.update(nums)

n_refs = len(REFERENCES)
expected = set(range(1, n_refs + 1))
missing = expected - cited
extra = cited - expected

print(f"references listed: {n_refs}")
print(f"distinct numbers cited in text: {len(cited)}")
if missing:
    print(f"[FAIL] listed but never cited: {sorted(missing)}")
if extra:
    print(f"[FAIL] cited but not in list: {sorted(extra)}")
if not missing and not extra:
    print("All citations and references match one-to-one.")
    sys.exit(0)
sys.exit(1)
