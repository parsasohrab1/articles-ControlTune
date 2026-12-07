import json, os, sys
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from controltune.pipeline import run_audit
out = os.path.join(ROOT, "outputs")
os.makedirs(out, exist_ok=True)
res = run_audit()
with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
print("wrote", os.path.join(out, "results.json"))
