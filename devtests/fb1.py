"""これまでの評価（暗号化）から点数部分だけを出す（似てる/似てない・気になった所・印の秒数）"""
import os, sys, json, glob
sys.path.insert(0, "engine")
import run_jobs
for p in sorted(glob.glob("profiles/*/fb-*.bin")) + sorted(glob.glob("jobs/*/feedback.bin")):
    try:
        raw = run_jobs._read_enc(p)
        fb = json.loads(raw) if isinstance(raw, (bytes, str)) else raw
        j = fb.get("judges") or {}
        print(p, "rating", fb.get("rating"), "tags", fb.get("tags"), "marks", fb.get("marks"), "sf", j.get("sf_k"), "size", j.get("size"))
    except Exception as e:
        print(p, "error", e)
