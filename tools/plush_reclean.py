"""plush_reclean.py SRC_DIR OUT_DIR [--verbose] [KEY...]: run puchi_plush.clean_rig on the plush.json files of SRC_DIR
(the weights as rig()/transfer_rig() made them, e.g. ~/.cache/repo-lovelive/plush-json-backup-20261222) and write
OUT_DIR/<Key>/plush.json. OUT_DIR may be unity/Import (then only plush.json is replaced)."""
import json, os, sys
sys.path.insert(0, os.path.expanduser("~/Games/REPO-LoveLive-Semibots/tools"))
from puchi_plush import clean_rig

src, out = sys.argv[1], sys.argv[2]
verbose = "--verbose" in sys.argv
keys = [a for a in sys.argv[3:] if not a.startswith("--")] or sorted(os.listdir(src))
n = 0
for key in keys:
    f = os.path.join(src, key, "plush.json")
    if not os.path.isfile(f):
        continue
    d = json.load(open(f))
    ch = clean_rig(d)
    if verbose and ch:
        print(key)
        for c in ch:
            print("   " + c)
    os.makedirs(os.path.join(out, key), exist_ok=True)
    json.dump(d, open(os.path.join(out, key, "plush.json"), "w"))
    n += 1
print("cleaned", n)
