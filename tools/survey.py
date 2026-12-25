"""Convert every model of a group to a scratch dir and summarise differences. usage: survey.py GROUPDIR OUT"""
import glob, json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert
files = sorted(glob.glob(os.path.join(sys.argv[1], "*", "*", "*.pmx")))
print(len(files), "models")
shapes = collections.Counter(); subs = collections.Counter(); human = collections.Counter(); unk = collections.Counter(); jk = collections.Counter()
rows = []
for f in files:
    key = os.path.basename(os.path.dirname(f))
    try:
        info = convert.convert(f, os.path.join(sys.argv[2], key))
    except SystemExit as e:
        print("FAIL", key, e); continue
    shapes.update(info["shapes"]); human.update(info["human"]); unk.update(info["unknown_morphs"])
    subs[tuple((s["name"], s["outline"]) for s in info["submeshes"])] += 1
    jk.update(k for _, k in info["jiggle"])
    rows.append((key, info["vertices"], info["bones"], round(info["height"], 3), len(info["jiggle"]), info["stray_bones"][:3]))
n = len(rows)
print("shapes not in all:", {k: v for k, v in shapes.items() if v != n})
print("human not in all:", {k: v for k, v in human.items() if v != n})
print("unknown morphs:", dict(unk)); print("submesh layouts:", dict(subs)); print("jiggle kinds:", dict(jk))
print("verts max", max(r[1] for r in rows), "bones max", max(r[2] for r in rows), "height", min(r[3] for r in rows), max(r[3] for r in rows))
for r in rows:
    if r[5] or r[3] > 1.75 or r[3] < 1.4: print("  odd:", r)
