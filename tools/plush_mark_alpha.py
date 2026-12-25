"""plush_mark_alpha.py DIR [DIR...]: mark the see-through materials (source shader NesoberiCharaAlpha or
Particles/Alpha Blended) in existing plush.json files as kind "alpha" with their _TintColor, without re-extracting
(the same thing puchi_plush.extract now writes). Run it on unity/Import AND on the raw-weights backup that
plush_reclean.py reads, or a re-clean brings the old "body" kind back."""
import json, os, sys
import UnityPy

PUCHI = os.path.expanduser("~/.cache/repo-lovelive/puchiguru/sprawl3d")


def source_alpha(bundle):
    out = {}
    env = UnityPy.load(bundle)
    for o in env.objects:
        if o.type.name != "MeshRenderer":
            continue
        for p in o.read().m_Materials:
            m = p.read()
            try:
                sh = m.m_Shader.read().m_ParsedForm.m_Name
            except Exception:
                continue
            if "Alpha" in sh:
                cols = {k: [c.r, c.g, c.b, c.a] for k, c in m.m_SavedProperties.m_Colors}
                out[m.m_Name] = cols.get("_TintColor") or [0.5, 0.5, 0.5, 0.35]
    return out


cache = {}
for top in sys.argv[1:]:
    n = 0
    for key in sorted(os.listdir(top)):
        f = os.path.join(top, key, "plush.json")
        if not os.path.isfile(f):
            continue
        d = json.load(open(f))
        src = d.get("source")
        if src not in cache:
            cache[src] = source_alpha(os.path.join(PUCHI, src))
        changed = False
        for m in d["materials"]:
            tint = cache[src].get(m["name"])
            if tint is not None and (m.get("kind") != "alpha" or m.get("tint") != tint):
                m["kind"] = "alpha"; m["tint"] = tint; changed = True
        if changed:
            json.dump(d, open(f, "w"))
            n += 1
    print(top, "marked", n)
