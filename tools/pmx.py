"""PMX 2.0/2.1 model reader (MikuMikuDance), pure Python.

Only what the costume converter needs: vertices (position, normal, UV, bone
weights), faces, textures, materials and bones. Morphs, display frames, rigid
bodies and joints are not read.

Coordinates are MMD's: Y up, left-handed, the model faces -Z.
"""
from __future__ import annotations

import struct
from typing import List, Optional, Tuple


class PmxError(ValueError):
    pass


class Vertex:
    __slots__ = ("pos", "normal", "uv", "bones", "weights", "edge")

    def __init__(self, pos, normal, uv, bones, weights, edge=1.0):
        self.pos = pos              # (x, y, z)
        self.normal = normal
        self.uv = uv                # (u, v), v pointing down
        self.bones = bones          # bone indices (1-4)
        self.weights = weights      # weights (same length, sum 1)
        self.edge = edge            # outline width scale


class Material:
    __slots__ = ("name", "name_en", "diffuse", "flags", "texture", "index_count", "first_index", "edge_size")

    def __init__(self, name, name_en, diffuse, flags, texture, index_count, first_index, edge_size=1.0):
        self.name = name
        self.name_en = name_en
        self.diffuse = diffuse      # RGBA
        self.flags = flags          # bit 0: double sided
        self.texture = texture      # index into Model.textures or -1
        self.index_count = index_count
        self.first_index = first_index
        self.edge_size = edge_size  # outline width (drawn when flags & 0x10)


class Bone:
    __slots__ = ("name", "name_en", "pos", "parent", "flags", "tail", "tail_bone")

    def __init__(self, name, name_en, pos, parent, flags, tail, tail_bone):
        self.name = name
        self.name_en = name_en
        self.pos = pos              # rest position (model space)
        self.parent = parent        # index or -1
        self.flags = flags
        self.tail = tail            # tail offset (when tail_bone < 0)
        self.tail_bone = tail_bone  # bone the tail points at, or -1


class Morph:
    __slots__ = ("name", "name_en", "panel", "kind", "offsets")

    def __init__(self, name, name_en, panel, kind, offsets):
        self.name = name
        self.name_en = name_en
        self.panel = panel          # 1 eyebrow, 2 eye, 3 mouth, 4 other
        self.kind = kind            # 0 group, 1 vertex, 2 bone, 3 UV, 8 material, ...
        self.offsets = offsets      # vertex: [(vertex, (dx, dy, dz))]; group: [(morph, weight)]


class Model:
    def __init__(self):
        self.name = ""
        self.name_en = ""
        self.vertices: List[Vertex] = []
        self.indices: List[int] = []
        self.textures: List[str] = []
        self.materials: List[Material] = []
        self.bones: List[Bone] = []
        self.morphs: List[Morph] = []

    def bone_index(self, *names: str) -> int:
        for n in names:
            for i, b in enumerate(self.bones):
                if b.name == n or b.name_en == n:
                    return i
        return -1

    def texture_of(self, material: Material) -> Optional[str]:
        if 0 <= material.texture < len(self.textures):
            return self.textures[material.texture]
        return None


class _Reader:
    def __init__(self, data: bytes):
        self.d = data
        self.p = 0

    def take(self, fmt: str):
        v = struct.unpack_from(fmt, self.d, self.p)
        self.p += struct.calcsize(fmt)
        return v

    def i32(self) -> int:
        return self.take("<i")[0]

    def f(self, n: int):
        return self.take("<%df" % n)


_SIGNED = {1: "b", 2: "h", 4: "i"}
_UNSIGNED = {1: "B", 2: "H", 4: "i"}


def read(data: bytes) -> Model:
    r = _Reader(data)
    if data[:4] != b"PMX ":
        raise PmxError("not a PMX file")
    r.p = 4
    version = r.f(1)[0]
    if version < 2.0:
        raise PmxError("unsupported PMX version %s" % version)
    n_globals = r.take("<B")[0]
    g = list(r.take("<%dB" % n_globals))
    encoding, extra_uv, vsize, tsize, msize, bsize = g[0], g[1], g[2], g[3], g[4], g[5]
    enc = "utf-16-le" if encoding == 0 else "utf-8"

    def text() -> str:
        n = r.i32()
        s = data[r.p:r.p + n].decode(enc, "replace")
        r.p += n
        return s

    def idx(size: int, signed: bool = True) -> int:
        return r.take("<" + (_SIGNED if signed else _UNSIGNED)[size])[0]

    m = Model()
    m.name = text()
    m.name_en = text()
    text()
    text()

    for _ in range(r.i32()):
        x, y, z, nx, ny, nz, u, v = r.f(8)
        if extra_uv:
            r.p += 16 * extra_uv
        kind = r.take("<B")[0]
        if kind == 0:
            bones, weights = (idx(bsize),), (1.0,)
        elif kind == 1:
            b0, b1 = idx(bsize), idx(bsize)
            w = r.f(1)[0]
            bones, weights = (b0, b1), (w, 1.0 - w)
        elif kind in (2, 4):
            bones = tuple(idx(bsize) for _ in range(4))
            weights = r.f(4)
        elif kind == 3:
            b0, b1 = idx(bsize), idx(bsize)
            w = r.f(1)[0]
            r.p += 36                       # SDEF C, R0, R1: skinned as BDEF2
            bones, weights = (b0, b1), (w, 1.0 - w)
        else:
            raise PmxError("unknown weight type %d" % kind)
        edge = r.f(1)[0]
        m.vertices.append(Vertex((x, y, z), (nx, ny, nz), (u, v), bones, weights, edge))

    n = r.i32()
    fmt = "<%d%s" % (n, _UNSIGNED[vsize])
    m.indices = list(struct.unpack_from(fmt, data, r.p))
    r.p += struct.calcsize(fmt)

    for _ in range(r.i32()):
        m.textures.append(text().replace("\\", "/"))

    first = 0
    for _ in range(r.i32()):
        name, name_en = text(), text()
        diffuse = r.f(4)
        r.f(3 + 1 + 3)                      # specular, power, ambient
        flags = r.take("<B")[0]
        edge_size = r.f(4 + 1)[4]           # edge colour, size
        tex = idx(tsize)
        idx(tsize)                          # sphere texture
        r.take("<B")                        # sphere mode
        shared_toon = r.take("<B")[0]
        if shared_toon:
            r.take("<B")
        else:
            idx(tsize)
        text()                              # memo
        count = r.i32()
        m.materials.append(Material(name, name_en, diffuse, flags, tex, count, first, edge_size))
        first += count

    for _ in range(r.i32()):
        name, name_en = text(), text()
        pos = r.f(3)
        parent = idx(bsize)
        r.i32()                             # deform layer
        flags = r.take("<H")[0]
        if flags & 0x1:
            tail_bone, tail = idx(bsize), (0.0, 0.0, 0.0)
        else:
            tail_bone, tail = -1, r.f(3)
        if flags & 0x300:
            idx(bsize)
            r.f(1)
        if flags & 0x400:
            r.f(3)
        if flags & 0x800:
            r.f(6)
        if flags & 0x2000:
            r.i32()
        if flags & 0x20:
            idx(bsize)
            r.i32()
            r.f(1)
            for _ in range(r.i32()):
                idx(bsize)
                if r.take("<B")[0]:
                    r.f(6)
        m.bones.append(Bone(name, name_en, pos, parent, flags, tail, tail_bone))

    msz = g[6] if len(g) > 6 else 4
    for _ in range(r.i32()):
        name, name_en = text(), text()
        panel, kind = r.take("<BB")
        offsets = []
        for _ in range(r.i32()):
            if kind in (0, 9):              # group, flip
                offsets.append((idx(msz), r.f(1)[0]))
            elif kind == 1:                 # vertex
                offsets.append((idx(vsize, False), r.f(3)))
            elif kind == 2:                 # bone
                offsets.append((idx(bsize), r.f(7)))
            elif 3 <= kind <= 7:            # UV
                offsets.append((idx(vsize, False), r.f(4)))
            elif kind == 8:                 # material
                idx(msize)
                r.p += 1 + 4 * 28
            elif kind == 10:                # impulse
                idx(g[7] if len(g) > 7 else 4)
                r.p += 1 + 24
            else:
                raise PmxError("unknown morph type %d" % kind)
        m.morphs.append(Morph(name, name_en, panel, kind, offsets))
    return m


def read_file(path: str) -> Model:
    with open(path, "rb") as fh:
        return read(fh.read())
