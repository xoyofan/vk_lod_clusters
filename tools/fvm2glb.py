#!/usr/bin/env python3
"""Convert MixModelViewer .fvm scenes to glTF 2.0 binary (.glb) for vk_lod_clusters.

Two export modes:
  instanced  Keep FVM's unique geometries and export all instances with
             EXT_mesh_gpu_instancing (one node per geometry).
  merged     Bake instances into world space and merge them per spatial tile
             (FVM tile table, or Morton-retiled) into chunk meshes. Chunks are
             split by material (unless --single-material) and optionally capped
             at --max-chunk-tris triangles, mirroring the tiling scheme of
             MixModelViewer's fbx2fvm converter.

FVM geometry is int16-quantized positions + oct-encoded int8 normals, decoded
back to float32 so vk_lod_clusters' cgltf fast path is used.

Requires numpy.
"""
import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

INSTANCE_DTYPE = np.dtype({
    "names": ["q", "t", "scale", "geometry_id", "visible", "property_id", "tile_id"],
    "formats": [("<f4", (4,)), ("<f4", (3,)), "<f4", "<u4", "<u4", "<u4", "<u4"],
    "offsets": [0, 16, 28, 32, 36, 40, 44],
    "itemsize": 48,
})

GEOM_DTYPE = np.dtype({
    "names": ["name_offset", "name_length", "vertex_offset", "vertex_count",
              "index_offset", "index_count", "material_id", "pad1", "min", "extent"],
    "formats": ["<u4", "<u4", "<u4", "<u4", "<u4", "<u4", "<u4", "<u4",
                ("<f4", (3,)), ("<f4", (3,))],
    "offsets": [0, 4, 8, 12, 16, 20, 24, 28, 32, 44],
    "itemsize": 56,
})

TILE_DTYPE = np.dtype({
    "names": ["min", "max", "instance_offset", "instance_count"],
    "formats": [("<f4", (4,)), ("<f4", (4,)), "<u4", "<u4"],
    "offsets": [0, 16, 32, 36],
    "itemsize": 48,
})

MATERIAL_DTYPE = np.dtype({
    "names": ["base_color", "texture_id", "uv_set", "flags", "normal_texture_id",
              "uv_offset", "uv_scale"],
    "formats": [("<f4", (4,)), "<u4", "<u4", "<u4", "<u4", ("<f4", (2,)), ("<f4", (2,))],
    "offsets": [0, 16, 20, 24, 28, 32, 40],
    "itemsize": 48,
})

RANGE_DTYPE = np.dtype([("first", "<u4"), ("count", "<u4")])

GLB_MAGIC = b"glTF"
JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942
FLOAT = 5126
UINT = 5125
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963


class Fvm:
    def __init__(self, path: Path):
        t0 = time.time()
        with open(path, "rb") as f:
            header = f.read(64)
            (magic, version, flags, section_count, geom_count, inst_count,
             prop_count) = struct.unpack_from("<IHHIIII", header, 0)
            dir_offset = struct.unpack_from("<Q", header, 48)[0]
            f.seek(dir_offset)
            sections = {}
            for _ in range(section_count):
                kind, stride, offset, size, count = struct.unpack_from("<IIQQQ", f.read(32))
                sections[kind] = (stride, offset, size, count)

            def read(kind):
                if kind not in sections:
                    return None
                _, offset, size, count = sections[kind]
                f.seek(offset)
                return f.read(size)

            geom_raw = read(1)
            pos_raw = read(2)
            nrm_raw = read(3)
            idx_raw = read(4)
            inst_raw = read(5)
            tile_raw = read(10)
            mat_raw = read(20)
            str_raw = read(9)
            uv_range_raw = read(18)
            uv_raw = read(19)

        self.path = path
        self.flags = flags
        self.geoms = np.frombuffer(geom_raw, dtype=GEOM_DTYPE) if geom_raw else np.zeros(0, GEOM_DTYPE)
        self.positions = np.frombuffer(pos_raw, dtype="<i2").reshape(-1, 3) if pos_raw else np.zeros((0, 3), "<i2")
        self.normals = np.frombuffer(nrm_raw, dtype=np.int8).reshape(-1, 2) if nrm_raw else np.zeros((0, 2), np.int8)
        self.indices = np.frombuffer(idx_raw, dtype="<u4") if idx_raw else np.zeros(0, "<u4")
        self.instances = np.frombuffer(inst_raw, dtype=INSTANCE_DTYPE) if inst_raw else np.zeros(0, INSTANCE_DTYPE)
        self.tiles = np.frombuffer(tile_raw, dtype=TILE_DTYPE) if tile_raw else np.zeros(0, TILE_DTYPE)
        self.materials = np.frombuffer(mat_raw, dtype=MATERIAL_DTYPE) if mat_raw else np.zeros(0, MATERIAL_DTYPE)
        self.uv_ranges = np.frombuffer(uv_range_raw, dtype=RANGE_DTYPE) if uv_range_raw else None
        self.uvs = np.frombuffer(uv_raw, dtype="<f4").reshape(-1, 2) if uv_raw else None

        self.names = []
        if str_raw:
            for g in self.geoms:
                off, ln = int(g["name_offset"]), int(g["name_length"])
                if ln and off + ln <= len(str_raw):
                    self.names.append(str_raw[off:off + ln].decode("utf-8", "replace"))
                else:
                    self.names.append("")
        else:
            self.names = [""] * len(self.geoms)

        # Instance quaternions are used in world space and optionally rotated
        # from the FVM z-up convention to glTF's y-up convention.
        q = self.instances["q"].astype(np.float32)
        if len(q):
            # Normalize defensively; fbx2fvm already stores unit quaternions.
            ln = np.linalg.norm(q, axis=1, keepdims=True)
            q = q / np.maximum(ln, 1e-8)
        self.q = q
        self.t = self.instances["t"].astype(np.float32)
        self.scale = self.instances["scale"].astype(np.float32)
        self.gid = self.instances["geometry_id"].astype(np.int64)
        self.R = quat_to_mats(self.q)
        self._geom_cache = {}
        print(f"[fvm2glb] read {path.name}: geoms={len(self.geoms)} insts={len(self.instances)} "
              f"tiles={len(self.tiles)} materials={len(self.materials)} ({time.time()-t0:.2f}s)",
              file=sys.stderr)

    def apply_yup(self):
        """Rotate world-space instances from z-up to glTF y-up (x, z, -y)."""
        s = math.sqrt(0.5)
        # q' = q_rx * q with q_rx = (-s, 0, 0, s)
        x, y, z, w = self.q[:, 0], self.q[:, 1], self.q[:, 2], self.q[:, 3]
        self.q = np.stack([s * (x - w), s * (y + z), s * (z - y), s * (w + x)], axis=1).astype(np.float32)
        # t' = Rx(-90 deg) * t
        tx, ty, tz = self.t[:, 0], self.t[:, 1], self.t[:, 2]
        self.t = np.stack([tx, tz, -ty], axis=1).astype(np.float32)
        self.R = quat_to_mats(self.q)

    def decode_geometry(self, gid: int):
        cached = self._geom_cache.get(gid)
        if cached is not None:
            return cached
        g = self.geoms[gid]
        v0, vc = int(g["vertex_offset"]), int(g["vertex_count"])
        q = self.positions[v0:v0 + vc].astype(np.float32)
        pos = g["min"].astype(np.float32) + (q + 16384.0) * (g["extent"].astype(np.float32) / 16383.0)

        nq = self.normals[v0:v0 + vc].astype(np.float32) / 127.0
        x, y = nq[:, 0], nq[:, 1]
        z = 1.0 - np.abs(x) - np.abs(y)
        neg = z < 0.0
        vx = np.where(neg, (1.0 - np.abs(y)) * np.sign(x), x)
        vy = np.where(neg, (1.0 - np.abs(x)) * np.sign(y), y)
        nrm = np.stack([vx, vy, z], axis=1).astype(np.float32)
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.where(ln > 1e-8, nrm / np.maximum(ln, 1e-8), np.array([0.0, 0.0, 1.0], np.float32))

        i0, ic = int(g["index_offset"]), int(g["index_count"])
        idx = self.indices[i0:i0 + ic].astype(np.uint32)
        result = (pos.astype(np.float32), nrm.astype(np.float32), idx)
        self._geom_cache[gid] = result
        return result


def quat_to_mats(q: np.ndarray) -> np.ndarray:
    """(N,4) x,y,z,w -> (N,3,3) rotation matrices."""
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - z * w)
    R[:, 0, 2] = 2.0 * (x * z + y * w)
    R[:, 1, 0] = 2.0 * (x * y + z * w)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - x * w)
    R[:, 2, 0] = 2.0 * (x * z - y * w)
    R[:, 2, 1] = 2.0 * (y * z + x * w)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def build_materials(fvm: Fvm, double_sided: bool):
    mats = []
    if len(fvm.materials):
        for i, m in enumerate(fvm.materials):
            c = [float(v) for v in m["base_color"]]
            # glTF ignores alpha in OPAQUE mode; clamp fully transparent to opaque.
            alpha_mode = None
            if c[3] <= 0.001:
                c[3] = 1.0
            elif c[3] < 0.999:
                alpha_mode = "BLEND"
            mat = {
                "name": f"material_{i:03d}",
                "pbrMetallicRoughness": {
                    "baseColorFactor": c,
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.8,
                },
                "doubleSided": double_sided,
            }
            if alpha_mode:
                mat["alphaMode"] = alpha_mode
            mats.append(mat)
    else:
        mats.append({
            "name": "default",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.78, 0.78, 0.80, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.8,
            },
            "doubleSided": double_sided,
        })
    return mats


def geom_material(fvm: Fvm, gid: int, material_count: int, single_material: bool) -> int:
    if single_material or material_count <= 1:
        return 0
    return min(int(fvm.geoms[gid]["material_id"]), material_count - 1)


def make_accessor(buffer_view, byte_offset, component_type, count, type_, minmax=None):
    acc = {
        "bufferView": buffer_view,
        "byteOffset": int(byte_offset),
        "componentType": component_type,
        "count": int(count),
        "type": type_,
    }
    if minmax is not None:
        acc["min"] = [float(v) for v in minmax[0]]
        acc["max"] = [float(v) for v in minmax[1]]
    return acc


def write_glb(path: Path, doc: dict, parts: list, bin_len: int):
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
    pad = (4 - bin_len % 4) % 4
    bin_len_padded = bin_len + pad
    total = 12 + 8 + len(json_bytes) + 8 + bin_len_padded
    active = [p for p in parts if p is not None and len(p)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", GLB_MAGIC, 2, total))
        f.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        f.write(json_bytes)
        f.write(struct.pack("<I4s", bin_len_padded, b"BIN\0"))
        for p in active:
            f.write(memoryview(np.ascontiguousarray(p)).cast("B"))
        if pad:
            f.write(b"\0" * pad)
    return total


def finish_gltf(fvm: Fvm, materials, meshes, nodes, accessors, buffer_views,
                pos_arr, nrm_arr, idx_arr, extra_arrays, out_path: Path, extensions=None):
    """Assemble the single-buffer GLB and write it.

    extra_arrays: list of optional arrays appended after indices for extra
    buffer views already referenced by accessors/buffer views.
    """
    parts = [pos_arr, nrm_arr, idx_arr] + extra_arrays
    bin_len = sum(int(p.nbytes) for p in parts if p is not None)
    doc = {
        "asset": {"version": "2.0", "generator": "fvm2glb.py"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": bin_len}],
    }
    if extensions:
        doc["extensionsUsed"] = extensions
    total = write_glb(out_path, doc, parts, bin_len)
    return total


def export_instanced(fvm: Fvm, out_path: Path, args):
    material_count = max(1, len(fvm.materials))
    materials = build_materials(fvm, args.double_sided)
    if args.yup and len(fvm.instances):
        fvm.apply_yup()

    inst_count = len(fvm.instances)
    if inst_count == 0:
        raise RuntimeError("FVM has no instances")
    order = np.argsort(fvm.gid, kind="stable")
    sorted_gid = fvm.gid[order]
    unique_gids, starts = np.unique(sorted_gid, return_index=True)
    ends = np.append(starts[1:], len(order))

    accessors = []
    meshes = []
    nodes = []
    pos_parts, nrm_parts, idx_parts = [], [], []
    tr_parts, rot_parts, sc_parts = [], [], []
    vertex_total = 0
    index_total = 0
    inst_total = 0
    total_tris = 0

    for gid, s, e in zip(unique_gids, starts, ends):
        gid = int(gid)
        if gid >= len(fvm.geoms):
            continue
        inst_ids = order[s:e]
        pos, nrm, idx = fvm.decode_geometry(gid)
        nv = len(pos)
        if nv == 0 or len(idx) == 0:
            continue
        vbase = vertex_total
        ibase = index_total
        pos_parts.append(pos)
        nrm_parts.append(nrm)
        # glTF indices are local to the primitive (accessor count = nv), the
        # slice into the shared buffers is described by accessor byteOffset.
        idx_parts.append(idx)
        vertex_total += nv
        index_total += len(idx)
        total_tris += len(idx) // 3

        i0 = len(accessors)
        pmin, pmax = pos.min(axis=0), pos.max(axis=0)
        accessors.append(make_accessor(0, vbase * 12, FLOAT, nv, "VEC3", (pmin, pmax)))
        accessors.append(make_accessor(1, vbase * 12, FLOAT, nv, "VEC3"))
        accessors.append(make_accessor(2, ibase * 4, UINT, len(idx), "SCALAR"))
        mesh_idx = len(meshes)
        mat_id = geom_material(fvm, gid, material_count, args.single_material)
        meshes.append({
            "name": fvm.names[gid] or f"geom_{gid}",
            "primitives": [{
                "attributes": {"POSITION": i0, "NORMAL": i0 + 1},
                "indices": i0 + 2,
                "material": mat_id,
            }],
        })

        # Instancing transforms, laid out contiguously per geometry.
        tbase = inst_total
        tr = fvm.t[inst_ids].astype(np.float32)
        ro = fvm.q[inst_ids].astype(np.float32)
        sc = fvm.scale[inst_ids].astype(np.float32)
        tr_parts.append(tr)
        rot_parts.append(ro)
        sc_parts.append(np.repeat(sc[:, None], 3, axis=1).astype(np.float32))
        inst_total += len(inst_ids)
        ta = len(accessors)
        accessors.append(make_accessor(3, tbase * 12, FLOAT, len(inst_ids), "VEC3"))
        accessors.append(make_accessor(4, tbase * 16, FLOAT, len(inst_ids), "VEC4"))
        accessors.append(make_accessor(5, tbase * 12, FLOAT, len(inst_ids), "VEC3"))
        nodes.append({
            "name": fvm.names[gid] or f"geom_{gid}",
            "mesh": mesh_idx,
            "extensions": {
                "EXT_mesh_gpu_instancing": {
                    "attributes": {"TRANSLATION": ta, "ROTATION": ta + 1, "SCALE": ta + 2}
                }
            },
        })

    pos_arr = np.concatenate(pos_parts).astype(np.float32, copy=False)
    nrm_arr = np.concatenate(nrm_parts).astype(np.float32, copy=False)
    idx_arr = np.concatenate(idx_parts).astype(np.uint32, copy=False)
    tr_arr = np.concatenate(tr_parts).astype(np.float32, copy=False)
    rot_arr = np.concatenate(rot_parts).astype(np.float32, copy=False)
    sc_arr = np.concatenate(sc_parts).astype(np.float32, copy=False)

    pos_bytes, nrm_bytes, idx_bytes = pos_arr.nbytes, nrm_arr.nbytes, idx_arr.nbytes
    off = 0
    buffer_views = [
        {"buffer": 0, "byteOffset": off, "byteLength": pos_bytes, "target": ARRAY_BUFFER, "byteStride": 12},
    ]
    off += pos_bytes
    buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": nrm_bytes, "target": ARRAY_BUFFER, "byteStride": 12})
    off += nrm_bytes
    buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": idx_bytes, "target": ELEMENT_ARRAY_BUFFER})
    off += idx_bytes
    for arr, stride in ((tr_arr, 12), (rot_arr, 16), (sc_arr, 12)):
        buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes,
                             "target": ARRAY_BUFFER, "byteStride": stride})
        off += arr.nbytes

    total = finish_gltf(fvm, materials, meshes, nodes, accessors, buffer_views,
                        pos_arr, nrm_arr, idx_arr, [tr_arr, rot_arr, sc_arr],
                        out_path, extensions=["EXT_mesh_gpu_instancing"])
    print(f"[fvm2glb] instanced: meshes={len(meshes)} nodes={len(nodes)} instances={inst_total} "
          f"tris={total_tris} verts={vertex_total} -> {out_path} ({total/1048576:.1f} MB)")


def morton_retile(fvm: Fvm, instances_per_chunk: int):
    """Spatial Morton retile combed from MixModelViewer's converter_tile scheme."""
    n = len(fvm.instances)
    gid = np.clip(fvm.gid, 0, max(0, len(fvm.geoms) - 1))
    local_center = (fvm.geoms["min"].astype(np.float32) + fvm.geoms["extent"].astype(np.float32) * 0.5)[gid]
    center = np.einsum("nij,nj->ni", fvm.R, local_center * fvm.scale[:, None]) + fvm.t
    mn = center.min(axis=0)
    mx = center.max(axis=0)
    ext = np.maximum(mx - mn, 1e-6)
    cells = np.clip(((center - mn) / ext * 1024.0).astype(np.int64), 0, 1023).astype(np.uint64)
    codes = np.zeros(n, dtype=np.uint64)
    for b in range(10):
        codes |= ((cells[:, 0] >> b) & 1) << np.uint64(3 * b)
        codes |= ((cells[:, 1] >> b) & 1) << np.uint64(3 * b + 1)
        codes |= ((cells[:, 2] >> b) & 1) << np.uint64(3 * b + 2)
    order = np.argsort(codes, kind="stable")
    step = max(1, instances_per_chunk)
    return [(int(i), int(min(step, n - i))) for i in range(0, n, step)], order


def export_merged(fvm: Fvm, out_path: Path, args):
    material_count = max(1, len(fvm.materials))
    materials = build_materials(fvm, args.double_sided)
    if args.yup and len(fvm.instances):
        fvm.apply_yup()

    if args.retile or len(fvm.tiles) == 0:
        ranges, order = morton_retile(fvm, args.instances_per_chunk)
        # remap instance arrays to sorted order
        fvm.t = fvm.t[order]
        fvm.q = fvm.q[order]
        fvm.R = fvm.R[order]
        fvm.scale = fvm.scale[order]
        fvm.gid = fvm.gid[order]
    else:
        ranges = [(int(t["instance_offset"]), int(t["instance_count"])) for t in fvm.tiles]

    max_chunk_tris = int(args.max_chunk_tris)
    chunks = []  # (tile_idx, material, np.ndarray of instance indices)
    for tile_idx, (off, cnt) in enumerate(ranges):
        if cnt <= 0:
            continue
        inst = np.arange(off, off + cnt, dtype=np.int64)
        gids = fvm.gid[inst]
        mats = fvm.geoms["material_id"][gids] if not args.single_material else np.zeros_like(gids)
        mats = np.clip(mats, 0, material_count - 1)
        mat_order = np.argsort(mats, kind="stable")
        inst = inst[mat_order]
        mats = mats[mat_order]
        s = 0
        while s < len(inst):
            e = s + 1
            while e < len(inst) and mats[e] == mats[s]:
                e += 1
            mat = int(mats[s])
            group = inst[s:e]
            if max_chunk_tris <= 0:
                chunks.append((tile_idx, mat, group))
            else:
                tris = (fvm.geoms["index_count"][fvm.gid[group]] // 3).astype(np.int64)
                cur = []
                cur_tris = 0
                for item, t in zip(group, tris):
                    if cur and cur_tris + int(t) > max_chunk_tris:
                        chunks.append((tile_idx, mat, np.asarray(cur, dtype=np.int64)))
                        cur = []
                        cur_tris = 0
                    cur.append(int(item))
                    cur_tris += int(t)
                if cur:
                    chunks.append((tile_idx, mat, np.asarray(cur, dtype=np.int64)))
            s = e

    print(f"[fvm2glb] merging {len(fvm.instances)} instances over {len(ranges)} tiles -> {len(chunks)} chunks...",
          file=sys.stderr)

    # Pre-size every chunk so the three shared output arrays can be allocated
    # once (the full S1_Combined merge is ~112M vertices / ~3.2 GB of binary).
    chunk_sizes = []
    vertex_total = 0
    index_total = 0
    for tile_idx, mat, inst_ids in chunks:
        nv = 0
        ni = 0
        for ii in inst_ids:
            gid = int(fvm.gid[ii])
            if gid >= len(fvm.geoms):
                continue
            g = fvm.geoms[gid]
            nv += int(g["vertex_count"])
            ni += int(g["index_count"])
        chunk_sizes.append((nv, ni))
        vertex_total += nv
        index_total += ni
    print(f"[fvm2glb] merged output: {vertex_total} verts, {index_total // 3} tris "
          f"({(vertex_total * 24 + index_total * 4) / 1048576:.1f} MB binary)", file=sys.stderr)
    pos_all = np.empty((vertex_total, 3), dtype=np.float32)
    nrm_all = np.empty((vertex_total, 3), dtype=np.float32)
    idx_all = np.empty(index_total, dtype=np.uint32)

    accessors = []
    meshes = []
    nodes = []
    vcur = 0
    icur = 0
    total_tris = 0
    for chunk_id, ((tile_idx, mat, inst_ids), (nv_chunk, ni_chunk)) in enumerate(zip(chunks, chunk_sizes)):
        if nv_chunk == 0 or ni_chunk == 0:
            continue
        vbase = vcur
        ibase = icur
        vbase_local = 0
        ichunk = icur
        for ii in inst_ids:
            gid = int(fvm.gid[ii])
            if gid >= len(fvm.geoms):
                continue
            pos, nrm, idx = fvm.decode_geometry(gid)
            nv = len(pos)
            if nv == 0 or len(idx) == 0:
                continue
            sc = float(fvm.scale[ii])
            R = fvm.R[ii]
            t = fvm.t[ii]
            wp = (pos @ R.T) * sc + t
            wn = nrm @ R.T
            ln = np.linalg.norm(wn, axis=1, keepdims=True)
            wn = wn / np.maximum(ln, 1e-8)
            pos_all[vcur:vcur + nv] = wp
            nrm_all[vcur:vcur + nv] = wn
            nidx = len(idx)
            if sc < 0.0:
                tri = idx.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
                idx_all[ichunk:ichunk + nidx] = tri + np.uint32(vbase_local)
            else:
                idx_all[ichunk:ichunk + nidx] = idx + np.uint32(vbase_local)
            vcur += nv
            ichunk += nidx
            vbase_local += nv
        icur = ichunk
        total_tris += ni_chunk // 3

        i0 = len(accessors)
        pmin = pos_all[vbase:vbase + nv_chunk].min(axis=0)
        pmax = pos_all[vbase:vbase + nv_chunk].max(axis=0)
        accessors.append(make_accessor(0, vbase * 12, FLOAT, nv_chunk, "VEC3", (pmin, pmax)))
        accessors.append(make_accessor(1, vbase * 12, FLOAT, nv_chunk, "VEC3"))
        accessors.append(make_accessor(2, ibase * 4, UINT, ni_chunk, "SCALAR"))
        mesh_idx = len(meshes)
        name = f"chunk_{chunk_id:05d}_t{tile_idx:04d}_m{mat:03d}"
        meshes.append({
            "name": name,
            "primitives": [{
                "attributes": {"POSITION": i0, "NORMAL": i0 + 1},
                "indices": i0 + 2,
                "material": mat,
            }],
        })
        nodes.append({"name": name, "mesh": mesh_idx})

    pos_bytes, nrm_bytes, idx_bytes = pos_all.nbytes, nrm_all.nbytes, idx_all.nbytes
    buffer_views = [
        {"buffer": 0, "byteOffset": 0, "byteLength": pos_bytes, "target": ARRAY_BUFFER, "byteStride": 12},
        {"buffer": 0, "byteOffset": pos_bytes, "byteLength": nrm_bytes, "target": ARRAY_BUFFER, "byteStride": 12},
        {"buffer": 0, "byteOffset": pos_bytes + nrm_bytes, "byteLength": idx_bytes, "target": ELEMENT_ARRAY_BUFFER},
    ]
    total = finish_gltf(fvm, materials, meshes, nodes, accessors, buffer_views,
                        pos_all, nrm_all, idx_all, [], out_path)
    print(f"[fvm2glb] merged: meshes={len(meshes)} nodes={len(nodes)} tris={total_tris} verts={vertex_total} "
          f"materials={len(materials)} -> {out_path} ({total/1048576:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="input .fvm")
    parser.add_argument("output", type=Path, help="output .glb")
    parser.add_argument("--mode", choices=["instanced", "merged"], default="instanced")
    parser.add_argument("--single-material", action="store_true",
                        help="merged: ignore per-geometry materials, put everything into material 0")
    parser.add_argument("--max-chunk-tris", type=int, default=0,
                        help="merged: split (tile, material) groups above this triangle count (0 = off)")
    parser.add_argument("--retile", action="store_true",
                        help="merged: ignore FVM tile table and rebuild Morton spatial tiles")
    parser.add_argument("--instances-per-chunk", type=int, default=1024,
                        help="merged --retile: instances per spatial tile (default 1024)")
    parser.add_argument("--no-yup", dest="yup", action="store_false",
                        help="keep FVM's z-up world instead of rotating to glTF y-up")
    parser.add_argument("--single-sided", dest="double_sided", action="store_false",
                        help="export materials with doubleSided=false")
    args = parser.parse_args()

    fvm = Fvm(args.input)
    if args.mode == "instanced":
        export_instanced(fvm, args.output, args)
    else:
        export_merged(fvm, args.output, args)


if __name__ == "__main__":
    main()
