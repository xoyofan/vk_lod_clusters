#!/usr/bin/env python3
"""Generate a minimal ASCII FBX with N genuinely distinct small meshes + N instances.

Adapted from MixModelViewer's tools/gen_test_fbx.py. Unlike its --geometries
mode (which only cycles 8 cube sizes and therefore collapses under content
dedup), every Geometry here has its own vertex coordinates, so
`fbx2fvm -> fvm2glb` yields N unique geometries / N instances and exercises
the many-non-reused-geometries workload in vk_lod_clusters.

Usage:
  python gen_unique_fbx.py out.fbx --count 100000
  F:\\MixModelViewer\\bin\\fbx2fvm.exe out.fbx out.fvm --threads 12
  python tools/fvm2glb.py out.fvm instanced.glb --mode instanced
  python tools/fvm2glb.py out.fvm merged.glb   --mode merged
"""
import argparse
import math
from pathlib import Path

CUBE_VERTS = [
    -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1,
    -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1,
]
# Outward-wound quads; last index of each polygon is ~i = -i-1.
CUBE_FACES = [0, 3, 2, -2, 4, 5, 6, -8, 0, 1, 5, -5,
              3, 7, 6, -3, 0, 4, 7, -4, 1, 2, 6, -6]


def fmt_array(values, per_line=12):
    return ",\n".join(
        ",".join(f"{v:.6g}" for v in values[i:i + per_line])
        for i in range(0, len(values), per_line)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=100000)
    parser.add_argument("--spacing", type=float, default=3.0)
    args = parser.parse_args()
    count = max(1, args.count)
    grid = int(math.ceil(count ** (1.0 / 3.0)))

    with open(args.output, "w", encoding="ascii", newline="\n") as f:
        f.write("; FBX 7.3.0 project file\n")
        f.write("FBXHeaderExtension:  {\n\tFBXHeaderVersion: 1003\n\tFBXVersion: 7300\n")
        f.write('\tCreator: "vk_lod_clusters unique-geometry generator"\n}\n')
        f.write("GlobalSettings:  {\n\tVersion: 1000\n")
        f.write('\tProperties70:  {\n\t\tP: "UpAxis", "int", "Integer", "",1\n\t}\n}\n')
        f.write("Definitions:  {\n\tCount: %d\n" % (count + 1))
        f.write('\tObjectType: "Geometry" {\n\t\tCount: %d\n\t}\n' % count)
        f.write('\tObjectType: "Model" {\n\t\tCount: %d\n\t}\n}\n' % count)

        f.write("Objects:  {\n")
        model_id_base = count + 1
        for g in range(count):
            # Strictly distinct vertex coordinates per geometry (at the 6
            # significant digits written below), roughly unit-sized boxes.
            s = 0.5 + (g + 1) * 1e-5
            verts = [v * s for v in CUBE_VERTS]
            f.write('\tGeometry: %d, "Geometry::Unique_%06d", "Mesh" {\n' % (g + 1, g))
            f.write("\t\tVertices: *24 {\n\t\t\ta: %s\n\t\t}\n" % fmt_array(verts))
            f.write("\t\tPolygonVertexIndex: *24 {\n\t\t\ta: %s\n\t\t}\n" % fmt_array(CUBE_FACES))
            f.write("\t}\n")
        for i in range(count):
            x = (i % grid) * args.spacing
            y = ((i // grid) % grid) * args.spacing
            z = (i // (grid * grid)) * args.spacing
            f.write('\tModel: %d, "Model::Unique_%06d", "Mesh" {\n' % (model_id_base + i, i))
            f.write("\t\tVersion: 232\n")
            f.write("\t\tProperties70:  {\n")
            f.write('\t\t\tP: "Lcl Translation", "Lcl Translation", "", "A",%g,%g,%g\n'
                    % (x, y, z))
            f.write("\t\t}\n\t}\n")
        f.write("}\n")
        f.write("Connections:  {\n")
        for i in range(count):
            model_id = model_id_base + i
            f.write('\tC: "OO",%d,0\n' % model_id)
            f.write('\tC: "OO",%d,%d\n' % (i + 1, model_id))
        f.write("}\n")

    print(f"Generated {args.output} with {count} unique geometries / {count} instances "
          f"({args.output.stat().st_size / 1048576:.1f} MB)")


if __name__ == "__main__":
    main()
