"""Summarize a Coxgraph demo run: map-fusion messages in the launch log and the saved meshes."""
import glob
import io
import os
import re
import sys


def ply_counts(path):
    verts = faces = 0
    with open(path, 'rb') as fh:
        for raw in fh:
            line = raw.decode('ascii', 'replace').strip()
            if line.startswith('element vertex'):
                verts = int(line.split()[-1])
            elif line.startswith('element face'):
                faces = int(line.split()[-1])
            elif line == 'end_header':
                break
    return verts, faces


def main(out, log):
    with io.open(log, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    fusion = re.findall(r'Received map fusion msg from client (\d+) at (\S+) to client (\d+)', text)
    print('[demo] map-fusion messages received by server: %d' % len(fusion))
    for line in fusion[:5]:
        print('[demo]   client %s @ %s -> client %s' % line)
    for line in re.findall(r'.*(?:Optimization finished|Global mesh generated|Trajectory saved).*', text)[-4:]:
        print('[demo] log: ' + line.strip()[:200])
    meshes = {}
    for path in sorted(glob.glob(os.path.join(out, '*'))):
        name = os.path.basename(path)
        if name.endswith('.ply'):
            meshes[name] = ply_counts(path)
            print('[demo] %s: %d vertices, %d faces' % ((name,) + meshes[name]))
        elif not name.endswith('.log'):
            print('[demo] output file: %s (%d bytes)' % (name, os.path.getsize(path)))
    glob_mesh = meshes.get('global_mesh_voxblox.ply') or meshes.get('global_mesh_o3d_client.ply') or (0, 0)
    ok = len(fusion) > 0 and glob_mesh[0] > 0
    print('[demo] RESULT: %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2]))
