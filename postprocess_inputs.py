import argparse
from pathlib import Path
import re


def parse_inputs():
    parser = argparse.ArgumentParser(description='Run OPjPO on reconstructed instrument meshes')
    parser.add_argument('--mesh-dir', required=True, type=Path)
    parser.add_argument('--depth-dir', required=True, type=Path)
    parser.add_argument('--mask-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--raw-depth', action='store_true', help='Use input depth named <frame>.png')
    parser.add_argument('--legacy-lrm-coordinates', action='store_true', help='Apply the legacy camera transform to the input meshes')
    args = parser.parse_args()
    for folder in (args.mesh_dir, args.depth_dir, args.mask_dir):
        if not folder.is_dir():
            parser.error(f'Directory not found: {folder}')
    return args


def sequence_inputs(args):
    groups = {}
    for mesh in sorted(args.mesh_dir.rglob('*.ply')):
        name, separator, index = mesh.stem.rpartition('_mask')
        if separator and index.isdigit():
            frame = mesh.relative_to(args.mesh_dir).with_name(name)
            groups.setdefault(frame, {})[int(index)] = mesh
        else:
            frame = mesh.relative_to(args.mesh_dir).with_name(mesh.stem)
            groups.setdefault(frame, {}).setdefault(0, mesh)

    for frame, meshes in groups.items():
        if sorted(meshes) != list(range(len(meshes))):
            raise ValueError(f'Missing instrument mesh indices for {frame}')
        name = frame.name
        match = re.fullmatch(r'(?:frame[-_]|frame_data)?(\d+)(?:\.color)?', name)
        frame_num = match[1] if match else name
        depth_name = f'{name}.png' if args.raw_depth else f'{name}_endo_depth.png'
        depth = args.depth_dir / frame.with_name(depth_name)
        mask = args.mask_dir / frame.with_name(f'{name}.png')
        output = args.output_dir / frame.with_name(f'frame_{frame_num}_combined.ply')
        output.parent.mkdir(parents=True, exist_ok=True)
        yield frame_num, [str(meshes[i]) for i in range(len(meshes))], str(depth), str(mask), str(output)
