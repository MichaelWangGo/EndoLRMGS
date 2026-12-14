import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


DEFAULT_SAM_CONFIG = Path(__file__).resolve().parent / 'sam_3d_objects/checkpoints/hf/pipeline.yaml'


def input_frames(image_input):
    if image_input.is_file():
        return image_input.parent, [image_input]
    frames = sorted(image_input.rglob('*.png')) if image_input.is_dir() else []
    if not frames:
        raise ValueError(f'No input PNG frames found at {image_input}')
    return image_input, frames


def annotation_path(frame, relative_frame, mask_input):
    if mask_input is not None:
        return mask_input if mask_input.is_file() else mask_input / relative_frame.with_suffix('.png')
    parts = list(frame.parts)
    for index in range(len(parts) - 2, -1, -1):
        if parts[index] in {'images', 'left_finalpass'}:
            parts[index] = 'Annotations'
            return Path(*parts).with_suffix('.png')
    raise ValueError(f'Use --mask-input to specify the annotation for {frame}')


def load_masks(path, image_shape):
    with Image.open(path) as annotation:
        # OPjPO enumerates colors with OpenCV, which sorts them in BGR order.
        labels = np.asarray(annotation.convert('RGB'))[..., ::-1]
    if labels.shape[:2] != image_shape:
        raise ValueError(f'Annotation {path} has size {labels.shape[:2]}, expected {image_shape}')
    colors = np.unique(labels.reshape(-1, 3), axis=0)
    return [np.all(labels == color, axis=-1) for color in colors if np.any(color)]


def export_tool_mesh(result, destination):
    import torch
    import trimesh
    from pytorch3d.transforms import Transform3d
    from sam3d_objects.pipeline.inference_pipeline_pointmap import camera_to_pytorch3d_camera
    from sam3d_objects.utils.visualization import SceneVisualizer

    mesh = result['mesh'][0]
    if not len(mesh.vertices) or not len(mesh.faces):
        raise ValueError('SAM 3D Objects returned an empty mesh')

    vertices = mesh.vertices.float()
    # Apply the predicted pose in PyTorch3D camera coordinates, then convert
    # to the right/down/forward camera coordinates used by OPjPO projection.
    posed = SceneVisualizer.object_pointcloud(
        points_local=vertices.unsqueeze(0),
        quat_l2c=result['rotation'].float(),
        trans_l2c=result['translation'].float(),
        scale_l2c=result['scale'].float(),
    ).points_list()[0]
    camera = camera_to_pytorch3d_camera(device=vertices.device)
    world_to_pytorch3d = Transform3d(device=vertices.device).rotate(camera.rotation)
    posed = world_to_pytorch3d.inverse().transform_points(posed)
    colors = mesh.vertex_attrs[:, :3].float().clamp(0, 1)
    trimesh.Trimesh(
        vertices=posed.detach().cpu().numpy(),
        faces=mesh.faces.detach().cpu().numpy(),
        vertex_colors=(colors * 255).round().to(torch.uint8).cpu().numpy(),
        process=False,
    ).export(destination)


def reconstruct_tools(args):
    if not args.sam_config.is_file():
        raise FileNotFoundError(f'SAM checkpoint config not found: {args.sam_config}')
    root, frames = input_frames(args.image_input)
    if args.mask_input is not None:
        if not args.mask_input.exists():
            raise FileNotFoundError(f'Annotation input not found: {args.mask_input}')
        if args.mask_input.is_file() and len(frames) != 1:
            raise ValueError('An annotation file can only be used with a single input frame')

    import torch
    from sam_3d_objects.notebook.inference import Inference

    inference = Inference(str(args.sam_config.resolve()), compile=False)
    for frame in frames:
        with Image.open(frame) as source:
            image = np.asarray(source.convert('RGB'))
        relative_frame = frame.relative_to(root)
        masks = load_masks(annotation_path(frame, relative_frame, args.mask_input), image.shape[:2])
        mesh_dir = args.output_dir / 'meshes' / relative_frame.parent
        mesh_dir.mkdir(parents=True, exist_ok=True)
        destinations = set()
        with TemporaryDirectory(dir=mesh_dir) as scratch:
            for index, mask in enumerate(masks):
                suffix = f'_mask{index}' if len(masks) > 1 else ''
                destination = mesh_dir / f'{frame.stem}{suffix}.ply'
                with torch.no_grad():
                    result = inference(image, mask, seed=args.seed)
                    export_tool_mesh(result, Path(scratch) / destination.name)
                del result
                destinations.add(destination)

            for destination in destinations:
                (Path(scratch) / destination.name).replace(destination)
            previous = mesh_dir / f'{frame.stem}.ply'
            candidates = [previous] if previous.is_file() else []
            candidates.extend(
                other for other in mesh_dir.iterdir()
                if other.suffix == '.ply' and other.stem.startswith(f'{frame.stem}_mask')
                and other.stem[len(frame.stem) + len('_mask'):].isdigit()
            )
            for stale in set(candidates) - destinations:
                stale.unlink(missing_ok=True)
        logging.info('%s: exported %d tool meshes', relative_frame, len(masks))


def render_tissues(args):
    import mmcv
    import torch
    from torchvision.utils import save_image

    from FMGaussianSplatting.arguments import ModelHiddenParams, ModelParams, PipelineParams
    from FMGaussianSplatting.gaussian_renderer import render
    from FMGaussianSplatting.scene import GaussianModel, Scene

    config = mmcv.Config.fromfile(str(args.gaussian_config))
    parser = argparse.ArgumentParser()
    model_params = ModelParams(parser)
    pipeline_params = PipelineParams(parser)
    hidden_params = ModelHiddenParams(parser)
    params = parser.parse_args([])
    for _, section in config.items():
        if isinstance(section, dict):
            vars(params).update(section)
    if args.source_path is not None:
        params.source_path = str(args.source_path)
    if args.model_path is not None:
        params.model_path = str(args.model_path)
    dataset = model_params.extract(params)
    iteration = args.iteration if args.iteration is not None else getattr(params, 'iterations', -1)
    if iteration == 0 or iteration < -1:
        raise ValueError('Choose a positive checkpoint iteration or -1 for the latest')
    if iteration != -1:
        checkpoint = Path(dataset.model_path) / 'point_cloud' / f'iteration_{iteration}' / 'point_cloud.ply'
        if not checkpoint.is_file():
            raise FileNotFoundError(f'FMGaussianSplatting checkpoint not found: {checkpoint}')

    root, frames = input_frames(args.image_input)
    gaussians = GaussianModel(dataset.sh_degree, hidden_params.extract(params))
    scene = Scene(dataset, gaussians, load_iteration=iteration)
    cameras = {}
    for camera in scene.getVideoCameras():
        name = getattr(camera, 'source_image_name', None) or camera.image_name
        if name in cameras:
            raise ValueError(f'Duplicate FMGaussianSplatting camera for frame {name}')
        cameras[name] = camera
    missing = [frame.name for frame in frames if frame.stem not in cameras]
    if missing:
        raise ValueError(f'No FMGaussianSplatting camera for {len(missing)} input frames, including {missing[0]}')

    background = torch.full((3,), float(dataset.white_background), device='cuda')
    pipeline = pipeline_params.extract(params)
    with torch.no_grad():
        for frame in frames:
            relative = frame.relative_to(root)
            camera = cameras[frame.stem]
            output = render(camera, gaussians, pipeline, background, kernel_size=dataset.kernel_size)
            render_path = args.output_dir / 'rendered' / relative.with_name(f'{frame.stem}_endo_render.png')
            depth_path = args.output_dir / 'rendered_depth' / relative.with_name(f'{frame.stem}_endo_depth.png')
            render_path.parent.mkdir(parents=True, exist_ok=True)
            depth_path.parent.mkdir(parents=True, exist_ok=True)
            save_image(output['render'], render_path)
            depth = output['depth'].reshape(camera.image_height, camera.image_width)
            Image.fromarray(depth.clamp(0, 255).to(torch.uint8).cpu().numpy()).save(depth_path)
            logging.info('%s: exported tissue render and depth', relative)


def main():
    parser = argparse.ArgumentParser(description='Reconstruct endoscopic instruments and tissues')
    commands = parser.add_subparsers(dest='command', required=True)
    tools = commands.add_parser('tools', help='Reconstruct masked instruments with SAM 3D Objects')
    tissues = commands.add_parser('tissues', help='Render a trained FMGaussianSplatting scene')
    for command in (tools, tissues):
        command.add_argument('--image-input', type=Path, required=True, help='PNG frame or directory of frames')
        command.add_argument('--output-dir', type=Path, required=True)
    tools.add_argument('--mask-input', type=Path, help='Annotation PNG or directory, defaults to sibling Annotations')
    tools.add_argument('--sam-config', type=Path, default=DEFAULT_SAM_CONFIG, help='SAM checkpoint pipeline.yaml')
    tools.add_argument('--seed', type=int, default=42)
    tissues.add_argument('--gaussian-config', type=Path, required=True)
    tissues.add_argument('--source-path', type=Path, help='Override the dataset path in the Gaussian config')
    tissues.add_argument('--model-path', type=Path, help='Override the checkpoint directory in the Gaussian config')
    tissues.add_argument('--iteration', type=int, help='Checkpoint iteration, or -1 for the latest')
    tools.set_defaults(run=reconstruct_tools)
    tissues.set_defaults(run=render_tissues)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    try:
        args.run(args)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
