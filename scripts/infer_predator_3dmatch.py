"""Segment official PREDATOR 3DMatch .pth fragments using Mask3D ScanNet200."""

import argparse
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys
import time

GPU_1 = "GPU-cd0d96fc-9db9-b42f-549e-e939b4327f13"
GPU_0 = "GPU-dba023f7-534e-e77c-aeb3-a4bb9dd10b1f"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", GPU_1)
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import MinkowskiEngine as ME
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw
from plyfile import PlyData, PlyElement
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from datasets.scannet200.scannet200_constants import VALID_CLASS_IDS_200
from datasets.semseg import SemanticSegmentationDataset
from trainer.trainer import InstanceSegmentation
import infer_scannet_subset as export_tools


class InferenceLabelMetadata:
    dataset_name = "scannet200"
    label_offset = 2

    def __init__(self):
        self.data = [{}]
        self.label_info = {int(label): {} for label in VALID_CLASS_IDS_200}

    _remap_model_output = SemanticSegmentationDataset._remap_model_output


def load_fragment(path):
    payload = torch.load(str(path), map_location="cpu")
    if isinstance(payload, torch.Tensor):
        payload = payload.detach().cpu().numpy()
    points = np.asarray(payload)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"{path}: expected a nonempty PREDATOR N x 3 array")
    if not np.issubdtype(points.dtype, np.number) or not np.isfinite(points).all():
        raise ValueError(f"{path}: XYZ coordinates must be finite numeric values")
    return points.astype(np.float64 if points.dtype.itemsize > 4 else np.float32, copy=False)


def estimate_upright(points, option):
    directions = {
        "x": (1., 0., 0.), "-x": (-1., 0., 0.),
        "y": (0., 1., 0.), "-y": (0., -1., 0.),
        "z": (0., 0., 1.), "-z": (0., 0., -1.),
    }
    source_up = np.asarray(directions["-y" if option == "auto" else option])
    method = "camera_negative_y" if option == "auto" else "specified_axis"
    support = 0
    if option == "auto":
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
        remaining = cloud.voxel_down_sample(0.05)
        reference = source_up.copy()
        for _ in range(4):
            if len(remaining.points) < 60:
                break
            plane, inliers = remaining.segment_plane(
                distance_threshold=0.04, ransac_n=3, num_iterations=600,
            )
            normal = np.asarray(plane[:3], dtype=float)
            normal /= np.linalg.norm(normal)
            alignment = float(normal @ reference)
            if abs(alignment) >= np.sqrt(0.5) and len(inliers) > support:
                source_up = normal if alignment >= 0 else -normal
                support = len(inliers)
                method = "dominant_plane_near_camera_negative_y"
            remaining = remaining.select_by_index(inliers, invert=True)
    target = np.array([0., 0., 1.])
    cross = np.cross(source_up, target)
    cosine = float(source_up @ target)
    sine_squared = float(cross @ cross)
    if sine_squared < 1e-12:
        rotation = np.eye(3) if cosine > 0 else np.diag([1., -1., -1.])
    else:
        x, y, z = cross
        skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        rotation = np.eye(3) + skew + skew @ skew * ((1 - cosine) / sine_squared)
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7) or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError("Invalid upright rotation")
    return rotation, {"method": method, "source_up": source_up.tolist(), "plane_support": support}


def prepare_inputs(path, points, alias):
    folder = PROJECT / "data/processed/predator_mask3d" / alias
    folder.mkdir(parents=True, exist_ok=True)
    precision = "<f8" if points.dtype.itemsize > 4 else "<f4"
    vertices = np.empty(len(points), dtype=[
        ("x", precision), ("y", precision), ("z", precision),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("alpha", "u1"),
        ("source_index", "<u4"),
    ])
    for column, name in enumerate(("x", "y", "z")):
        vertices[name] = points[:, column]
    for name in ("red", "green", "blue"):
        vertices[name] = 128
    vertices["alpha"] = 255
    vertices["source_index"] = np.arange(len(points), dtype=np.uint32)
    raw_path = folder / "input.ply"
    PlyData(
        [PlyElement.describe(vertices, "vertex")], text=False, byte_order="<",
        comments=["PREDATOR original XYZ coordinates and source point indices.", "Constant gray is a placeholder for absent RGB."],
    ).write(raw_path)
    cached = np.column_stack([
        points, np.full((len(points), 3), 128),
        np.zeros((len(points), 3)), np.arange(len(points)),
    ])
    array_path = folder / "input.npy"
    np.save(array_path, cached)
    return {"raw_filepath": str(raw_path), "filepath": str(array_path), "source_pth": str(path)}


def infer_fragment(engine, collate, path, alias, args, digest, seed):
    points = load_fragment(path)
    source_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    configuration = {
        "checkpoint_sha256": digest, "source_sha256": source_digest,
        "up_axis": args.up_axis, "score_threshold": args.score_threshold,
        "minimum_points": args.minimum_points, "rgb_placeholder": [128, 128, 128],
        "voxel_size_m": 0.02, "pointwise_masks": True,
    }
    folder = args.output / alias
    marker = folder / "instances.json"
    required = [folder / f"{alias}_instances.ply", folder / "predictions.npz", folder / "preview.png"]
    if marker.is_file():
        old = json.loads(marker.read_text())
        if old.get("predator_adapter", {}).get("configuration") != configuration:
            raise ValueError(f"{alias}: existing results have different input or inference settings")
        if all(path.is_file() for path in required):
            print("PREDATOR_ALREADY_COMPLETE", alias, flush=True)
            return old["summary"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rotation, upright = estimate_upright(points, args.up_axis)
    center = points.mean(0)
    model_points = ((points - center) @ rotation.T).astype(np.float32)
    record = prepare_inputs(path, points, alias)
    mean, std = inspect.signature(SemanticSegmentationDataset).parameters["color_mean_std"].default
    colors = np.full((len(points), 3), 128, dtype=np.uint8)
    normalized = (colors.astype(np.float32) / 255 - np.asarray(mean)) / np.asarray(std)
    features = np.column_stack([normalized.astype(np.float32), model_points])
    sample = (
        model_points, features, np.arange(len(points), dtype=np.int32)[:, None],
        alias, colors, np.zeros((len(points), 3), dtype=np.float32), points, 0,
    )
    batch, targets, names = collate([sample])
    print("PREDATOR_FRAGMENT_START", alias, "points", len(points), "voxels", len(batch.coordinates), "upright", upright, flush=True)
    started = time.monotonic()
    sparse = ME.SparseTensor(
        features=batch.features[:, :-3].to("cuda:0"),
        coordinates=batch.coordinates, device="cuda:0",
    )
    raw_coordinates = batch.features[:, -3:]
    with torch.no_grad():
        output = engine(
            sparse, point2segment=None,
            raw_coordinates=raw_coordinates.to("cuda:0"), is_eval=True,
        )
        torch.cuda.synchronize()
        print("PREDATOR_FORWARD_COMPLETE", alias, round(time.monotonic() - started, 3), flush=True)
        engine.eval_instance_step(
            output, targets, batch.target_full, batch.inverse_maps, names,
            batch.original_coordinates, batch.original_colors, batch.original_normals,
            raw_coordinates, batch.idx,
        )
    prediction = engine.preds.pop(alias)
    duration = time.monotonic() - started
    del sparse, output
    torch.cuda.empty_cache()
    summary = export_tools.export_prediction(
        record, prediction, "PREDATOR XYZ", duration,
        input_label="XYZ input", preview_rotation=rotation,
    )
    result = PlyData.read(folder / f"{alias}_instances.ply")["vertex"].data
    for column, name in enumerate(("x", "y", "z")):
        if not np.array_equal(result[name], points[:, column]):
            raise ValueError(f"{alias}: output coordinates differ from the input fragment")
    if not np.array_equal(result["source_index"], np.arange(len(points))):
        raise ValueError(f"{alias}: output point indices differ from the source order")
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ center
    payload = json.loads(marker.read_text())
    payload["predator_adapter"] = {
        "configuration": configuration,
        "input": str(path), "input_shape": list(points.shape), "input_dtype": str(points.dtype),
        "input_has_rgb": False, "instance_ground_truth_available": False,
        "upright": upright, "original_to_model_transform": transform.tolist(),
        "output_coordinate_frame": "original PREDATOR fragment",
        "point_index_field": "source_index",
        "preview_coordinate_frame": "estimated upright model frame",
    }
    export_tools.save_json(marker, payload)
    print("PREDATOR_FRAGMENT_COMPLETE", json.dumps(summary), flush=True)
    del prediction, batch, targets
    gc.collect()
    return summary


def make_overview(summaries, output):
    selected = summaries[:24]
    columns = min(3, len(selected))
    if columns == 0:
        return
    width, height = 480, 360
    rows = (len(selected) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * width, rows * height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, summary in enumerate(selected):
        image = Image.open(output / summary["scene"] / "preview.png").convert("RGB")
        image = image.crop((image.width // 2, 30, image.width, image.height))
        image.thumbnail((width, height - 35))
        x, y = index % columns * width, index // columns * height
        canvas.paste(image, (x + (width - image.width) // 2, y + 30))
        draw.text((x + 10, y + 8), f'{summary["scene"]}  {summary["displayed_instances"]} instances', fill="black")
    canvas.save(output / "overview.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="PREDATOR .pth files or directories")
    parser.add_argument("--output", type=Path, default=PROJECT / "saved/predator_mask3d")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "checkpoints/scannet200/scannet200_val.ckpt")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of input files, zero selects all")
    parser.add_argument("--up-axis", choices=("auto", "x", "-x", "y", "-y", "z", "-z"), default="auto")
    parser.add_argument("--score-threshold", type=float, default=0.30)
    parser.add_argument("--minimum-points", type=int, default=20)
    args = parser.parse_args()
    if args.limit < 0 or not 0 <= args.score_threshold <= 1 or args.minimum_points < 1:
        parser.error("Invalid limit, score threshold, or minimum point count")
    paths = []
    for path in args.inputs:
        if path.is_dir():
            paths.extend(sorted(path.rglob("*.pth")))
        elif path.is_file() and path.suffix.lower() == ".pth":
            paths.append(path)
        else:
            parser.error(f"Input does not exist or is not a .pth file: {path}")
    paths = list(dict.fromkeys(path.resolve() for path in paths))
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        parser.error("No PREDATOR fragments found")
    aliases = [f"{path.parent.name}__{path.stem}" for path in paths]
    if len(set(aliases)) != len(aliases):
        parser.error("Input fragments have duplicate scene and fragment names")
    selected_gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if selected_gpu not in (GPU_0, GPU_1) or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one healthy GPU by UUID before running this adapter")
    args.output = args.output.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    export_tools.OUTPUT = args.output
    export_tools.EXPECTED_SHA256 = digest
    export_tools.SCORE_THRESHOLD = args.score_threshold
    export_tools.MIN_POINTS = args.minimum_points
    torch.set_num_threads(4)
    with initialize_config_dir(config_dir=str(PROJECT / "conf")):
        cfg = compose(config_name="config_base_instance_segmentation", overrides=[
            "data/datasets=scannet200", "data.num_labels=200", "general.num_targets=201",
            "general.train_on_segments=false", "general.eval_on_segments=false",
            "model.num_queries=150", "general.topk_per_image=750",
            "general.use_dbscan=true", "general.dbscan_eps=0.95",
            "general.train_mode=false", "data.test_mode=test", "+model._recursive_=false",
        ])
    cfg.general.checkpoint = str(args.checkpoint)
    cfg.general.save_dir = str(args.output)
    cfg.general.experiment_name = "predator_mask3d"
    OmegaConf.save(cfg, args.output / "config.yaml", resolve=True)
    engine = InstanceSegmentation(cfg)
    checkpoint = torch.load(str(args.checkpoint), map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    state = {name.removeprefix("model."): value for name, value in state.items() if name.startswith("model.")}
    print("PREDATOR_MODEL_WEIGHT_LOAD", engine.model.load_state_dict(state, strict=True), flush=True)
    del state, checkpoint
    engine.to("cuda:0").eval()
    metadata = InferenceLabelMetadata()
    engine.validation_dataset = metadata
    engine.test_dataset = metadata
    collate = instantiate(cfg.data.test_collation)
    run = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": digest,
        "cuda_visible_devices": selected_gpu, "input_rgb_mode": "constant_gray_128",
        "up_axis": args.up_axis, "pointwise_masks": True,
        "instance_ground_truth_available": False, "requested_fragments": len(paths),
        "summaries": [], "status": "running",
    }
    for index, (path, alias) in enumerate(zip(paths, aliases)):
        summary = infer_fragment(engine, collate, path, alias, args, digest, index)
        run["summaries"].append(summary)
        export_tools.save_json(args.output / "run.json", run)
    make_overview(run["summaries"], args.output)
    run["status"] = "complete"
    export_tools.save_json(args.output / "run.json", run)
    print("PREDATOR_MASK3D_COMPLETE", len(run["summaries"]), args.output, flush=True)


if __name__ == "__main__":
    main()
