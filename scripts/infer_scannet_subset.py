"""Run the official Mask3D ScanNet200 model and postprocessing on the local subset."""

from collections import Counter
import colorsys
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import MinkowskiEngine as ME
import numpy as np
from PIL import Image, ImageDraw
from plyfile import PlyData, PlyElement
import torch
import yaml
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from datasets.scannet200.scannet200_constants import CLASS_LABELS_200, VALID_CLASS_IDS_200
from trainer.trainer import InstanceSegmentation

OUTPUT = PROJECT / "saved/scannet200_15_scenes"
CHECKPOINT = PROJECT / "checkpoints/scannet200/scannet200_val.ckpt"
EXPECTED_SHA256 = "6a0c4347616a27348bed32ff1ae225cab0087e0a0148f36d1023ca2d46f82534"
SCORE_THRESHOLD = 0.30
MIN_POINTS = 20
CLASS_NAMES = dict(zip(VALID_CLASS_IDS_200, CLASS_LABELS_200))


def save_json(path, payload):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".json.part", delete=False
    ) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def instance_color(instance_id):
    hsv = colorsys.hsv_to_rgb((instance_id * 0.618033988749895) % 1.0, 0.70, 0.95)
    return np.round(np.asarray(hsv) * 255).astype(np.uint8)


def render_preview(path, scene, split, coords, rgb, predicted_colors, predicted_ids, points, caption=None, input_label="RGB"):
    center = (coords.min(0) + coords.max(0)) / 2
    horizontal = coords[:, :2] - center[:2]
    eigenvalues, eigenvectors = np.linalg.eigh(horizontal.T @ horizontal)
    direction = eigenvectors[:, eigenvalues.argmax()]
    azimuth = np.arctan2(direction[1], direction[0]) - np.pi / 4
    elevation = np.deg2rad(55)
    view = np.array([
        [np.cos(elevation) * np.cos(azimuth),
         np.cos(elevation) * np.sin(azimuth), np.sin(elevation)],
    ])[0]
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    up = np.cross(view, right)
    projected = (coords - center) @ np.stack([right, up, view]).T
    order = np.argsort(projected[:, 2])
    panels = [(input_label, rgb, np.ones(len(coords), dtype=bool))]
    if points.shape[1] == 12:
        truth_ids = points[:, 11].astype(np.int32) + 1
        foreground = (truth_ids > 0) & ~np.isin(points[:, 10], [0, 1, 3, 255])
        truth_colors = np.full((len(coords), 3), 155, dtype=np.uint8)
        for instance_id in np.unique(truth_ids[foreground]):
            truth_colors[(truth_ids == instance_id) & foreground] = instance_color(int(instance_id))
        panels.append(("Ground truth", truth_colors, foreground))
    panels.append(("Mask3D", predicted_colors, predicted_ids > 0))
    figure, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2))
    axes = np.atleast_1d(axes)
    for axis, (title, colors, foreground) in zip(axes, panels):
        rgba = np.column_stack([colors.astype(np.float32) / 255, np.where(foreground, 1.0, 0.14)])
        axis.scatter(
            projected[order, 0], projected[order, 1], c=rgba[order],
            s=8.0 if len(coords) < 5000 else (2.0 if len(coords) < 30000 else 0.18), linewidths=0, rasterized=True,
        )
        axis.set_aspect("equal")
        axis.axis("off")
        axis.set_title(title, fontsize=11)
    figure.suptitle(
        caption or f"{scene}  |  {split}  |  {len(np.unique(predicted_ids[predicted_ids > 0]))} predicted instances",
        fontsize=11,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
    return len(panels)


def export_prediction(
    record, prediction, split, duration, input_label="RGB", preview_rotation=None,
):
    scene = Path(record["raw_filepath"]).parent.name
    folder = OUTPUT / scene
    folder.mkdir(parents=True, exist_ok=True)
    points = np.load(record["filepath"])
    mesh = PlyData.read(record["raw_filepath"])
    vertices = mesh["vertex"].data
    coords = np.column_stack([vertices[name] for name in ("x", "y", "z")])
    if not np.allclose(coords, points[:, :3]):
        raise ValueError(f"{scene}: prediction and raw mesh point order differ")
    scores = np.asarray(prediction["pred_scores"], dtype=np.float32)
    classes = np.asarray(prediction["pred_classes"], dtype=np.int32)
    masks = np.asarray(prediction["pred_masks"], dtype=bool)
    if masks.shape != (len(vertices), len(scores)) or len(classes) != len(scores):
        raise ValueError(f"{scene}: malformed model output")

    np.savez_compressed(
        folder / "predictions.npz",
        packed_masks=np.packbits(masks, axis=0, bitorder="little"),
        num_points=np.asarray([len(vertices)], dtype=np.int64),
        scores=scores,
        class_ids=classes,
    )

    assigned_ids = np.zeros(len(vertices), dtype=np.int32)
    assigned_labels = np.zeros(len(vertices), dtype=np.int32)
    assigned_scores = np.zeros(len(vertices), dtype=np.float32)
    display_colors = np.full((len(vertices), 3), 155, dtype=np.uint8)
    instances = []
    candidates = []
    order = np.argsort(-scores)
    for column in order:
        class_id = int(classes[column])
        size = int(masks[:, column].sum())
        candidate = {
            "mask_column": int(column),
            "class_id": class_id,
            "class": CLASS_NAMES.get(class_id, "unmapped"),
            "score": float(scores[column]),
            "mask_points": size,
        }
        candidates.append(candidate)
        if scores[column] < SCORE_THRESHOLD or size < MIN_POINTS or class_id not in CLASS_NAMES or class_id in (1, 3):
            continue
        visible = masks[:, column] & (assigned_ids == 0)
        visible_count = int(visible.sum())
        if visible_count < MIN_POINTS:
            continue
        instance_id = len(instances) + 1
        assigned_ids[visible] = instance_id
        assigned_labels[visible] = class_id
        assigned_scores[visible] = scores[column]
        color = instance_color(instance_id)
        display_colors[visible] = color
        instances.append({
            **candidate,
            "instance_id": instance_id,
            "visible_points": visible_count,
            "rgb": color.tolist(),
        })

    exported = np.empty(len(vertices), dtype=vertices.dtype.descr + [
        ("instance_id", "<i4"), ("label_id", "<i4"), ("confidence", "<f4"),
    ])
    for name in vertices.dtype.names:
        exported[name] = vertices[name]
    for index, channel in enumerate(("red", "green", "blue")):
        exported[channel] = display_colors[:, index]
    exported["instance_id"] = assigned_ids
    exported["label_id"] = assigned_labels
    exported["confidence"] = assigned_scores
    ply = PlyData(
        [PlyElement.describe(exported, "vertex")] +
        [element for element in mesh.elements if element.name != "vertex"],
        text=False, byte_order=mesh.byte_order,
        comments=[
            "Mask3D predictions using the official ScanNet200 validation checkpoint.",
            "Overlapping display masks use the highest scoring instance.",
            "All official postprocessed mask candidates are stored in predictions.npz.",
        ],
    )
    ply_path = folder / f"{scene}_instances.ply"
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".ply.part", delete=False) as stream:
        temporary = Path(stream.name)
        ply.write(stream)
    os.replace(temporary, ply_path)
    restored = PlyData.read(ply_path)["vertex"].data
    if not np.array_equal(restored["instance_id"], assigned_ids):
        raise ValueError(f"{scene}: PLY instance verification failed")
    preview_coords = coords if preview_rotation is None else coords @ preview_rotation.T
    panel_count = render_preview(
        folder / "preview.png", scene, split, preview_coords,
        points[:, 3:6].astype(np.uint8), display_colors, assigned_ids, points,
        input_label=input_label,
    )
    summary = {
        "scene": scene, "split": split, "points": len(vertices),
        "prediction_candidates": len(scores), "displayed_instances": len(instances),
        "classes": dict(Counter(item["class"] for item in instances)),
        "inference_and_postprocess_seconds": round(duration, 3),
        "preview_panels": panel_count,
    }
    save_json(folder / "instances.json", {
        "checkpoint_sha256": EXPECTED_SHA256,
        "source": record["raw_filepath"],
        "score_threshold": SCORE_THRESHOLD,
        "minimum_display_points": MIN_POINTS,
        "mask_packing": "Unpack packed_masks along axis 0 with little bit order and num_points.",
        "summary": summary, "instances": instances, "all_candidates": candidates,
    })
    return summary


def make_overview(summaries):
    tile_width, tile_height = 440, 330
    canvas = Image.new("RGB", (tile_width * 4, tile_height * 4), "white")
    draw = ImageDraw.Draw(canvas)
    for index, summary in enumerate(summaries):
        image = Image.open(OUTPUT / summary["scene"] / "preview.png").convert("RGB")
        count = summary["preview_panels"]
        image = image.crop((image.width * (count - 1) // count, 30, image.width, image.height))
        image.thumbnail((tile_width, tile_height - 32))
        x, y = index % 4 * tile_width, index // 4 * tile_height
        canvas.paste(image, (x + (tile_width - image.width) // 2, y + 27))
        draw.text((x + 10, y + 8), f'{summary["scene"]}  {summary["split"]}  {summary["displayed_instances"]} instances', fill="black")
    canvas.save(OUTPUT / "overview.png")


def main():
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one explicitly selected healthy GPU is required")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "GPU-cd0d96fc-9db9-b42f-549e-e939b4327f13":
        raise RuntimeError("The run must use the selected physical GPU 1")
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError("Unexpected checkpoint checksum")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    processed = PROJECT / "data/processed/scannet200"
    with initialize_config_dir(config_dir=str(PROJECT / "conf")):
        cfg = compose(config_name="config_base_instance_segmentation", overrides=[
            "data/datasets=scannet200", "data.num_labels=200", "general.num_targets=201",
            "general.train_on_segments=true", "general.eval_on_segments=true",
            "model.num_queries=150", "general.topk_per_image=750",
            "general.use_dbscan=true", "general.dbscan_eps=0.95",
            "general.train_mode=false", "data.test_mode=test",
            "+model._recursive_=false",
        ])
    cfg.general.checkpoint = str(CHECKPOINT)
    cfg.general.experiment_name = "scannet200_15_scenes"
    cfg.general.save_dir = str(OUTPUT)
    cfg.general.seed = 0
    OmegaConf.save(cfg, OUTPUT / "config.yaml", resolve=True)
    engine = InstanceSegmentation(cfg)
    checkpoint = torch.load(str(CHECKPOINT), map_location="cpu")["state_dict"]
    model_state = {key.removeprefix("model."): value for key, value in checkpoint.items() if key.startswith("model.")}
    result = engine.model.load_state_dict(model_state, strict=True)
    print("STRICT_MODEL_WEIGHTS_LOADED", len(model_state), str(result), flush=True)
    del checkpoint, model_state
    engine.to("cuda:0").eval()
    print("GPU_READY", torch.cuda.get_device_name(0), "physical_index=1", flush=True)
    databases = {}
    for split in ("train", "validation", "test"):
        with (processed / f"{split}_database.yaml").open() as stream:
            databases[split] = yaml.safe_load(stream)
    annotations = databases["validation"] + databases["train"]
    with (processed / "inference_database.yaml").open("w") as stream:
        yaml.safe_dump(annotations, stream)
    source_split = {
        Path(record["raw_filepath"]).parent.name: split
        for split, records in databases.items() for record in records
    }
    manifest = {
        "checkpoint": str(CHECKPOINT), "checkpoint_sha256": digest,
        "physical_gpu_index": 1, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "score_threshold": SCORE_THRESHOLD, "minimum_display_points": MIN_POINTS,
        "num_queries": 150, "topk": 750, "dbscan_eps": 0.95, "voxel_size_m": 0.02,
        "summaries": [],
    }
    if (OUTPUT / "run.json").is_file():
        old_manifest = json.loads((OUTPUT / "run.json").read_text())
        for key in ("checkpoint_sha256", "score_threshold", "minimum_display_points", "num_queries", "topk", "dbscan_eps", "voxel_size_m"):
            if old_manifest[key] != manifest[key]:
                raise ValueError("Existing results use different inference settings")
    summaries = []
    for mode, collation_key in (("inference", "validation_collation"), ("test", "test_collation")):
        dataset = instantiate(cfg.data.validation_dataset, mode=mode)
        collate = instantiate(cfg.data[collation_key])
        engine.validation_dataset = dataset
        engine.test_dataset = dataset
        for index, record in enumerate(dataset.data):
            scene = Path(record["raw_filepath"]).parent.name
            marker = OUTPUT / scene / "instances.json"
            if marker.is_file() and (OUTPUT / scene / f"{scene}_instances.ply").is_file() and (OUTPUT / scene / "preview.png").is_file() and (OUTPUT / scene / "predictions.npz").is_file():
                saved = json.loads(marker.read_text())
                if saved["checkpoint_sha256"] != digest:
                    raise ValueError(f"{scene}: existing prediction has another checkpoint")
                summaries.append(saved["summary"])
                print("SCENE_ALREADY_COMPLETE", scene, flush=True)
                continue
            seed = len(summaries)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            sample = dataset[index]
            batch, targets, names = collate([sample])
            print("SCENE_START", len(summaries) + 1, "/15", scene, "voxels", len(batch.coordinates), flush=True)
            start = time.monotonic()
            raw_coordinates = batch.features[:, -3:]
            sparse = ME.SparseTensor(
                features=batch.features[:, :-3].to("cuda:0"),
                coordinates=batch.coordinates, device="cuda:0",
            )
            point2segment = [target["point2segment"].to("cuda:0") for target in targets]
            with torch.no_grad():
                output = engine(
                    sparse, point2segment=point2segment,
                    raw_coordinates=raw_coordinates.to("cuda:0"), is_eval=True,
                )
                torch.cuda.synchronize()
                print("SCENE_FORWARD_COMPLETE", scene, round(time.monotonic() - start, 2), flush=True)
                engine.eval_instance_step(
                    output, targets, batch.target_full, batch.inverse_maps, names,
                    batch.original_coordinates, batch.original_colors, batch.original_normals,
                    raw_coordinates, batch.idx,
                )
            prediction = engine.preds.pop(names[0])
            duration = time.monotonic() - start
            del output, sparse, point2segment
            torch.cuda.empty_cache()
            summary = export_prediction(record, prediction, source_split[scene], duration)
            summaries.append(summary)
            manifest["summaries"] = summaries
            save_json(OUTPUT / "run.json", manifest)
            print("SCENE_COMPLETE", len(summaries), "/15", json.dumps(summary), flush=True)
            del prediction, sample, batch, targets
            gc.collect()
    if len(summaries) != 15 or len({item["scene"] for item in summaries}) != 15:
        raise ValueError("The inference run is incomplete")
    make_overview(summaries)
    manifest["status"] = "complete"
    manifest["summaries"] = summaries
    save_json(OUTPUT / "run.json", manifest)
    print("ALL_SCENES_COMPLETE", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
