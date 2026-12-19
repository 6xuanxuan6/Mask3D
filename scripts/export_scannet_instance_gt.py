"""Export ScanNet instance annotations as colored PLY files for mesh viewers."""

import argparse
import colorsys
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def export_scene(scene_folder):
    scene = scene_folder.name
    source = scene_folder / f"{scene}_vh_clean_2.ply"
    destination = scene_folder / f"{scene}_vh_clean_2.instances_gt.ply"
    mesh = PlyData.read(source)
    vertices = mesh["vertex"].data
    segments = json.loads(
        (scene_folder / f"{scene}_vh_clean_2.0.010000.segs.json").read_text()
    )
    annotations = json.loads(
        (scene_folder / f"{scene}.aggregation.json").read_text()
    )
    segment_ids = np.asarray(segments["segIndices"], dtype=np.int64)
    if len(segment_ids) != len(vertices):
        raise ValueError(f"{scene}: segment and vertex counts differ")

    instance_ids = np.zeros(len(vertices), dtype=np.int32)
    colors = np.full((len(vertices), 3), 160, dtype=np.uint8)
    seen_ids = set()
    for group in annotations["segGroups"]:
        instance_id = int(group["id"]) + 1
        if instance_id <= 0 or instance_id in seen_ids:
            raise ValueError(f"{scene}: invalid or repeated instance ID")
        seen_ids.add(instance_id)
        selected = np.isin(segment_ids, group["segments"])
        # Match the official Mask3D importer when source groups share segments.
        instance_ids[selected] = instance_id
        hue = (instance_id * 0.618033988749895) % 1.0
        color = np.round(np.asarray(colorsys.hsv_to_rgb(hue, 0.70, 0.95)) * 255)
        colors[selected] = color.astype(np.uint8)

    visible_instance_ids = np.unique(instance_ids[instance_ids != 0])
    exported_vertices = np.empty(
        len(vertices), dtype=vertices.dtype.descr + [("instance_id", "<i4")]
    )
    for name in vertices.dtype.names:
        exported_vertices[name] = vertices[name]
    exported_vertices["instance_id"] = instance_ids
    for index, channel in enumerate(("red", "green", "blue")):
        exported_vertices[channel] = colors[:, index]

    elements = [PlyElement.describe(exported_vertices, "vertex")]
    elements.extend(element for element in mesh.elements if element.name != "vertex")
    result = PlyData(
        elements,
        text=False,
        byte_order=mesh.byte_order,
        comments=[
            "Human instance ground truth from ScanNet aggregation and segment JSON.",
            "instance_id equals segGroups.id plus 1; zero means unannotated.",
            "Vertex colors show individual instances; unannotated vertices are gray.",
        ],
    )
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=scene_folder, prefix=".instance-gt-", suffix=".ply", delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            result.write(stream)

        restored = PlyData.read(temporary_path)
        restored_vertices = restored["vertex"].data
        for name in ("x", "y", "z", "instance_id"):
            if not np.array_equal(restored_vertices[name], exported_vertices[name]):
                raise ValueError(f"{scene}: exported {name} values differ")
        if not np.array_equal(
            np.stack(restored["face"].data["vertex_indices"]),
            np.stack(mesh["face"].data["vertex_indices"]),
        ):
            raise ValueError(f"{scene}: exported faces differ")
        if len(np.unique(colors[instance_ids != 0], axis=0)) != len(visible_instance_ids):
            raise ValueError(f"{scene}: instance colors are not distinct")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    chair_ids = [
        int(group["id"]) + 1
        for group in annotations["segGroups"]
        if "chair" in group["label"].lower()
        and int(group["id"]) + 1 in visible_instance_ids
    ]
    print(
        f"EXPORTED {scene} vertices={len(vertices)} "
        f"instances={len(visible_instance_ids)} source_groups={len(seen_ids)} "
        f"chair_ids={chair_ids} bytes={destination.stat().st_size}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "raw" / "scannet",
    )
    args = parser.parse_args()
    folders = sorted((args.data_root / "scans").glob("scene*"))
    if not folders:
        raise FileNotFoundError(f"No scene folders found in {args.data_root / 'scans'}")
    for scene_folder in folders:
        export_scene(scene_folder)
    print(f"INSTANCE_GT_READY scenes={len(folders)}", flush=True)


if __name__ == "__main__":
    main()
