"""Prepare the locally downloaded ScanNet subset for Mask3D ScanNet200 inference."""

import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from plyfile import PlyData

from datasets.preprocessing.scannet_preprocessing import ScannetPreprocessing
from datasets.semseg import SemanticSegmentationDataset


def main():
    data_root = PROJECT / "data/raw/scannet"
    output = PROJECT / "data/processed/scannet200"
    metadata = data_root / "metadata"
    segment_directory = PROJECT / "data/raw/scannet_test_segments"
    binary = PROJECT / "third_party/ScanNet/Segmentator/segmentator"
    if not binary.is_file():
        subprocess.run(["make", "-C", str(binary.parent)], check=True)
    segment_directory.mkdir(parents=True, exist_ok=True)

    for scene in sorted((data_root / "scans_test").glob("scene*")):
        mesh = scene / f"{scene.name}_vh_clean_2.ply"
        filename = mesh.with_suffix(".0.010000.segs.json").name
        destination = segment_directory / filename
        if not destination.is_file():
            subprocess.run([str(binary), str(mesh)], check=True)
            os.replace(mesh.with_suffix(".0.010000.segs.json"), destination)
        segments = json.loads(destination.read_text())["segIndices"]
        if len(segments) != PlyData.read(mesh)["vertex"].count:
            raise ValueError(f"Test segments do not match vertices in {scene.name}")
        print(f"TEST_SEGMENTS_READY {scene.name}", flush=True)

    processor = ScannetPreprocessing(
        data_dir=str(data_root),
        save_dir=str(output),
        git_repo=str(metadata),
        scannet200=True,
        n_jobs=1,
    )
    for mode in processor.modes:
        processor.files[mode] = [
            path for path in processor.files[mode] if path.is_file()
        ]
        if not processor.files[mode]:
            raise ValueError(f"No downloaded scans in the {mode} split")
        print(f"PREPARING_SPLIT {mode} scenes={len(processor.files[mode])}", flush=True)

    previous_directory = Path.cwd()
    try:
        # The official test importer resolves its segment directory from here.
        os.chdir(PROJECT / "datasets/preprocessing")
        processor.preprocess_sequential()
    finally:
        os.chdir(previous_directory)

    # Keep the official full-ScanNet normalization used for pretrained inference.
    mean, std = inspect.signature(SemanticSegmentationDataset).parameters[
        "color_mean_std"
    ].default
    processor._save_yaml(
        output / "color_mean_std.yaml",
        {"mean": list(mean), "std": list(std)},
    )
    for mode in processor.modes:
        database = processor._load_yaml(output / f"{mode}_database.yaml")
        if len(database) != len(processor.files[mode]):
            raise ValueError(f"Incomplete {mode} database")
        print(f"PREPARED_SPLIT {mode} scenes={len(database)}", flush=True)
    print("SCANNET200_SUBSET_PREPARED", flush=True)


if __name__ == "__main__":
    main()
