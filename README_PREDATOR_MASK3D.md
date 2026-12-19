# PREDATOR 预处理 3DMatch 与 Mask3D

本目录说明本次下载的数据和已接入的推理入口。所有路径均相对于 Mask3D 项目根目录。

## 数据位置

- `data/raw/3dmatch_predator/data/indoor/train/`：3254 个点云片段，82 个场景目录。
- `data/raw/3dmatch_predator/data/indoor/test/`：433 个点云片段，8 个场景目录。
- 每个片段是 `cloud_bin_*.pth`，旁边有对应的 `.info.txt`。
- 总计 3687 个点云片段，解压 indoor 内容约 2.23 GB。下载存档约 0.94 GB，总计约 3.16 GB（十进制）。
- 下载存档保存在 `data/raw/3dmatch_predator/archives/data.zip`，只解压了 indoor。
- `dataset_manifest.json` 记录文件路径、大小、CRC 和完整性状态。
- 压缩包目录中没有 `.sens` 文件。

官方来源：

- https://github.com/prs-eth/OverlapPredator
- https://github.com/prs-eth/OverlapPredator/blob/main/scripts/download_data_weight.sh
- https://github.com/prs-eth/OverlapPredator/blob/main/datasets/indoor.py
- https://share.phys.ethz.ch/~gseg/Predator/data.zip

## 输入与适配

实测 `.pth` 内容是 N×3 浮点坐标数组。没有 RGB、法向或实例真值。PREDATOR 的配准位姿信息不等于物体实例标签。

当前推理沿用已下载的 `checkpoints/scannet200/scannet200_val.ckpt`。该权重使用 RGB 特征，因此本适配入口将所有点的 RGB 固定为 (128,128,128)，再按训练配置归一化。这是缺失颜色时的试运行方法，不能视为重新训练得到的纯几何模型，也不能保证达到有真实 RGB 时的分割效果。灰色预览中的颜色是占位颜色。

模型内部不输入法向。由于片段不带 ScanNet 的网格分块，使用逐点掩码并关闭 segment pooling，保留 0.02 m 体素化、150 queries、top 750 候选和官方 DBSCAN 后处理。可视化默认置信度 >= 0.30，实例至少 20 个可见点，不显示 wall 和 floor 实例；全部原始后处理候选仍保存在 NPZ 和 JSON 中。

默认 `--up-axis auto` 以相机 -Y 方向为上方参考，通过近似水平的主平面估计 Z-up 变换，仅用于模型输入和预览。这个估计存在误差，可使用 `--up-axis=-y` 或其他轴手动指定。每个输出 JSON 都保存使用的变换。

## 运行

在项目目录执行：

```bash
conda activate mask3d
export CUDA_VISIBLE_DEVICES=GPU-cd0d96fc-9db9-b42f-549e-e939b4327f13
python scripts/infer_predator_3dmatch.py \
  data/raw/3dmatch_predator/data/indoor/test/7-scenes-redkitchen \
  --limit 2
```

入口支持单个或多个 `.pth` 文件，也支持递归读取目录。默认输出到 `saved/predator_mask3d/`。不带 `--limit` 会处理输入目录内全部片段。同一输出目录中，已完成且输入文件摘要、权重和配置一致的片段会跳过。

入口默认并仅允许选择健康的 GPU 0 或 GPU 1 的 UUID，本次使用物理 GPU 1。GPU 2 不会被选中。

## 输出与后续配准

每个片段有独立目录：

- `<场景名>__<片段名>_instances.ply`：实例着色后的完整点云，带 `instance_id`、`label_id`、`confidence` 和 `source_index`。
- `predictions.npz`：全部候选掩码、类别和置信度。
- `instances.json`：实例列表、所有候选、输入摘要、方向估计及坐标变换。
- `preview.png`：几何输入与预测结果的并排预览。
- 根目录 `run.json` 和 `overview.png` 汇总本次运行。

PLY 中 XYZ 保持原始 PREDATOR 坐标及精度，点数和顺序不变，`source_index` 为原数组行号。内部的旋转和中心化不会写回输出 XYZ，可以继续使用原始配准变换。实例编号仅在各自片段内有效，相同颜色或编号不代表跨片段同一个物体。

读取 NPZ：

```python
import numpy as np
prediction = np.load("predictions.npz")
count = int(prediction["num_points"][0])
masks = np.unpackbits(prediction["packed_masks"], axis=0, bitorder="little")[:count].astype(bool)
# masks.shape == (原始点数, 候选数)
```

此数据可用于查看预测和研究分割辅助配准。没有实例真值，因此无法直接计算实例分割 AP 等指标。
