# 本仓库的使用说明

这是服务器 Mask3D 项目的代码快照，基于 [JonasSchult/Mask3D](https://github.com/JonasSchult/Mask3D)。
上游基准提交：11bd5ff94477ff7194e9a7c52e9fae54d73ac3b5。保留上游 MIT LICENSE、署名和原始 README。

## 文件范围

保留原始模型、训练器、数据处理代码、配置、说明文档，以及新增的 PREDATOR/Color3DMatch 推理和对比脚本。
数据集、预处理缓存、实验输出、预测 PLY、日志、Conda 环境目录和编译 wheel 不随源码上传。
checkpoints 目录仅保存权重清单、校验值和恢复说明；权重二进制在同一私有仓库的 Release 中。

## 恢复现有权重

私有仓库的附件需要先登录具有访问权限的 GitHub 账号。使用 GitHub CLI 时先完成 gh auth login：

```bash
mkdir -p checkpoints/scannet200 checkpoints/s3dis/scannet_pretrained
gh release download pretrained-v1 --repo 6xuanxuan6/Mask3D --pattern scannet200_val.ckpt --dir checkpoints/scannet200
gh release download pretrained-v1 --repo 6xuanxuan6/Mask3D --pattern scannet_pretrained.ckpt --dir checkpoints/s3dis/scannet_pretrained
sha256sum -c checkpoints/SHA256SUMS
```

这两份文件是此前下载并使用的开源预训练权重。本仓库没有进行新的模型训练，现有名称和存储路径予以保留。

## 环境

environment.yml 保留上游环境声明；environment.mask3d.yml 记录当前服务器 Python 3.10 / PyTorch 2.1.2 / CUDA 12.1 环境。
后者引用 ./wheels 下本地编译的扩展。wheel 和 envs 目录不在仓库中；在其他机器重建时，需按上游说明编译相应依赖，或从现有服务器取得兼容 wheel。
部分新增推理脚本保留了服务器 GPU UUID 配置；换机时需要相应调整。

## 新增入口

- scripts/infer_predator_3dmatch.py：读取 PREDATOR 的 XYZ .pth 片段，补固定灰色 RGB 后运行 ScanNet200 Mask3D。
- scripts/compare_color3dmatch_rgb.py：比较相同几何点云的固定灰色与真实 RGB 输入。
- scripts/analyze_color3dmatch_rgb.py：读取预测文件，生成区域变化的对比统计和图片。
- scripts/prepare_scannet_subset.py 与 scripts/infer_scannet_subset.py：ScanNet 子集预处理和推理。
- scripts/download_predator_3dmatch.py 与 scripts/extract_color3dmatch.py：数据准备辅助脚本。

原始 README 保留上游安装、训练和评价说明。数据集需要另行取得；本仓库不包含本机的实验数据或分割结果。
