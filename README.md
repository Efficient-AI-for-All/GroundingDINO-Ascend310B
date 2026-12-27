# GroundingDINO · Ascend 310B 离线部署

本仓库是 [IDEA-Research/GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) 在 Ascend 310B1 上的离线部署源码。

## 关键技术

本项目复用 [DINO-Ascend310B](https://gitcode.com/Efficient-AI-for-all/DINO-Ascend310B) 的 **F-MSDA（多尺度可变形注意力融合）**方案，使用 Ascend C 算子 `MsDeformAttn310B` 融合多尺度双线性采样与注意力加权归约，减少中间张量读写和算子调度。算子原理与实现细节见该项目。

在 GroundingDINO Swin-B 上，改图将 12 个 MSDA 模块展开出的 48 个 `GridSample` 替换为 **12 个** `MsDeformAttn310B` **节点**，保留模型权重与原始 Swin 实现。部署步骤见下文。

## 技术路线

```text
官方 checkpoint + 本地 BERT
    → export_onnx.py（纯 PyTorch MSDA，无需 CUDA 扩展）
    → 导出兼容处理与 ONNX 校验
    → onnxsim（固定形状常量折叠）
    ├→ baseline.onnx → ATC → 基线 OM
    └→ rewrite_onnx_msda.py → F-MSDA ONNX → ATC → 融合 OM
    → 图片/提示词 → PyACL 推理与画框
    → ais_bench 自动构造输入测速
```

文本分支的固定布尔 `EyeLike` 单位矩阵在 `export_onnx.py` 内自动折叠为常量，以避免 ATC 将其误判为 float 而使 `LogicalAnd` 类型不匹配。这是导出兼容处理，基线与融合路径都使用相同处理。

## 硬件与软件

| 项目               | 当前值                                         |
| ---------------- | ------------------------------------------- |
| 设备               | 香橙派（Orange Pi）310B1 板卡，`npu-smi` 显示 `310B1` |
| SoC              | `Ascend310B1`                               |
| 内存               | 24 GB                                       |
| CANN             | `9.2.3`                                     |

当前流程在 **310B1** 上验证。310B1 / 310B4 同属 310B，流程相通，**310B4 尚未上板实测**。

## 已支持模型

| 模型 | 配置 | 权重 | 当前状态 |
| --- | --- | --- | --- |
| GroundingDINO Swin-B | `groundingdino/config/GroundingDINO_SwinB_cfg.py` | `groundingdino_swinb_cogcoor.pth` | 已完成横竖静态 OM 部署、性能与 E2E 测试、图片 Demo 和 COCO val2017 全集 AP 验证 |

官方权重：<https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha2/groundingdino_swinb_cogcoor.pth>

文本编码器使用本地 `bert-base-uncased` 模型与 tokenizer 文件。

## 性能

基线为 `ONNX → onnxsim → ATC`，F-MSDA 在同一份简化 ONNX 上融合 MSDA 后再 ATC。时延为横图 `832×1344` 与竖图 `1344×832` 的平均值，使用 `ais_bench` 测量 NPU compute time（warmup 3、loop 10）。E2E 为模型加载和 ACL 初始化完成后，单张图片从读取、预处理、ACL 执行、输出拷贝、后处理、画框到结果保存的时间。官方 AP 引用上游公布值；AP 为 F-MSDA OM 在 COCO val2017 全部 5000 张图片上的实测值。

| 模型 | 基线 (ms) | F-MSDA (ms) | 加速比 | E2E (ms) | 官方 AP | AP |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GroundingDINO Swin-B | 12088.0 | **4433.3** | 2.73 | **5178.6** | 56.7 | **56.73** |

## 权重

下面按一体机方式组织，在同一工作目录完成导出、算子构建、ATC 和推理；如果使用独立板卡，建议优先在服务器上导出 OM。

安装 CANN 9.2.3 Toolkit、310B OPP、匹配的驱动和 PyACL，并准备 CMake、C/C++ 编译器。设置 CANN 环境：

```bash
source /path/to/your/cann-9.2.3/set_env.sh
```

参数说明：

- `/path/to/your/cann-9.2.3/set_env.sh`：CANN 9.2.3 的环境脚本路径。

Python 环境：

```bash
conda create -n groundingdino python=3.10 -y
conda activate groundingdino
pip install -r requirements.txt
```

ATC 目标为 `linux/aarch64`、`Ascend310B1`，OPP 需要包含相应目标资源。自定义算子主机库必须匹配推理环境的 CPU 架构；构建脚本使用本机编译器生成主机库，并安装到独立的 custom OPP 目录。

## 模型转换

基线：`导出 ONNX → onnxsim → ATC`。

优化：`导出 ONNX → onnxsim → F-MSDA 改图 → ATC`。

## 导出 ONNX

导出脚本自动构造随机图片张量和示例文本张量，不需要实际图片或提示词。示例文本仅用于 tracing，7 路输入仍保留在 ONNX 中，推理时可以更换提示词。`--bert-dir` 提供模型所需的 BERT 权重与 tokenizer。

```bash
python scripts/export_onnx.py \
  --checkpoint /path/to/groundingdino_swinb_cogcoor.pth \
  --bert-dir /path/to/bert-base-uncased \
  --height 832 --width 1344 --text-length 256 --device cpu \
  --output /path/to/onnx/groundingdino_swinb_832x1344_raw.onnx
```

参数说明：

- `--checkpoint`：GroundingDINO Swin-B 的官方权重文件。
- `--bert-dir`：本地 `bert-base-uncased` 模型目录，导出时加载 BERT 权重和 tokenizer。
- `--height`、`--width`：静态输入画布尺寸。横图为 `832`、`1344`；竖图为 `1344`、`832`。
- `--text-length`：固定文本长度，当前为 256。
- `--device`：导出设备，`cpu` 或 `cuda`。
- `--output`：导出的原始 ONNX 路径。

## 简化 ONNX

基线与 F-MSDA 路径共用同一份简化 ONNX。下面以横图为例，竖图替换尺寸和文件名。

```bash
python -m onnxsim /path/to/onnx/groundingdino_swinb_832x1344_raw.onnx \
  /path/to/onnx/groundingdino_swinb_832x1344_sim.onnx --no-large-tensor
```

参数说明：

- 第一个路径：导出的原始 ONNX。
- 第二个路径：简化后的 ONNX，后续基线 ATC 与 F-MSDA 改图共用。
- `--no-large-tensor`：简化时避免生成超大 tensor 常量。

## 编译融合算子 `MsDeformAttn310B`

算子源码位于 `ascend_ops/MsDeformAttn310B/`。当前 GroundingDINO 使用 4 个尺度、8 个 head 和每 head 4 个采样点。算子只需编译一次，两种画布共用。基线路径跳过本节。

```bash
source /path/to/your/cann-9.2.3/set_env.sh
INSTALL_ROOT=/path/to/custom_opp_923 \
  MSDA_NUM_LEVELS=4 MSDA_NUM_HEADS=8 MSDA_NUM_POINTS=4 \
  bash ascend_ops/MsDeformAttn310B/build.sh
```

参数说明：

- `INSTALL_ROOT`：自定义算子 OPP 安装目录。
- `MSDA_NUM_LEVELS`：MSDA 特征尺度数，GroundingDINO 为 4。
- `MSDA_NUM_HEADS`：注意力 head 数，当前为 8。
- `MSDA_NUM_POINTS`：每个 head 的采样点数，当前为 4。

编译后设置算子路径，供 ATC 和推理加载：

```bash
export ASCEND_CUSTOM_OPP_PATH=/path/to/custom_opp_923/vendors/customize
export LD_LIBRARY_PATH=${ASCEND_CUSTOM_OPP_PATH}/op_api/lib:${LD_LIBRARY_PATH}
```

参数说明：

- `ASCEND_CUSTOM_OPP_PATH`：已安装 OPP 的 `vendors/customize` 目录。
- `LD_LIBRARY_PATH`：加入自定义算子的 `op_api/lib` 动态库目录。

## 改图：GridSample MSDA → MsDeformAttn310B

把简化 ONNX 中展开的 MSDA 子图替换为融合算子节点：

```bash
python ascend_ops/MsDeformAttn310B/scripts/rewrite_onnx_msda.py \
  --src /path/to/onnx/groundingdino_swinb_832x1344_sim.onnx \
  --dst /path/to/onnx/groundingdino_swinb_832x1344_fmsda.onnx \
  --height 832 --width 1344 --num-levels 4
```

参数说明：

- `--src`：经 `onnxsim` 简化的标准 ONNX。
- `--dst`：输出的 F-MSDA ONNX。
- `--height`、`--width`：静态输入画布尺寸。横图为 `832×1344`，竖图为 `1344×832`。
- `--num-levels`：MSDA 特征尺度数，当前为 4。

导出与改图脚本会处理布尔 `EyeLike` 常量、节点排序和 ONNX 检查；`onnxsim` 只运行在标准 ONNX 上。改图完成后应包含 12 个 `MsDeformAttn310B` 节点和 0 个 `GridSample` 节点。

## ATC 转 OM

基线直接转换简化后的 ONNX；F-MSDA 转换改图后的 ONNX。横图、竖图各转一份，下面以横图为例。

基线：

```bash
source /path/to/your/cann-9.2.3/set_env.sh
atc --model=/path/to/onnx/groundingdino_swinb_832x1344_sim.onnx \
  --framework=5 \
  --output=/path/to/om/groundingdino_swinb_832x1344-fp16-baseline \
  --soc_version=Ascend310B1 \
  --input_format=ND \
  --input_shape="images:1,3,832,1344;mask:1,832,1344;input_ids:1,256;token_type_ids:1,256;text_token_mask:1,256;text_attention_mask:1,256,256;position_ids:1,256" \
  --precision_mode=force_fp16 \
  --host_env_os=linux \
  --host_env_cpu=aarch64
```

F-MSDA：

```bash
source /path/to/your/cann-9.2.3/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=/path/to/custom_opp_923/vendors/customize
export LD_LIBRARY_PATH=${ASCEND_CUSTOM_OPP_PATH}/op_api/lib:${LD_LIBRARY_PATH}

atc --model=/path/to/onnx/groundingdino_swinb_832x1344_fmsda.onnx \
  --framework=5 \
  --output=/path/to/om/groundingdino_swinb_832x1344-fp16-fmsda \
  --soc_version=Ascend310B1 \
  --input_format=ND \
  --input_shape="images:1,3,832,1344;mask:1,832,1344;input_ids:1,256;token_type_ids:1,256;text_token_mask:1,256;text_attention_mask:1,256,256;position_ids:1,256" \
  --precision_mode=force_fp16 \
  --host_env_os=linux \
  --host_env_cpu=aarch64
```

`--output` 不带 `.om` 后缀。竖图将输入 shape 改为 `images:1,3,1344,832;mask:1,1344,832`，并替换对应的 ONNX 和 OM 文件名。

参数说明：

- `--model`：待转换的 ONNX。基线使用简化 ONNX，F-MSDA 使用改图后的 ONNX。
- `--framework`：ONNX 模型固定为 `5`。
- `--output`：输出 OM 的路径前缀，不带 `.om` 后缀。
- `--soc_version`：目标芯片型号，当前为 `Ascend310B1`。
- `--input_format`：输入格式，当前为 `ND`。
- `--input_shape`：7 路输入的固定 shape。竖图只需将图像与 mask shape 改成上面所列尺寸。
- `--precision_mode`：ATC 精度模式，当前为 `force_fp16`。
- `--host_env_os`、`--host_env_cpu`：目标板卡系统与 CPU 架构，当前为 `linux`、`aarch64`。

## 推理

### 图片 Demo

`demo/inference_on_a_image.py` 在内存中完成图像预处理、padding mask、文本分词、PyACL 推理，再解码画框并保存 JSON。图像保持长宽比，短边缩放到 800、长边不超过 1333，再 pad 到所选 OM 的静态画布。

完成上述转换后，在源码根目录执行：

```bash
source /path/to/your/cann-9.2.3/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=/path/to/custom_opp_923/vendors/customize
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:${LD_LIBRARY_PATH:-}"
python3 -m pip install -r requirements.txt

python3 demo/inference_on_a_image.py \
  --model /path/to/om/groundingdino_swinb_832x1344-fp16-fmsda.om \
  --image demo/assets/cat_dog.jpeg \
  --caption 'a cat . a dog .' \
  --bert-dir /path/to/bert-base-uncased \
  --output results/cat_dog.png
```

`--bert-dir` 只需要与导出一致的 `tokenizer.json`（推荐）或 `vocab.txt`，**推理时不加载 BERT/PyTorch 权重**。BERT 前向已经包含在 OM 中。基线 OM 也可以使用该 Demo。

参数说明：

- `--model`：要运行的 OM 文件。
- `--image`：输入图片路径。
- `--caption`：GroundingDINO 的文本提示词。
- `--bert-dir`：导出时使用的本地 tokenizer 文件目录。
- `--output`：保存画框图片的路径；同时生成同名 JSON 结果。
- `--box-threshold`、`--text-threshold`：框分数与文本 token 分数阈值，默认分别为 `0.35`、`0.25`。
- `--device`：ACL 设备编号，默认 `0`。

具备两种方向的 OM 时，自动按原图宽高选模型：

```bash
python3 demo/inference_on_a_image.py \
  --model-landscape /path/to/om/groundingdino_swinb_832x1344-fp16-fmsda.om \
  --model-portrait /path/to/om/groundingdino_swinb_1344x832-fp16-fmsda.om \
  --image /path/to/your/image.jpg --caption 'a person . a dog .' \
  --bert-dir /path/to/bert-base-uncased --output results/detections.png
```

输出为画框图片和同名 JSON，包含标签、分数和原图坐标。

下面是此前在香橙派 310B1 / CANN 9.2.3 上运行 F-MSDA OM 的实际 Demo 结果。提示词为 `a cat . a dog .`，使用默认框阈值 `0.35` 和文本阈值 `0.25`，检测到猫（`0.7647`）和狗（`0.5613`）。

| 输入图片 | 板卡 OM 检测结果 |
| --- | --- |
| ![猫狗输入图片](demo/assets/cat_dog.jpeg) | ![F-MSDA OM 板卡检测结果](demo/assets/cat_dog_result.png) |

### ais_bench 测速

测速不传 `--input`，ais_bench 根据 OM 输入描述自动构造零输入。无需图片、文本或 BIN/NPZ 文件；实际图片检测使用前面的 ACL Demo。

```bash
source /path/to/your/cann-9.2.3/set_env.sh
python3 -m ais_bench \
  --model /path/to/om/groundingdino_swinb_832x1344-fp16-baseline.om \
  --warmup_count 3 --loop 10 --pure_data_type zero \
  --output results/benchmark/baseline
python3 -m ais_bench \
  --model /path/to/om/groundingdino_swinb_832x1344-fp16-fmsda.om \
  --warmup_count 3 --loop 10 --pure_data_type zero \
  --output results/benchmark/fmsda
```

比较日志中的 NPU compute time；竖图换用对应 OM。自动构造的输入只用于测速，不用于评估检测精度。

参数说明：

- `--model`：待测速的 OM 文件。
- `--warmup_count`：预热次数，当前为 3。
- `--loop`：正式计时次数，当前为 10。
- `--pure_data_type zero`：让 ais_bench 自动构造零输入，不需要提供 `--input`。
- `--output`：ais_bench 日志和结果的保存目录。

### COCO AP

`scripts/eval_coco.py` 按官方 `demo/test_ap_on_coco.py` 的口径评测 COCO val2017 全部 5000 张图：使用 80 类统一提示词、类别 token 概率平均、全局 top-300 和 `pycocotools` bbox AP。横图、竖图两份 OM 同时加载，根据图片方向选择对应模型，逐张串行推理。

板卡评测命令：

```bash
source /path/to/your/cann-9.2.3/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=/path/to/custom_opp_923/vendors/customize
export LD_LIBRARY_PATH=${ASCEND_CUSTOM_OPP_PATH}/op_api/lib:${LD_LIBRARY_PATH}

python3 scripts/eval_coco.py \
  --model-landscape /path/to/om/groundingdino_swinb_832x1344-fp16-fmsda.om \
  --model-portrait /path/to/om/groundingdino_swinb_1344x832-fp16-fmsda.om \
  --image-dir /path/to/coco/images/val2017 \
  --annotations /path/to/coco/annotations/instances_val2017.json \
  --bert-dir /path/to/bert-base-uncased \
  --num-images 5000 \
  --output results/coco_val2017_fmsda.json
```

参数说明：

- `--model-landscape`、`--model-portrait`：横图和竖图的 F-MSDA OM 路径。
- `--image-dir`：COCO val2017 图片目录。
- `--annotations`：对应的 `instances_val2017.json` 标注文件。
- `--bert-dir`：与导出一致的本地 tokenizer 目录。
- `--num-images 5000`：评测 val2017 全部 5000 张图片。
- `--output`：保存预测与 AP 指标的 JSON 路径，同时生成同名 `.coco.log` 评测日志。

## 源码结构

```text
GroundingDINO/
├── groundingdino/                     # 模型、配置和通用工具
│   ├── config/                        # Swin-B 模型配置
│   ├── models/                        # 模型、Swin backbone 和 MSDA 前向
│   └── util/                          # 模型导出与文本处理依赖
├── demo/                              # 板卡图片推理 Demo
│   ├── inference_on_a_image.py        # 图片 + 提示词 → PyACL OM 推理
│   ├── acl_runtime.py                 # ACL 模型加载、执行和资源释放
│   ├── processing.py                  # 图像预处理、文本输入和框解码
│   └── assets/                        # Demo 输入图片与板卡检测结果
├── scripts/                           # ONNX 导出和板卡评测脚本
│   ├── export_onnx.py                 # 固定画布和文本长度导出 ONNX
│   ├── _onnx_export.py                # ONNX 兼容处理和静态检查
│   └── eval_coco.py                   # 双 OM 常驻的 COCO 全集 AP 评测
├── ascend_ops/MsDeformAttn310B/       # MsDeformAttn310B 自定义算子
│   ├── build.sh                       # Ascend C 算子编译与 OPP 安装
│   ├── ms_deform_attn_310b_host.cpp   # Host 算子与 tiling
│   ├── ms_deform_attn_310b_kernel.cpp # Ascend C kernel
│   └── scripts/
│       ├── rewrite_onnx_msda.py       # GridSample MSDA → 自定义节点
│       └── gen_msda_unit.py           # 算子参考输入生成
└── requirements.txt                  # 导出、Demo 和 AP 评测依赖
```
