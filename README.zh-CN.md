# CoopER

**简体中文** | [English](README.md)

[项目仓库](https://github.com/WeiChangc/CoopER)

CoopER 用多尺度结构专家和小波子带专家协作完成低剂量 CT 恢复。本目录对应论文的**频域差分正式版**，模型有 9,120,610 个参数。输入相邻三张 CT 切片，输出中心层的恢复图像，可在未提供配对参考时逐卷推理。

本目录可独立复制。以下命令均在本 README 所在目录运行，相对路径均以此目录为基准。仓库提供代码和配置。使用者需自行准备数据；可从头训练，或将兼容的正式检查点放到 `outputs/training/CoopER/best.pt`。

## 环境与快速检查

参考环境为 Python 3.11、PyTorch 2.14.0+cu126、NumPy 2.4.6、SciPy 1.17.1、scikit-image 0.26.0。请先安装与设备匹配的 PyTorch，再安装依赖。官方实验使用单张 RTX 4090。DICOM 读取、投影域仿真和论文图表使用同一依赖清单；仿真需要能运行 FP_CUDA / FBP_CUDA 的 ASTRA（实验版 2.5.0）。压缩 DICOM 另需与其传输语法匹配的 pydicom 解码器。

```powershell
python -m pip install -r requirement.txt
python -X utf8 test/smoke.py --device cuda
```

快速检查自动创建一个临时合成 HU 体积，运行一次含六对 BT 和结构读出损失的更新，读回最优检查点，再分别验证有参考评分和无参考整卷推理。可传 `--device cpu`。

## 预训练权重

正式检查点 `best.pt`（约 104.6 MiB，第 184,000 步，SHA256 `e474e72e54fe1e478959e318a1db78920bec13e8bd9b532943bcea35fee145cb`）不纳入 git 追踪（超过 GitHub 单文件 100 MB 限制）。请从 [GitHub Releases](https://github.com/WeiChangc/CoopER/releases/latest) 下载 `best.pt`，放到 `outputs/training/CoopER/best.pt` 后即可直接复现实验；可用 `sha256sum`（Linux/macOS）或 `Get-FileHash`（Windows）校验。

## 数据与预处理

**Mayo2016。** 正式实验使用 1 mm 层厚、0.8 mm 层间距、B30f 软核重建。将各患者按层组织的同一全剂量 DICOM 序列放在 `data/raw/Mayo2016/L067_1_Soft/` 等目录，目录模板可用 `--source-template` 更改。下面两条命令分别生成训练/验证数据和留出患者的十二剂量测试数据。

```powershell
python -X utf8 data_preprocess/simulate.py --config configs/preprocess/train.json
python -X utf8 data_preprocess/simulate.py --config configs/preprocess/l506.json
```

以原始 NDCT 为 (x)，无额外加噪的 FBP 重建为 (r)，投影域计数扰动反投影得到 (n_d)。缓存保存 (x)、(x+n_d) 和配套的 (r)。数据加载时在 HU 域构造 (r+n_d)，随后裁剪至 [−1024,3072] HU，并按 ((HU-1024)/2048) 归一化。训练的四个视图依次为 (r)、40%、25%、5% 剂量的 (r+n_d)，均恢复到 (x)。投影前用于计算衰减的范围为 [−1000,3072] HU。

| 用途 | 病例 | `data/processed/` 下的目录 |
|---|---|---|
| 训练 | L067、L096、L109、L143、L192、L286、L291、L310 | `Mayo2016_fixed_dose_v1` 与 `Mayo2016_fixed_dose_fbp_reference_v1` |
| 选模 | L333 | 同上 |
| 源域留出 | L506 | `Mayo2016_L506_multidose_v1` 与 `L506_fbp_v1` |
| 外部配对测试 | Mayo2020 十例，C016 纳入主队列，C030 单列校准 | `Mayo2020_LDCT_B50f_1p5mm_v1` |

也可使用已有处理缓存，按上表放置，或在配置中填写自己的绝对路径。仿真缓存的 `meta.json` 列出各状态对应的文件，患者目录下的数组均为 [Z,H,W] HU 数组。已有旧缓存可保留原文件名。FBP 伴随目录下每位患者有 `fbp_reference_hu.npy`。

**Mayo2020。** 使用胸部 B50f、1.5 mm、官方 10% 低剂量与对应的常规剂量图。以下示例约定每位患者的已配准序列分别在 `full/` 和 `low/` 下，可用模板适配其他布局。示例同时转换 C030，供单切片校准使用。

```powershell
python -X utf8 data_preprocess/prepare.py --source-root data/raw/Mayo2020 --output-root data/processed/Mayo2020_LDCT_B50f_1p5mm_v1 --patients C012 C016 C021 C030 C052 C077 C081 C099 C111 C121 C128 --full-template "{patient}/full" --low-template "{patient}/low"
```

## 训练与推理

```powershell
python -X utf8 scripts/train.py --config configs/training/cooper.json --output outputs/training/CoopER
```

8 例共 4,800 个中心层位置，每个 epoch 无放回打乱。每步取两个位置，各位置的四个视图共享 128×128 随机裁剪、直角旋转和水平翻转。训练 80 epochs（192,000 次更新），AdamW，学习率由 2×10⁻⁴ 余弦退火至 10⁻⁵，权重衰减为 0，梯度裁剪为 1，FP32，种子 3407。辅助监督前 200 步关闭，随后 5,800 步线性升权；BT 和结构读出最终权重为 0.0002 和 0.01。每 4,000 步按 L333 三档有噪输入的平均 PSNR 选 `best.pt`。续训在同一命令末尾加 `--resume outputs/training/CoopER/last.pt`。

**对自己的体积推理。** 输入为按层排序的三维 HU 浮点数组，H、W 至少为 32 且均为 8 的倍数。脚本自动组装三邻层，端点重复最近层，输出与输入同形的 float32 HU 体积。可用 `--checkpoint` 指定项目训练脚本生成的其他检查点。

```powershell
python -X utf8 scripts/infer.py --input data/processed/Mayo2020_LDCT_B50f_1p5mm_v1/C030/low_hu.npy --output outputs/predictions/C030_hu.npy
```

**复现配对指标。** 以下命令分别运行，准备哪个数据集即可测试哪个。全图 PSNR、SSIM、RMSE 和 HFEN 使用 [−1024,3072] HU 评价窗。逐图指标、剂量/病例汇总及进度位于 `outputs/evaluation/CoopER/<数据集>/`。论文中 L506 对十二档剂量等权，Mayo2020 先求病例内切片均值，再对十例等权。原实验的平均 PSNR 分别为 45.886 dB 和 36.66 dB，检查点在第 184,000 步取得。

```powershell
python -X utf8 test/evaluation/evaluate.py --config configs/evaluation/cooper.json --dataset L506 --resume
python -X utf8 test/evaluation/evaluate.py --config configs/evaluation/cooper.json --dataset Mayo2020 --resume
```

## 消融、表征与单切片适应

**四项消融。** 先完成正式版的 L506 评分。下例从头训练去 BT 模型，随后测试 L506 并汇总；`--variant` 也接受 `o2-bottleneck`、`no-stem` 和 `mse-only`。Mayo2020 的跨患者消融先运行正式版导出，再测试四个已训练的变体。

```powershell
python -X utf8 scripts/run_cooper_ablations.py run --variant no-bt
python -X utf8 test/evaluation/predict_chest_external.py --models cooper --include-c030
python -X utf8 test/evaluation/ablation_chest_external.py
```

**结构与频带机制。** 以下步骤使用已生成的 L506 全卷，先提取机制评估所用的中心层与真实邻层，再生成三档剂量 × 两次独立采样。先按下方 CQ500 预处理说明，将 149、323 的参考卷转换到 CQ500_reference_v1。结构分析从全图前向的深层特征读取对应区域。每例均匀抽取 48 个中心层，每层最多选四个 64×64 体内区块。CKA 按切片合并入选位置；检索在同一区块的 256 个原生位置上双向进行。

```powershell
python -X utf8 data_preprocess/simulate.py --config configs/preprocess/cq500_mechanism.json
python -X utf8 data_preprocess/generate_views.py --config configs/preprocess/independent_views.json
python -X utf8 test/mechanism/dose_realizations.py
python -X utf8 test/mechanism/structure_cka_tsne.py collect --patients L506 149 323
python -X utf8 test/mechanism/structure_cka_tsne.py retrieve --patients L506 149 323
```

完成 `collect` 后可运行同一入口的 `embed` 生成残差嵌入，或在四组消融训练完成后运行 `ablations` 比较同一批图块。逐子带增益置一、论文提示图和特征立方体的入口如下。最后一步读取前一步的浮点张量。

```powershell
python -X utf8 test/mechanism/export_gain_maps.py
python -X utf8 test/mechanism/export_features.py
python -X utf8 test/mechanism/render_feature_stacks.py
```

**Mayo2020 单切片适应。** 先运行上面的 `test/evaluation/predict_chest_external.py` 以保存冻结预测。以下命令用 C030 中心层监督更新，比较仅开放增益幅度、仅开放 DGE、同时开放两者三组。主要汇总排除与支持样本共用输入层位的中心层。

```powershell
python -X utf8 test/evaluation/calibrate_chest_intra.py --steps 1000 --out outputs/adaptation/CoopER_C030_single_slice
```

**CQ500 与 LUNA16。** CQ500 的十例与所选序列见 `data/manifests/mechanism_cq500.json`。将所列序列整理为各患者的 `full/` 后，以下命令生成参考与两次独立模拟，先导出冻结模型，再用一例的一张 10% 剂量切片校准 DGE 和幅度。LUNA16 使用公开 subset0 原始 MHD/RAW、annotations.csv（放在 `data/raw/LUNA16/`）、以及 L067 的已生成源域缓存，分别执行 `python test/evaluation/calibrate_unpaired_proxy.py prepare` 和 `python test/evaluation/calibrate_unpaired_proxy.py cooper`。它输出代理训练对、噪声谱和病例定性预测。

```powershell
python -X utf8 data_preprocess/prepare.py --source-root data/raw/CQ500 --output-root data/processed/CQ500_reference_v1 --patients 2 57 121 149 323 193 248 283 347 384 431 490
python -X utf8 data_preprocess/simulate.py --config configs/preprocess/cq500_draw1.json
python -X utf8 data_preprocess/simulate.py --config configs/preprocess/cq500_draw2.json
python -X utf8 test/evaluation/predict_brain.py --models cooper
python -X utf8 test/evaluation/calibrate_brain.py infer
```

## 基线模型的改动

论文 Table X 披露了对对比方法所做的改动。所有方法均以相邻三层为输入并恢复中心层。初始学习率除 Restormer 为 3×10⁻⁴ 外，其余均为 2×10⁻⁴，均在 80 轮内按余弦退火降至 10⁻⁵；所有模型在训练后期均已收敛。

| 方法 | 基础通道 | 输入/输出适配 | 训练损失 |
|---|---|---|---|
| DenoMamba | 22 | 3 通道输入，中心层残差 | Pixel L1 |
| Restormer | 30 | 3 通道输入，1 通道残差头 | Pixel L1 |
| AMIR | 28 | 3 通道输入，1 通道残差头 | Pixel L1 + 路由均衡 |
| MoCE-IR | 30 | 3 通道输入，1 通道残差头 | 像素与频域 L1 + 路由均衡 |
| AdaIR | 30 | 3 通道输入，1 通道残差头 | Pixel L1 |
| WFTUNet | 20 | 可学习 1 × 1（3→1），初始化为选择中心层 | 末级 Charbonnier + 0.001 × 边缘损失 |

## 源码导航

| 位置 | 用途 |
|---|---|
| [src/model.py](src/model.py)、[src/spectral.py](src/spectral.py) | 统计 stem、结构编码器、WSED、以 O−A 为输入的频域 DGE |
| [src/dataset.py](src/dataset.py)、[src/loss.py](src/loss.py) | 三邻层四视图、共享增强、恢复 MSE、逐图六对 BT 与结构读出监督 |
| [tools/tensors.py](tools/tensors.py)、[tools/projection.py](tools/projection.py) | Haar 分解与逆变换、七张统计提示、通道互相关、投影与噪声模型 |
| [scripts/train.py](scripts/train.py)、[tools/training.py](tools/training.py) | 训练入口、无放回采样、余弦调度与梯度更新 |
| [tools/evaluation.py](tools/evaluation.py)、[tools/metrics.py](tools/metrics.py) | 验证选模、配对评分及分组汇总 |
| [test/mechanism](test/mechanism)、[configs](configs) | 论文机制实验及冻结的实验配置 |
| [test/evaluation](test/evaluation)、[test/performance](test/performance) | 配对评测与单切片校准、推理时延与 FLOPs 统计 |

Mayo2020 主队列共 3,506 对切片，按患者等权。C030 的 303 对单独用于校准分析。


## 单模型推理、校准与开销

C030、CQ500 的校准后比较使用 [−1000,2000] HU 窗，按全图计算 PSNR、SSIM 和归一化 RMSE。运行 C030 校准前，先按上文用 `--include-c030` 导出该例。CQ500 仅使用患者 2 的第一份 10% 剂量实现的中心层校准一次，再在本例其余层及其余九例上推理。消融对照复用相同校准切片与预算。

```powershell
python test/evaluation/score_chest_calibration.py
python test/evaluation/score_brain.py --protocol project
python test/evaluation/calibrate_brain.py score
python test/evaluation/calibrate_brain_controls.py infer
python test/evaluation/calibrate_brain_controls.py score
```

低入射光子数的定性实验使用 CQ500-193 的两次独立 10% 剂量采样。比较同一层在常规和降低入射光子数下的输入、输出与增益。

```powershell
python data_preprocess/simulate.py --config configs/preprocess/cq500_low_fluence_draw1.json
python data_preprocess/simulate.py --config configs/preprocess/cq500_low_fluence_draw2.json
python test/evaluation/predict_brain.py --low-fluence
```

完成 CoopER 的 L506 配对评价后，可运行 `python test/performance/inference_profile.py` 导出图像并测量推理时间，再运行 `python test/performance/count_flops.py` 统计前向运算量。部署与校准均只需本仓库的 CoopER 实现。
