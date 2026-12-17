# CoopER

**English** | [简体中文](README.zh-CN.md)

[Project repository](https://github.com/WeiChangc/CoopER)

CoopER is a cooperative-expert network for low-dose CT restoration, built from multi-scale structure experts (SEs) and wavelet-subband experts. This directory corresponds to the **frequency-domain residual (official) version** of the paper; the model has 9,120,610 parameters. It takes three adjacent CT slices as input and outputs the restored center slice, supporting volume-wise inference when paired references are unavailable.

This directory is self-contained. All commands below are run from the directory containing this README, and all relative paths are resolved against it. The repository provides code and configurations. Users need to prepare the data themselves; training can be run from scratch, or a compatible official checkpoint can be placed at `outputs/training/CoopER/best.pt` (see [Pretrained checkpoint](#pretrained-checkpoint)).

## Environment and quick check

The reference environment is Python 3.11, PyTorch 2.14.0+cu126, NumPy 2.4.6, SciPy 1.17.1, and scikit-image 0.26.0. Install a device-compatible PyTorch first, then install the remaining dependencies. Official experiments used a single RTX 4090. DICOM reading, projection-domain simulation, and figure generation share the same dependency list; simulation requires ASTRA (version 2.5.0 in our experiments) with FP_CUDA / FBP_CUDA support. Compressed DICOM files additionally require a pydicom decoder matching their transfer syntax.

```powershell
python -m pip install -r requirement.txt
python -X utf8 test/smoke.py --device cuda
```

The quick check creates a temporary synthetic HU volume, runs one update with six BT pairs and the structure-readout loss, reloads the best checkpoint, and then verifies reference-based scoring and reference-free volume inference. Pass `--device cpu` to run on CPU.

## Pretrained checkpoint

The official checkpoint `best.pt` (about 104.6 MiB, step 184,000, SHA256 `e474e72e54fe1e478959e318a1db78920bec13e8bd9b532943bcea35fee145cb`) is not tracked by git (it exceeds GitHub's 100 MB per-file limit). Download `best.pt` from [GitHub Releases](https://github.com/WeiChangc/CoopER/releases/latest) and place it at `outputs/training/CoopER/best.pt` to reproduce the experiments. Verify it with `sha256sum` (Linux/macOS) or `Get-FileHash` (Windows).

## Data and preprocessing

**Mayo2016.** The official experiments use 1 mm slice thickness, 0.8 mm slice spacing, and the B30f soft kernel. Place the slice-ordered full-dose DICOM series of each patient under directories such as `data/raw/Mayo2016/L067_1_Soft/`; the directory template can be changed with `--source-template`. The two commands below generate the training/validation data and the 12-dose test data of the held-out patient.

```powershell
python -X utf8 data_preprocess/simulate.py --config configs/preprocess/train.json
python -X utf8 data_preprocess/simulate.py --config configs/preprocess/l506.json
```

With the original NDCT denoted $x$, the FBP reconstruction without added noise denoted $r$, and the back-projection of projection-domain count perturbations denoted $n_d$, the cache stores $x$, $x+n_d$, and the matching $r$. At load time, $r+n_d$ is formed in the HU domain, then clipped to [−1024, 3072] HU and normalized as $(\mathrm{HU}-1024)/2048$. The four training views are $r$ and $r+n_d$ at 40%, 25%, and 5% dose, all restored to $x$. Attenuation is computed over [−1000, 3072] HU before projection.

| Purpose | Cases | Directories under `data/processed/` |
|---|---|---|
| Training | L067, L096, L109, L143, L192, L286, L291, L310 | `Mayo2016_fixed_dose_v1` and `Mayo2016_fixed_dose_fbp_reference_v1` |
| Model selection | L333 | Same as above |
| Held-out source domain | L506 | `Mayo2016_L506_multidose_v1` and `L506_fbp_v1` |
| External paired test | Ten Mayo2020 cases (C016 in the main cohort, C030 reserved for calibration) | `Mayo2020_LDCT_B50f_1p5mm_v1` |

Existing processed caches can also be used by placing them as listed above, or by specifying their absolute paths in the configurations. The `meta.json` of each simulation cache lists the file for each state, and all arrays in patient directories are [Z, H, W] HU arrays. Legacy caches may keep their original file names. Each patient in the FBP companion directory has an `fbp_reference_hu.npy`.

**Mayo2020.** Use the chest B50f, 1.5 mm scans, with the official 10% low-dose and matched routine-dose images. The examples below assume each patient's registered series are placed under `full/` and `low/`; other layouts can be adapted with templates. The example also converts C030 for the single-slice calibration.

```powershell
python -X utf8 data_preprocess/prepare.py --source-root data/raw/Mayo2020 --output-root data/processed/Mayo2020_LDCT_B50f_1p5mm_v1 --patients C012 C016 C021 C030 C052 C077 C081 C099 C111 C121 C128 --full-template "{patient}/full" --low-template "{patient}/low"
```

## Training and inference

```powershell
python -X utf8 scripts/train.py --config configs/training/cooper.json --output outputs/training/CoopER
```

The eight cases provide 4,800 center-slice locations in total, shuffled without replacement in every epoch. Each step samples two locations, and the four views at each location share the 128×128 random crop, right-angle rotation, and horizontal flip. Training runs for 80 epochs (192,000 updates) with AdamW, with the learning rate cosine-annealed from 2×10⁻⁴ to 10⁻⁵, weight decay 0, gradient clipping 1, FP32, and seed 3407. Auxiliary supervision is disabled for the first 200 steps and then ramped up linearly over 5,800 steps; the final weights of BT and structure readout are 0.0002 and 0.01. Every 4,000 steps, `best.pt` is selected by the mean PSNR over the three noisy inputs of L333. To resume, append `--resume outputs/training/CoopER/last.pt` to the same command.

**Inference on your own volume.** The input is a slice-ordered 3-D float HU array; H and W must be at least 32 and multiples of 8. The script assembles three neighboring slices automatically, repeats the nearest slice at both ends, and outputs a float32 HU volume with the same shape as the input. Use `--checkpoint` to specify another checkpoint produced by the training script.

```powershell
python -X utf8 scripts/infer.py --input data/processed/Mayo2020_LDCT_B50f_1p5mm_v1/C030/low_hu.npy --output outputs/predictions/C030_hu.npy
```

**Reproducing paired metrics.** Run the following commands separately; each dataset can be tested once its data are prepared. Whole-image PSNR, SSIM, RMSE, and HFEN use the [−1024, 3072] HU evaluation window. Per-image metrics, dose/case summaries, and progress are stored under `outputs/evaluation/CoopER/<dataset>/`. In the paper, L506 weights the 12 doses equally, whereas Mayo2020 first averages slices within each case and then weights the ten cases equally. The original experiments obtained mean PSNRs of 45.886 dB and 36.66 dB, respectively, with the checkpoint taken at step 184,000.

```powershell
python -X utf8 test/evaluation/evaluate.py --config configs/evaluation/cooper.json --dataset L506 --resume
python -X utf8 test/evaluation/evaluate.py --config configs/evaluation/cooper.json --dataset Mayo2020 --resume
```

## Ablations, mechanisms, and one-slice adaptation

**Four ablations.** Complete the L506 evaluation of the full model first. The example below trains the NoBT variant from scratch, then evaluates it on L506 and summarizes the results; `--variant` also accepts `o2-bottleneck`, `no-stem`, and `mse-only`. For the cross-case ablations on Mayo2020, first run the full-model export above, then evaluate the four trained variants.

```powershell
python -X utf8 scripts/run_cooper_ablations.py run --variant no-bt
python -X utf8 test/evaluation/predict_chest_external.py --models cooper --include-c030
python -X utf8 test/evaluation/ablation_chest_external.py
```

**Structure and subband mechanisms.** The following steps use the generated full L506 volume: first extract the center slices and true neighboring slices used by the mechanism evaluation, then simulate three dose levels × two independent draws. First convert the reference volumes of 149 and 323 to `CQ500_reference_v1` following the CQ500 preprocessing instructions below. Structural analysis reads the corresponding regions from the deep features of a full-image forward pass. For each case, 48 center slices are sampled uniformly, with at most four 64×64 within-body blocks per slice. CKA pools selected positions per slice, and retrieval is performed bidirectionally over the 256 native positions of the same block.

```powershell
python -X utf8 data_preprocess/simulate.py --config configs/preprocess/cq500_mechanism.json
python -X utf8 data_preprocess/generate_views.py --config configs/preprocess/independent_views.json
python -X utf8 test/mechanism/dose_realizations.py
python -X utf8 test/mechanism/structure_cka_tsne.py collect --patients L506 149 323
python -X utf8 test/mechanism/structure_cka_tsne.py retrieve --patients L506 149 323
```

After `collect`, run `embed` from the same entry point to generate residual embeddings, or run `ablations` after the four ablation models are trained to compare the same blocks. The entry points for setting individual subband gains to one, exporting the paper's prompt maps, and rendering feature cubes are listed below; the last step reads the float tensors written by the previous one.

```powershell
python -X utf8 test/mechanism/export_gain_maps.py
python -X utf8 test/mechanism/export_features.py
python -X utf8 test/mechanism/render_feature_stacks.py
```

**One-slice adaptation on Mayo2020.** First run `test/evaluation/predict_chest_external.py` above to save the frozen predictions. The command below updates using the center slice of C030 and compares three settings: gain amplitude only, DGE only, and both. The main summary excludes center slices that share input slice positions with the support sample.

```powershell
python -X utf8 test/evaluation/calibrate_chest_intra.py --steps 1000 --out outputs/adaptation/CoopER_C030_single_slice
```

**CQ500 and LUNA16.** The ten CQ500 cases and the selected series are listed in `data/manifests/mechanism_cq500.json`. After organizing the listed series into each patient's `full/` directory, the commands below generate the reference and two independent simulations, export the frozen model, and then calibrate the DGEs and amplitude with one 10%-dose slice of one case. LUNA16 uses the public subset0 raw MHD/RAW files, `annotations.csv` (placed under `data/raw/LUNA16/`), and the generated source-domain cache of L067; run `python test/evaluation/calibrate_unpaired_proxy.py prepare` and `python test/evaluation/calibrate_unpaired_proxy.py cooper`, respectively. It outputs the proxy training pairs, noise spectra, and qualitative predictions for the case.

```powershell
python -X utf8 data_preprocess/prepare.py --source-root data/raw/CQ500 --output-root data/processed/CQ500_reference_v1 --patients 2 57 121 149 323 193 248 283 347 384 431 490
python -X utf8 data_preprocess/simulate.py --config configs/preprocess/cq500_draw1.json
python -X utf8 data_preprocess/simulate.py --config configs/preprocess/cq500_draw2.json
python -X utf8 test/evaluation/predict_brain.py --models cooper
python -X utf8 test/evaluation/calibrate_brain.py infer
```

## Baseline adaptations

Table X of the paper discloses the modifications made to the compared methods. All methods take three adjacent slices as input and restore the center slice. The initial learning rate is 2×10⁻⁴ for all methods except Restormer (3×10⁻⁴), and all learning rates are cosine-annealed to 10⁻⁵ within 80 epochs; all models had converged by the end of training.

| Method | Base width | I/O adaptation | Training loss |
|---|---|---|---|
| DenoMamba | 22 | 3-channel input, center-slice residual | Pixel L1 |
| Restormer | 30 | 3-channel input, 1-channel residual head | Pixel L1 |
| AMIR | 28 | 3-channel input, 1-channel residual head | Pixel L1 + routing balance |
| MoCE-IR | 30 | 3-channel input, 1-channel residual head | Pixel and frequency L1 + routing balance |
| AdaIR | 30 | 3-channel input, 1-channel residual head | Pixel L1 |
| WFTUNet | 20 | Learnable 1 × 1 (3→1), initialized to select the center slice | Final-stage Charbonnier + 0.001 × edge loss |

## Source overview

| Location | Purpose |
|---|---|
| [src/model.py](src/model.py), [src/spectral.py](src/spectral.py) | Statistical stem, structure encoder, WSED, and the frequency-domain DGE taking O−A as input |
| [src/dataset.py](src/dataset.py), [src/loss.py](src/loss.py) | Three-slice four-view data, shared augmentation, restoration MSE, per-image six-pair BT and structure-readout supervision |
| [tools/tensors.py](tools/tensors.py), [tools/projection.py](tools/projection.py) | Haar decomposition and its inverse, seven statistical prompt maps, channel cross-correlation, projection and noise models |
| [scripts/train.py](scripts/train.py), [tools/training.py](tools/training.py) | Training entry point, without-replacement sampling, cosine schedule, and gradient updates |
| [tools/evaluation.py](tools/evaluation.py), [tools/metrics.py](tools/metrics.py) | Validation-based model selection, paired scoring, and grouped summaries |
| [test/mechanism](test/mechanism), [configs](configs) | Paper mechanism experiments and frozen experiment configurations |
| [test/evaluation](test/evaluation), [test/performance](test/performance) | Paired evaluation and single-slice calibration; inference latency and FLOPs profiling |

The main Mayo2020 cohort contains 3,506 slice pairs, weighted equally per patient. The 303 pairs of C030 are used separately for the calibration analysis.

## Single-model inference, calibration, and overhead

Calibrated comparisons on C030 and CQ500 use the [−1000, 2000] HU window, computing PSNR, SSIM, and normalized RMSE over the whole image. Before running C030 calibration, export that case with `--include-c030` as described above. For CQ500, calibrate once using the center slice of the first 10%-dose realization of patient 2, then infer on the remaining slices of this case and on the other nine cases. Ablation controls reuse the same calibration slice and budget.

```powershell
python test/evaluation/score_chest_calibration.py
python test/evaluation/score_brain.py --protocol project
python test/evaluation/calibrate_brain.py score
python test/evaluation/calibrate_brain_controls.py infer
python test/evaluation/calibrate_brain_controls.py score
```

The low-fluence qualitative experiment uses two independent 10% dose draws of CQ500-193. It compares the input, output, and gains of the same slice at the standard and reduced incident photon counts.

```powershell
python data_preprocess/simulate.py --config configs/preprocess/cq500_low_fluence_draw1.json
python data_preprocess/simulate.py --config configs/preprocess/cq500_low_fluence_draw2.json
python test/evaluation/predict_brain.py --low-fluence
```

After completing the paired L506 evaluation of CoopER, run `python test/performance/inference_profile.py` to export images and measure inference latency, then run `python test/performance/count_flops.py` to count the forward FLOPs. Both deployment and calibration require only the CoopER implementation in this repository.
