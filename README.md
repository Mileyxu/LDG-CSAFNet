# LDG-CSAFNet

Training-free, normal-only localisation of weak scratches on reflective aluminium surfaces, using layer-difference-guided cross-scale fusion (LDCF) with fixed random weights, the parameter-free SimAM attention, and position-wise Gaussian modelling with Ledoit–Wolf shrinkage.

## 1. Requirements

- Python 3.10, CUDA-capable GPU (tested on an NVIDIA RTX 4090, 24 GB)

```bash
conda create -n ldg python=3.10 -y
conda activate ldg
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy scipy scikit-learn scikit-image matplotlib tqdm pandas
```

## 2. Repository layout

```
main_ablation_ffm_simam.py   main script (training-free fitting, testing, ablations, figures)
datasets/mvtec.py            MVTec-format data loader (set CLASS_NAMES here)
module/cbam.py               original random-weight gates (used only by --gate random)
evaluate_comment5.py         deployment-threshold analysis, bootstrap CIs, PR curve
summarize_simam.py           multi-seed summary, paired t-tests, Holm correction
run_simam.sh                 five-seed ablation study
run_noldcf.sh                five-seed w/o LDCF baseline
run_fewshot.sh               few-shot experiments (5%–100% of the training images)
```

## 3. Data

All datasets use the MVTec AD folder layout:

```
<data_path>/<class>/train/good/*.png
<data_path>/<class>/test/good/*.png
<data_path>/<class>/test/<defect_type>/*.png
<data_path>/<class>/ground_truth/<defect_type>/*_mask.png
```

The aluminium scratch dataset is the class `scratchv2` (250 defect-free training images; 40 defect-free and 80 defective test images; 1024 × 1024). Select the classes to run by editing `CLASS_NAMES` in `datasets/mvtec.py`, for example

```python
CLASS_NAMES = ['scratchv2']
```

Pass the data root with `--data_path` (default: the path used on our server). Intermediate features are cached under `--save_path` (default `/tmp/mvtec_result`).

## 4. Main result (final model)

```bash
python main_ablation_ffm_simam.py --data_path <data_path> \
  --arch wide_resnet50_2 --feature_dim 200 --embed_mode ldcf --ldcf_variant full \
  --cov_method lw --covariance_mode full --gate simam --arch2 --seed 0 --no_plot
```

`--arch2 --gate simam --ldcf_variant full` is the final model. Each run prints a machine-readable line

```
RESULT,embed_mode,variant,class,seed,img_auroc,pix_auroc,f1,pro,score_ms,e2e_ms
```

Use `--arch resnet50` for the ResNet-50 backbone. The paper reports the mean over seeds 0–4.

## 5. Ablation study (five seeds)

```bash
bash run_simam.sh 0 1 2 3 4      # all ablation variants, appended to results_final.csv
bash run_noldcf.sh 0 1 2 3 4     # w/o LDCF
python summarize_simam.py results_final.csv
```

`summarize_simam.py` reports mean ± std over seeds and paired t-tests against the full model (paired by seed), with Holm–Bonferroni correction. Set `--data_path` inside the scripts if your data root differs.

| Variant | Arguments (added to the final-model command) |
|---|---|
| w/o LDCF | `--arch2_ablate noAB` |
| w/o SimAM | `--ldcf_variant no_csaf` |
| w/o pre-𝒯 / post-𝒯 SimAM | `--ldcf_variant no_channel` / `no_spatial` |
| w/o LDG (constant gate) | `--ldcf_variant no_ldg` |
| w/o FFM | `--ldcf_variant no_ffm` |
| Random CBAM gates | `--gate random` |
| w/o shrinkage | `--cov_method empirical --gmm_reg_covar 0.01` |
| PaDiM baseline | `--embed_mode padim --cov_method empirical --gmm_reg_covar 0.01` |

## 6. Label-free deployment threshold

Hold out 20% of the defect-free training images for calibration, dump the raw scores, and evaluate offline:

```bash
python main_ablation_ffm_simam.py --data_path <data_path> \
  --arch wide_resnet50_2 --feature_dim 200 --embed_mode ldcf --ldcf_variant full \
  --cov_method lw --covariance_mode full --gate simam --arch2 --seed 0 --no_plot \
  --calib_ratio 0.2 --dump_scores
python evaluate_comment5.py --npz <save_path>/scores_dump/<class>_wide_resnet50_2_ldcf_lw_D200.npz \
  --out_dir ./eval_out --calib train-normal --n_boot 1000
```

The deployment threshold is the 99th percentile of the calibration scores; the oracle (max-F1) threshold is reported only as an upper bound. The script also reports operational false alarms, plate-level decisions, bootstrap confidence intervals and the precision–recall curve. Note that each `--dump_scores` run overwrites the npz file of the same class.

## 7. Figures

```bash
# qualitative results (folders without / with zoomed insets)
python main_ablation_ffm_simam.py --data_path <data_path> \
  --arch wide_resnet50_2 --feature_dim 200 --embed_mode ldcf --ldcf_variant full \
  --cov_method lw --covariance_mode full --gate simam --arch2 --seed 0 \
  --inset both --vis_low 50 --save_path ./results

# difference map and gate of the LDCF block (with statistics)
python main_ablation_ffm_simam.py --data_path <data_path> \
  --arch wide_resnet50_2 --feature_dim 200 --embed_mode ldcf --ldcf_variant full \
  --cov_method lw --covariance_mode full --gate simam --arch2 --seed 0 --no_plot \
  --vis_ldg --vis_low 50 --save_path ./results
```

- `--vis_low` / `--vis_pct`: percentiles of all test scores used as the lower / upper bounds of the shared colour scale (display only).
- `--px_per_mm`: draws a 1 mm scale bar (39.8 for the aluminium images at the 224 × 224 input resolution).
- Heat maps share one colour scale per dataset; predicted masks use the F1-optimal threshold.

## 8. Few-shot experiments and timing

```bash
bash run_fewshot.sh 0     # 5%, 10%, 30%, 50%, 100% of the training images, results in results_fewshot.csv

python main_ablation_ffm_simam.py --data_path <data_path> \
  --arch wide_resnet50_2 --feature_dim 200 --embed_mode ldcf --ldcf_variant full \
  --cov_method lw --covariance_mode full --gate simam --arch2 --seed 0 --no_plot --time_infer
```

`--time_infer` measures the per-image GPU latency from the backbone forward pass to the smoothed anomaly map (last column of the RESULT line).

## 9. Notes

- The LDCF convolutions use fixed random weights generated from `--seed`; they are shared between fitting and testing and never trained. Results therefore vary slightly with the seed.
- Preprocessing follows the PaDiM/PatchCore protocol: resize to 256 × 256, then centre-crop to 224 × 224.
- After changing the model configuration, cached test embeddings are kept separately by file name; delete `<save_path>/temp_<arch>/` to force recomputation.
- `--low_simam`, `--energy_ch` and `--add_f3` are explored variants that are not part of the final model.

## Citation

If you use this code or the dataset, please cite our paper (citation to be added upon publication).
