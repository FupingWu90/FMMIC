# UK Biobank study: independent and multi-task learning

Code of the UK Biobank (UKBB) experiments (Secs. 3.3 and 6 of the paper): prediction of genetic sex, age, HbA1c,
glucose, body mass index and systolic blood pressure from retinal fundus images.

| Path | Purpose |
|---|---|
| `CAGrad_Main.py`, `CAGrad_Trainer.py`, `Network.py`, `dataset.py`, `evaluation.py` | multi-task learning with a shared encoder and one linear head per target (CAGrad, PCGrad) |
| `single_task/` | independent learning: one model per target (`Common_Main.py`), and the data preparation (`DataPrepare.py`) |
| `tools/collect_results.py` | collects the results; for independent learning it selects the encoder learning rate on the validation set |
| `tools/select_mtl_lr.py` | selects the encoder learning rate of multi-task SFT on the validation set |
| `tools/trivial_baseline.py` | trivial predictor (majority class for sex, training-set median for the regression targets) |
| `models_vit.py`, `util/`, `retizero/`, `Backbones/` | model code of RETFound, RetiZero, SAM and DINO |

## Data and weights

- `$FMMIC_UKBB/<size>/{train,vali,test}/` holds one file per participant with the left and right image as normalized
  tensors and the targets; `<size>` is 224, and 518 for DINOv2 ViT-B/14. The files are written by
  `single_task/DataPrepare.py` from images pre-processed with AutoMorph and the tables of the targets
  (`--Data_Path`, `--Excel_Path_*`). Participants are split into training, validation and test sets in a 6:1:3 ratio in
  the order of the participant table.
- `$FMMIC_CKPT` holds `RETFound/RETFound_cfp_weights.pth`, `RetiZero/RetiZero.pth` and, for DINOv3, `DINOv3/dinov3`
  (a copy of the DINOv3 repository) and `DINOv3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`. The weights of
  DenseNet-121 and DINOv2 ViT-B/14 are downloaded from the timm hub.
- UKBB data are available from UK Biobank on application and are not part of this repository.

## Protocol

Models are trained on the left-eye images for 15,000 iterations with AdamW and evaluated on both eyes. Each training
image is rotated by a random multiple of 90 degrees, flipped horizontally and flipped vertically, each with a
probability of 0.5. The heads use a learning rate of 1e-3 that is multiplied by 0.9 every 200 iterations. Sex is trained
with the binary cross-entropy loss and the regression targets with the smooth L1 loss; in multi-task learning the six
losses have equal weights. The batch size is 64, and 32 for DINOv2 ViT-B/14 except under LP and under LoRA with
independent learning; it is set by the scripts. The validation set is evaluated during training, and the checkpoint
kept is the one selected on the validation metric (macro-F1 for sex, mean absolute error for the regression targets;
in multi-task learning, the sum over the tasks of the relative improvements).

`--backbone` is `densenet121`, `dino2_base`, `retfound`, `retizero` (with `lora` only) or `dinov3`;
`--backbone_update` is

| Value | Strategy |
|---|---|
| `fz` | linear probing (independent learning only) |
| `ft` | supervised fine-tuning: constant encoder learning rate, head trained jointly |
| `lora` | LoRA (rank 8, scaling factor 16, dropout 0.1) in the query-key-value projections of the ViTs and in the convolutions of DenseNet-121; LoRA parameters and heads with a learning rate of 1e-3 |
| `scratch` | training from scratch (random initialization) |

## Running

```bash
# independent learning: one target per run (Sex, Age, HbA1c, glucose, bmi, SBP), started inside single_task/
cd single_task
python Common_Main.py --task_name Sex --backbone dino2_base --backbone_update ft --bb_lr 1e-5 \
    --total_Iter_Num 15000 --Train_Data L --random_seeds 0
python Common_Main.py --task_name Sex --backbone dino2_base --backbone_update lora --bb_lr 1e-3 \
    --total_Iter_Num 15000 --Train_Data L --random_seeds 0
python Common_Main.py --task_name Sex --backbone dino2_base --backbone_update fz \
    --total_Iter_Num 15000 --Train_Data L --random_seeds 0

# multi-task learning (targets 0 4 5 6 7 8 = sex, age, HbA1c, glucose, BMI, SBP), started in this folder
cd ..
python CAGrad_Main.py --task_id_list 0 4 5 6 7 8 --method cagrad --backbone dino2_base --backbone_update lora \
    --bb_lr 1e-3 --Iter_Num 15000 --Train_Data L --random_seeds 0
python CAGrad_Main.py --task_id_list 0 4 5 6 7 8 --method pcgrad --backbone dino2_base --backbone_update ft \
    --job_array_id 1 --Iter_Num 15000 --Train_Data L --random_seeds 0
```

For SFT the encoder learning rate is taken from {1e-3, 1e-4, 1e-5, 1e-6} for DenseNet-121 and from
{1e-4, 1e-5, 1e-6, 1e-7} for the ViTs. In `CAGrad_Main.py` the value is chosen with `--job_array_id` (0 to 3, position
in the list); in `single_task/Common_Main.py` it is given with `--bb_lr`, or a job-array index selects the target and the
learning rate (see the end of the script). Results are written below the folder from which a script is started; a
finished run is skipped and an interrupted run continues from its checkpoint. The weights of the selected checkpoint
(`model_param.pkl`) and the last checkpoint stay in the folder of the run and can be deleted once the run has
finished. The number of data-loading processes can be set with the environment variable `UKBB_WORKERS`.

## Results

```bash
python tools/collect_results.py --root single_task --update ft      # independent learning: fz, ft, lora, scratch
python tools/collect_results.py --mtl_root . --update lora          # multi-task learning: ft, lora, scratch
python tools/select_mtl_lr.py --mtl_root .                          # multi-task SFT: selection of the learning rate
python tools/trivial_baseline.py --data_root $FMMIC_UKBB/224
```

For independent SFT, `collect_results.py` selects the encoder learning rate by the validation metric (macro-F1 for sex,
mean absolute error for the regression targets) and prints the test results of the selected run. For multi-task SFT,
`select_mtl_lr.py` compares the learning rates by the criterion that also selects the checkpoint during training, the
sum over the six tasks of the relative improvements of the validation metric. These scripts give the entries of Table 3
and SM Table 30.
