# FMMIC

Code for the paper **"Benchmarking the Transferability of Vision Foundation Models to Medical Image Classification"**
(see paper: [arXiv:2612.25528](https://arxiv.org/abs/2612.25528); an earlier version is available as [arXiv:2501.14685](https://arxiv.org/abs/2501.14685)).

The study evaluates vision foundation models (VFMs) that were pre-trained on non-medical images for medical image
classification under three learning paradigms. Each paradigm has its own folder with its own README.

| Folder | Part of the paper | Content |
|---|---|---|
| [`SFT/`](SFT) | Supervised benchmark (Secs. 3.1 and 4) | 16 models (6 CNNs, 10 ViTs) on 20 datasets (12 MedMNIST, 8 MedIMeta) under linear probing (LP) and supervised fine-tuning (SFT); two medical foundation models and two resolution controls with the same pipeline; tables and statistics |
| [`SSL/`](SSL) | Pseudo-labeling study (Secs. 3.2 and 5) | DenseNet-121 and DINOv2 ViT-B/14 on nine MedMNIST datasets with 10 to 50 labeled samples per class: LP, SFT, Naive-SFT and LoRA, each with and without pseudo-labeling |
| [`MTL/`](MTL) | UK Biobank study (Secs. 3.3 and 6) | Prediction of six clinical indices from retinal fundus images: independent (single-task) learning and multi-task learning with CAGrad and PCGrad; training from scratch, LP, SFT and LoRA |

## Requirements

Python 3.11 with the packages of [`requirements.txt`](requirements.txt):

```bash
pip install -r requirements.txt
```

The supervised benchmark was run with PyTorch 2.5.1, timm 1.0.11 and peft 0.13.2, each run on a single GPU with 24 GB of
memory. The pseudo-labeling runs that fine-tune DINOv2 ViT-B/14 at 518 x 518 pixels can need more than 24 GB. The code of
`MTL/` was run with timm 1.0.31 and PyTorch 2.6 or later.

## Data and pre-trained weights

The scripts read their folders from environment variables (each of them can also be given on the command line where the
script has the corresponding argument).

| Variable | Used by | Content |
|---|---|---|
| `FMMIC_MEDMNIST` | `SFT/`, `SSL/` | the 224 x 224 files of MedMNIST+ (`pathmnist_224.npz`, `dermamnist_224.npz`, ...), available from <https://zenodo.org/records/10519652> |
| `FMMIC_MEDIMETA` | `SFT/` | one folder per MedIMeta dataset (`aml`, `dr_uwf`, `fundus`, `glaucoma`, `mammo_calc`, `mammo_mass`, `skinl_derm`, `skinl_photo`), each with `images.hdf5`, `task_labels/` and `splits/` as released by MedIMeta |
| `FMMIC_CKPT` | `SFT/`, `MTL/` | pre-trained weights that are not downloaded automatically (see the READMEs of the folders) |
| `FMMIC_UKBB` | `MTL/` | pre-processed UK Biobank fundus images (see [`MTL/README.md`](MTL/README.md)) |
| `HF_HOME` | all | cache of the timm / Hugging Face hub, into which the pre-trained weights of the timm models are downloaded |

The UK Biobank data cannot be redistributed; access is granted by UK Biobank on application.

## Quick start

```bash
# supervised benchmark: all runs of one model on one dataset, then the tables
cd SFT
python run_pair.py --dataset DermaMNIST --backbone dino2_base
python collect_results.py --root runs --out results.json
python summarize.py --records results.json --out summary      # needs all 16 models on all 20 datasets

# pseudo-labeling study: PL_SFT with 10 labeled samples per class, then the validation-based selection
cd ../SSL
for lr in 1e-4 1e-5 1e-6; do
  python Common_Main.py --dataname DermaMNIST --train_num_per_cls 10 --backbone dino2_base --backbone_update semi_sft \
      --bb_lr $lr --total_Iter_Num 10000 --random_seeds 0 1 2
done
python select_lr.py --root . --out ssl_summary.csv

# UK Biobank: multi-task LoRA with CAGrad
cd ../MTL
python CAGrad_Main.py --task_id_list 0 4 5 6 7 8 --method cagrad --backbone dino2_base --backbone_update lora \
    --bb_lr 1e-3 --Iter_Num 15000 --Train_Data L --random_seeds 0
```

## Which script produces which result

| Result | Script |
|---|---|
| Table 1 (overall results), Table 2 and SM Table 26 (grouped analysis), SM Table 3 (selected learning rates), SM Tables 4 to 23 (per dataset), SM Table 25 (mean ranks), SM Table 27 (resolution controls), SM Table 28 (balanced accuracy, minority-class recall, calibration), SM Table 31 (medical foundation models) | `SFT/run_pair.py`, `SFT/run_lp_multi.py`, `SFT/collect_results.py`, `SFT/summarize.py` |
| SM Figs. 28 to 35 (pseudo-labeling study), SM Table 29 (coverage and precision of the pseudo-labels) | `SSL/Common_Main.py`, `SSL/select_lr.py` |
| Table 3 and SM Table 30 (UK Biobank) | `MTL/single_task/Common_Main.py`, `MTL/CAGrad_Main.py`, `MTL/tools/collect_results.py`, `MTL/tools/select_mtl_lr.py`, `MTL/tools/trivial_baseline.py` |

## Citation

If you use this code, please cite the paper ([arXiv:2612.25528](https://arxiv.org/abs/2612.25528)) and ([arXiv:2501.14685](https://arxiv.org/abs/2501.14685)):

```bash
Fuping Wu, Xi Jia, Rima Mustafa, Mateusz C. Florkow, Tobias H. Dovmark, Jiahua Li, David Preiss, Katherine R. Bull, Jemma C. Hopewell, Joanna M. M. Howson, Thomas E. Nichols, Bartlomiej W. Papiez, 2026. Benchmarking the Transferability of Vision Foundation Models to Medical Image Classification. arXiv preprint arXiv:2612.25528.
```
and
```bash
Wu, F. and Papiez, B.W., 2025. Rethinking foundation models for medical image classification through a benchmark study on medmnist. arXiv preprint arXiv:2501.14685.
```

## Acknowledgement

This work is inspired by [Rethinking model prototyping through the MedMNIST+ dataset collection](https://www.nature.com/articles/s41598-025-92156-9).
`MTL/` includes code released with RETFound (`models_vit.py`, `util/`) and RetiZero (`retizero/`) and the min-norm solver
of "Multi-Task Learning as Multi-Objective Optimization" (`min_norm_solvers.py`); the CAGrad and PCGrad updates in
`CAGrad_Trainer.py` follow the reference implementations. `Backbones/` in `SSL/` and `MTL/` holds model code released
with Segment Anything and DINO. These files remain under the licenses of their sources.

## License

MIT, see [`LICENSE`](LICENSE).
