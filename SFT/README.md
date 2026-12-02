# Supervised benchmark: linear probing and supervised fine-tuning

This folder holds the pipeline of the supervised benchmark (Secs. 3.1 and 4 of the paper): 16 models pre-trained on
non-medical images, 20 datasets, linear probing (LP) and supervised fine-tuning (SFT), three seeds.

| File | Purpose |
|---|---|
| `common.py` | models, datasets, data loading, pre-processing, loss, accuracy and AUC |
| `protocol.py` | the settings that depend on the dataset or the model (iterations, input size, batch size) |
| `train.py` | one training run (LP or SFT) |
| `run_pair.py` | all runs of one model on one dataset, including the selection of the encoder learning rate |
| `run_lp_multi.py` | linear probing of several models on one dataset |
| `metrics.py` | metrics computed from the saved test-set probabilities |
| `collect_results.py` | collects the finished runs into one file |
| `summarize.py` | tables and statistical tests |

## Protocol

- A linear head is appended to the pre-trained encoder (one output for binary tasks, 14 outputs for ChestMNIST).
- AdamW, weight decay 0.01, batch size 64 (32 for fine-tuning DINOv2 ViT-B/14 at 518 x 518), no data augmentation.
  The cross-entropy loss is used for multi-class tasks and the binary cross-entropy loss for binary tasks and for the
  multi-label ChestMNIST.
- 5,000 iterations; 15,000 on the five datasets with more than 34,000 training images (TissueMNIST, OCTMNIST,
  PathMNIST, ChestMNIST, OrganAMNIST).
- LP: the encoder is frozen and the head is trained with a learning rate of 1e-3 that is multiplied by 0.9 every 200
  iterations. The batch-normalization layers of the CNNs stay in training mode.
- SFT: the encoder is updated with a constant learning rate `lr_e` and the head is trained jointly with the schedule
  of LP. `lr_e` is taken from {1e-3, 1e-4, 1e-5} for CNNs and from {1e-4, 1e-5, 1e-6} for ViTs.
- The validation set is evaluated every 10% of the iterations and the checkpoint with the highest validation accuracy
  is tested.
- `lr_e` is selected for each model and dataset by the validation accuracy of the first seed (on ties, the larger
  value); the second and third seeds are run with the selected value. The test set is not used for any selection.
- All models use 224 x 224 inputs except the two DINOv2 models, for which the 224 x 224 images are upsampled
  bilinearly to 518 x 518. Images are normalized with the mean and standard deviation released with each checkpoint.
- Mixed precision is used by default (`--amp 0` turns it off).

`--iters`, `--img_size` and `--batch_size` default to 0, which means "as in the paper" (`protocol.py`); an explicit
value overrides the protocol.

## Models

`--backbone` takes the following names (`common.py`). The weights of the 16 non-medical models are downloaded from the
timm hub into `$HF_HOME` (default `$FMMIC_CKPT/TIMM`).

| `--backbone` | Model in the paper | Weights (timm identifier) |
|---|---|---|
| `vgg16` | VGG16 | `vgg16.tv_in1k` |
| `densenet121` | DenseNet-121 | `densenet121.ra_in1k` |
| `Incept_v3` | Inception-v3 | `inception_v3.tv_in1k` |
| `resnet18` | ResNet-18 | `resnet18.a1_in1k` |
| `effi_b4` | EfficientNet-B4 | `efficientnet_b4.ra2_in1k` |
| `InceptResnet_v2` | Inception-ResNet-v2 | `inception_resnet_v2.tf_in1k` |
| `vit_b16` | ViT-B/16 | `vit_base_patch16_224.augreg2_in21k_ft_in1k` |
| `clip_b16` | CLIP ViT-B/16 | `vit_base_patch16_clip_224.laion2b_ft_in12k_in1k` |
| `sam_cls` | SAM-C ViT-B/16 | `vit_base_patch16_224.sam_in1k` |
| `sam_base` | SAM ViT-B/16 | `samvit_base_patch16.sa1b` |
| `eva_clip` | EVA-02 ViT-B/14 | `eva02_base_patch14_224.mim_in22k` |
| `clip_opaif` | OpenAI ViT-B/16 | `vit_base_patch16_clip_quickgelu_224.openai` |
| `dino_base` | DINO ViT-B/16 | `vit_base_patch16_224.dino` |
| `dino_small` | DINO ViT-S/16 | `vit_small_patch16_224.dino` |
| `dino2_base` | DINOv2 ViT-B/14 | `vit_base_patch14_dinov2.lvd142m` |
| `dino2_small` | DINOv2 ViT-S/14 | `vit_small_patch14_dinov2.lvd142m` |
| `biomedclip` | BiomedCLIP ViT-B/16 (medical) | visual encoder of `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` (Hugging Face hub) |
| `medsam` | MedSAM ViT-B/16 (medical) | image encoder of `medsam_vit_b.pth`, placed in `$FMMIC_CKPT/SAM/` |

## Data

- `$FMMIC_MEDMNIST` (or `--medmnist_root`): the 224 x 224 files of the 12 two-dimensional MedMNIST datasets
  (`<name>_224.npz`).
- `$FMMIC_MEDIMETA` (or `--medimeta_root`): one folder per dataset (`aml`, `dr_uwf`, `fundus`, `glaucoma`,
  `mammo_calc`, `mammo_mass`, `skinl_derm`, `skinl_photo`) with `images.hdf5`, `task_labels/` and `splits/`. The task of
  each dataset is listed in `common.MEDIMETA`.

The images of a dataset are held in memory and pre-processed on the GPU.

## Running

```bash
# all runs of one model on one dataset: LP (3 seeds), SFT with the three learning rates (seed 0),
# selection on the validation accuracy, SFT with the selected learning rate (seeds 1 and 2)
python run_pair.py --dataset DermaMNIST --backbone dino2_base

# a single run
python train.py --dataset DermaMNIST --backbone dino2_base --mode sft --lr_e 1e-5 --seed 0
python train.py --dataset DermaMNIST --backbone dino2_base --mode lp --seed 0

# linear probing of several models on one dataset
python run_lp_multi.py --dataset DermaMNIST --backbone vgg16,resnet18,vit_b16
```

The benchmark consists of `run_pair.py` for every dataset in `common.ALL_DATASETS` and every model in
`common.CNNS + common.VITS`. Finished runs are skipped, so a stopped script can be started again. The additional
experiments of the paper use the same scripts:

```bash
python run_pair.py --dataset DermaMNIST --backbone dino2_base --img_size 224     # DINOv2 ViT-B/14 at 224 x 224
python run_lp_multi.py --dataset DermaMNIST --backbone sam_base@1024             # SAM ViT-B/16 at 1024 x 1024, LP
python run_pair.py --dataset DermaMNIST --backbone biomedclip                    # medical foundation models
python run_pair.py --dataset DermaMNIST --backbone medsam
```

Results are written to `--out_root` (default `./runs`, or `$FMMIC_OUT`):

```
runs/<dataset>/<backbone>_<input size>/lp/seed<k>/            result.json, log.txt, test_prob.npy, test_gt.npy,
runs/<dataset>/<backbone>_<input size>/sft_<lr_e>/seed<k>/    val_prob.npy, val_gt.npy
runs/<dataset>/<backbone>_<input size>/selection.json         the selected lr_e and the validation accuracies
```

Models are not saved unless `--save_model 1` is given.

## Tables and statistics

```bash
python collect_results.py --root runs --out results.json
python summarize.py --records results.json --out summary
```

`collect_results.py` recomputes all metrics from the saved test-set probabilities. `summarize.py` needs the runs of
all 16 models on all 20 datasets and writes

- `summary/summary.md`: the overall table (Table 1), the selected learning rates (SM Table 3), mean ranks and numbers
  of datasets ranked first (SM Table 25), the grouped comparisons with paired Wilcoxon signed-rank tests across the 20
  datasets and the Holm adjustment (Table 2, SM Table 26), the gain of SFT over LP by training-set size (Sec. 4.2),
  balanced accuracy, minority-class recall and expected calibration error (SM Table 28) and, if these runs exist, the
  resolution controls (SM Table 27) and the medical foundation models (SM Table 31);
- `summary/per_dataset.csv`: every model on every dataset (SM Tables 4 to 23).

A metric is first averaged over the three seeds of a model on a dataset. Scores of a collection and overall scores
are unweighted means over datasets, and their standard deviations are taken across datasets.
