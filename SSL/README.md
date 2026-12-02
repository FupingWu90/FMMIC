# Pseudo-labeling study

Code of the semi-supervised study (Secs. 3.2 and 5 of the paper): DenseNet-121 and DINOv2 ViT-B/14 on nine MedMNIST
datasets with 10, 20, 30, 40 and 50 labeled samples per class and three seeds.

| File | Purpose |
|---|---|
| `Common_Main.py` | entry script: builds the model and the data and starts the training |
| `Common_Trainer.py` | optimizers of the strategies, pseudo-labeling, validation and test |
| `dataset.py` | MedMNIST data with the labeled subset and the unlabeled remainder |
| `evaluation.py` | accuracy and AUC |
| `select_lr.py` | selection of the learning rate on the validation accuracy and summary of the test results |

## Strategies

`--backbone_update` selects the strategy.

| Labeled data only | With pseudo-labels | Name in the paper | Parameters that are updated |
|---|---|---|---|
| `lp` | `semi_lp` | LP, PL_LP | linear head (learning rate 1e-3, multiplied by 0.9 every 200 iterations) |
| `sft` | `semi_sft` | SFT, PL_SFT | encoder with the constant learning rate `--bb_lr`; the head stays at its random initialization (`--train_head 1` trains it with the schedule of LP) |
| `naive` | `semi_naive` | Naive-SFT, PL_Naive-SFT | all parameters, including the head, with one optimizer at a learning rate of 1e-3 and the schedule of LP |
| `sft_lora` | `semi_sft_lora` | LoRA, PL_LoRA | LoRA parameters and the head with the learning rate `--bb_lr` and the schedule of LP |
| `scratch` | `semi_scratch` | training from scratch | as `naive`, starting from a random initialization |

- LoRA (rank 8, scaling factor 16, dropout 0.1) is inserted into the query-key-value and output projections and the two
  MLP layers of every transformer block and into the patch embedding of DINOv2 ViT-B/14, and into every convolutional
  layer of the feature extractor of DenseNet-121.
- Pseudo-labeling: in each iteration the current model predicts a batch of unlabeled images. Predictions with a
  maximum probability above 0.9 (for binary tasks, above 0.9 or below 0.1) become hard pseudo-labels and contribute a
  cross-entropy term, whose weight rises linearly from 0 at iteration 1,000 to 1 at iteration 2,000.
- The strategies with labeled data only are trained for 1,000 iterations (`--total_Iter_Num 1000`) and the strategies
  with pseudo-labels with `--total_Iter_Num 10000`.
- The batch size is set by the script: 64 for labeled data only (32 for DINOv2 ViT-B/14 under `sft`, `naive`,
  `scratch` and `sft_lora`) and 32 with pseudo-labels (16 for DINOv2 ViT-B/14 under `semi_sft`, `semi_naive`,
  `semi_scratch` and `semi_sft_lora`).
- DINOv2 ViT-B/14 is run at 518 x 518 pixels (the 224 x 224 images are upsampled); DenseNet-121 at 224 x 224.
- The validation set is evaluated during training, and the checkpoint with the highest validation accuracy is tested.

## Data

The 224 x 224 files of MedMNIST (`<name>_224.npz`) are read from `$FMMIC_MEDMNIST` with the `medmnist` package, which
downloads missing files. The nine datasets of the study are DermaMNIST, PneumoniaMNIST, OrganAMNIST, PathMNIST,
BreastMNIST, OCTMNIST, RetinaMNIST, BloodMNIST and TissueMNIST. The labeled subset is drawn with the seed of the run;
the remaining training images are used without their labels.

## Running

```bash
# labeled data only (1,000 iterations)
python Common_Main.py --dataname DermaMNIST --train_num_per_cls 10 --backbone densenet121 --backbone_update lp \
    --total_Iter_Num 1000 --random_seeds 0 1 2
python Common_Main.py --dataname DermaMNIST --train_num_per_cls 10 --backbone densenet121 --backbone_update naive \
    --total_Iter_Num 1000 --random_seeds 0 1 2
for lr in 1e-4 1e-5 1e-6; do
  python Common_Main.py --dataname DermaMNIST --train_num_per_cls 10 --backbone densenet121 --backbone_update sft \
      --bb_lr $lr --total_Iter_Num 1000 --random_seeds 0 1 2
  python Common_Main.py --dataname DermaMNIST --train_num_per_cls 10 --backbone densenet121 --backbone_update sft_lora \
      --bb_lr $lr --total_Iter_Num 1000 --random_seeds 0 1 2
done

# with pseudo-labels
python Common_Main.py --dataname DermaMNIST --train_num_per_cls 10 --backbone densenet121 --backbone_update semi_lp \
    --total_Iter_Num 10000 --random_seeds 0 1 2
for lr in 1e-4 1e-5 1e-6; do
  python Common_Main.py --dataname DermaMNIST --train_num_per_cls 10 --backbone densenet121 --backbone_update semi_sft \
      --bb_lr $lr --total_Iter_Num 10000 --random_seeds 0 1 2
done
```

`--backbone dino2_base` selects DINOv2 ViT-B/14. With `--job_array_id` the dataset, the number of labeled samples per
class and, for `sft`, `sft_lora` and their pseudo-labeling counterparts, the learning rate are taken from the index of a
job array (0 to 44 for the strategies without a learning-rate grid, 0 to 134 for the others; see the end of
`Common_Main.py`); `train_lr_array/` holds two example job scripts.

Results are written below the folder from which the script is started:

```
<dataset>_224_224/<labeled samples per class>/<backbone>_<strategy>/<bb_lr>_Iter<iterations>/AdamW_lr0.001_0.9_bs<batch size>/seed<k>/
    eval_metrics.npy            validation accuracy and AUC at every evaluation
    test_ndarray.npy            test accuracy and AUC of the selected checkpoint
    predicted_prob.npy, gt.npy  test predictions and labels
    pseudo_label_stats.json     coverage and precision of the pseudo-labels from iteration 2,000 (strategies with pseudo-labels)
    training.log, testout_index.txt, loss_change.npy
```

A finished run is skipped when the script is started again, and an interrupted run continues from its last
checkpoint. The weights of the selected checkpoint (`model_param.pkl`) stay in the folder of the run and can be
deleted once the run has finished.

## Selection of the learning rate and summary

```bash
python select_lr.py --root . --out ssl_summary.csv
```

For `sft`, `sft_lora`, `semi_sft` and `semi_sft_lora` the learning rate with the highest validation accuracy (mean over
the seeds of the best validation accuracy of each run; on ties, the larger value) is selected from {1e-4, 1e-5, 1e-6}.
The file lists, for every dataset, number of labeled samples, backbone and strategy, the selected learning rate and the
mean test accuracy, AUC, macro-F1 and Cohen's Kappa over the seeds (SM Figs. 28 to 35). `pseudo_label_stats.json`
holds the quantities of SM Table 29.
