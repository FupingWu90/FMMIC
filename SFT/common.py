# -*- coding:utf-8 -*-
"""Shared definitions of the supervised benchmark (linear probing and supervised fine-tuning).

Protocol (Sec. 3.1.3 of the paper):
  * a linear head on top of the pre-trained encoder (one output for binary tasks, 14 for ChestMNIST);
  * AdamW, weight decay 0.01, batch size 64, no data augmentation; 5,000 iterations, 15,000 on the five largest
    datasets (see protocol.py);
  * head learning rate 1e-3, multiplied by 0.9 every 200 iterations;
  * LP : encoder frozen;   SFT : encoder updated with a constant learning rate lr_e, head trained jointly;
  * validation every 10% of the iteration budget, the checkpoint with the best validation accuracy is tested;
  * lr_e is selected per model and dataset on the validation accuracy of the first seed (run_pair.py).
The images are held in memory and pre-processed on the GPU; mixed precision is used by default (--amp 0 turns it off).
"""
import os, json, math, random
import numpy as np
import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------------------------------- models
CNNS = ['vgg16', 'densenet121', 'Incept_v3', 'resnet18', 'effi_b4', 'InceptResnet_v2']
VITS = ['vit_b16', 'clip_b16', 'sam_cls', 'sam_base', 'eva_clip', 'clip_opaif', 'dino_base', 'dino_small', 'dino2_base', 'dino2_small']
MEDICAL = ['biomedclip', 'medsam']
BACKBONES = {
    'vgg16': 'vgg16.tv_in1k', 'resnet18': 'resnet18.a1_in1k', 'densenet121': 'densenet121.ra_in1k',
    'effi_b4': 'efficientnet_b4.ra2_in1k', 'Incept_v3': 'inception_v3.tv_in1k', 'InceptResnet_v2': 'inception_resnet_v2.tf_in1k',
    'vit_b16': 'vit_base_patch16_224.augreg2_in21k_ft_in1k', 'clip_b16': 'vit_base_patch16_clip_224.laion2b_ft_in12k_in1k',
    'eva_clip': 'eva02_base_patch14_224.mim_in22k', 'clip_opaif': 'vit_base_patch16_clip_quickgelu_224.openai',
    'dino_base': 'vit_base_patch16_224.dino', 'dino_small': 'vit_small_patch16_224.dino',
    'dino2_small': 'vit_small_patch14_dinov2.lvd142m', 'dino2_base': 'vit_base_patch14_dinov2.lvd142m',
    'sam_base': 'samvit_base_patch16.sa1b', 'sam_cls': 'vit_base_patch16_224.sam_in1k',
    # medical FMs evaluated under the same pipeline (weights loaded by build_model)
    'biomedclip': 'vit_base_patch16_224', 'medsam': 'samvit_base_patch16',
}
PAPER_NAME = {
    'vgg16': 'VGG16', 'densenet121': 'DenseNet-121', 'Incept_v3': 'Inception-v3', 'resnet18': 'ResNet-18',
    'effi_b4': 'EfficientNet-B4', 'InceptResnet_v2': 'Inception-ResNet-v2', 'vit_b16': 'ViT-B/16',
    'clip_b16': 'CLIP ViT-B/16', 'sam_cls': 'SAM-C ViT-B/16', 'sam_base': 'SAM ViT-B/16', 'eva_clip': 'EVA-02 ViT-B/14',
    'clip_opaif': 'OpenAI ViT-B/16', 'dino_base': 'DINO ViT-B/16', 'dino_small': 'DINO ViT-S/16',
    'dino2_base': 'DINOv2 ViT-B/14', 'dino2_small': 'DINOv2 ViT-S/14', 'biomedclip': 'BiomedCLIP ViT-B/16', 'medsam': 'MedSAM ViT-B/16',
}
# candidate encoder learning rates of supervised fine-tuning
LR_GRID_CNN = [1e-3, 1e-4, 1e-5]
LR_GRID_VIT = [1e-4, 1e-5, 1e-6]


def lr_grid(backbone):
    return LR_GRID_CNN if backbone in CNNS else LR_GRID_VIT


# --------------------------------------------------------------------------------------------- datasets
MEDMNIST = {'PathMNIST': 9, 'DermaMNIST': 7, 'OCTMNIST': 4, 'PneumoniaMNIST': 2, 'RetinaMNIST': 5, 'BreastMNIST': 2,
            'BloodMNIST': 8, 'TissueMNIST': 8, 'OrganAMNIST': 11, 'OrganCMNIST': 11, 'OrganSMNIST': 11, 'ChestMNIST': 14}
MEDIMETA = {'glaucoma': (2, 'Glaucoma suspect'), 'dr_uwf': (5, 'DR level'), 'aml': (15, 'morphological class'),
            'fundus': (2, 'disease presence'), 'mammo_calc': (2, 'pathology'), 'mammo_mass': (2, 'pathology'),
            'skinl_derm': (15, 'Diagnosis'), 'skinl_photo': (15, 'Diagnosis')}
ALL_DATASETS = list(MEDMNIST) + list(MEDIMETA)


def num_classes(dataset):
    return MEDMNIST[dataset] if dataset in MEDMNIST else MEDIMETA[dataset][0]


def task_type(dataset):
    if dataset == 'ChestMNIST':
        return 'multilabel'
    return 'binary' if num_classes(dataset) == 2 else 'multiclass'


def out_channels(dataset):
    return 1 if task_type(dataset) == 'binary' else num_classes(dataset)


def _to_nhwc_uint8(imgs):
    imgs = np.asarray(imgs)
    if imgs.dtype != np.uint8:
        imgs = imgs.astype(np.uint8)
    if imgs.ndim == 3:
        imgs = imgs[..., None]
    return torch.from_numpy(np.ascontiguousarray(imgs))


def load_medmnist(dataset, root, size=224):
    path = os.path.join(root, '%s_%d.npz' % (dataset.lower(), size)) if size != 28 else os.path.join(root, '%s.npz' % dataset.lower())
    z = np.load(path)  # allow_pickle is False by default
    out = {}
    for split in ('train', 'val', 'test'):
        out[split] = (_to_nhwc_uint8(z[split + '_images']), torch.from_numpy(np.asarray(z[split + '_labels']).astype(np.int64)))
    return out


def medimeta_split_indices(d, split):
    """splits/<split>.txt lists the image files of the split ('images/000123.tiff'); the number is the row of images.hdf5."""
    with open(os.path.join(d, 'splits', split + '.txt')) as fh:
        return np.array([int(os.path.splitext(os.path.basename(l.strip()))[0]) for l in fh if l.strip()], dtype=np.int64)


def medimeta_labels(dataset, root):
    return np.load(os.path.join(root, dataset, 'task_labels', MEDIMETA[dataset][1] + '.npy'))


def load_medimeta(dataset, root):
    """Reads a MedIMeta dataset folder (images.hdf5, task_labels/<task name>.npy, splits/<split>.txt) without the
    medimeta package."""
    import h5py
    d = os.path.join(root, dataset)
    labels = medimeta_labels(dataset, root)
    with h5py.File(os.path.join(d, 'images.hdf5'), 'r') as h5:
        images = h5['images'][...]
    assert len(labels) == len(images), (len(labels), len(images))
    out = {}
    for split in ('train', 'val', 'test'):
        idx = medimeta_split_indices(d, split)
        out[split] = (_to_nhwc_uint8(images[idx]), torch.from_numpy(labels[idx].astype(np.int64)).reshape(len(idx), -1))
    return out


def load_dataset(dataset, medmnist_root, medimeta_root, size=224):
    if dataset in MEDMNIST:
        return load_medmnist(dataset, medmnist_root, size)
    return load_medimeta(dataset, medimeta_root)


# -------------------------------------------------------------------------------------------- utilities
def control_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Preprocess(object):
    """uint8 NHWC batch (CPU) -> normalised float NCHW batch on the GPU; grey images are replicated to three channels;
    bilinear resizing when the model input differs from the image size."""

    def __init__(self, mean, std, out_size, device, pad_to=None):
        self.mean = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.out_size, self.device = out_size, device

    def __call__(self, x):
        x = x.to(self.device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        if x.shape[-1] != self.out_size or x.shape[-2] != self.out_size:
            x = F.interpolate(x, size=(self.out_size, self.out_size), mode='bilinear', align_corners=False)
        return x


def to_prob(logits, ttype):
    logits = logits.float()
    if ttype == 'multiclass':
        return logits.softmax(dim=-1)
    if ttype == 'binary':
        return torch.sigmoid(logits.squeeze(1))
    return torch.sigmoid(logits)


def criterion(logits, labels, ttype):
    logits = logits.float()
    if ttype == 'multiclass':
        return F.cross_entropy(logits, labels.squeeze(1))
    if ttype == 'binary':
        return F.binary_cross_entropy_with_logits(logits.squeeze(1), labels.squeeze(1).float())
    return F.binary_cross_entropy_with_logits(logits, labels.float())


# ---------------------------------------------------------------------------------------------- metrics
def get_acc(y_true, y_score, ttype, threshold=0.5):
    """Accuracy (label-wise mean for the multi-label ChestMNIST)."""
    y_true = np.asarray(y_true).squeeze()
    y_score = np.asarray(y_score)
    if ttype == 'multilabel':
        return float(np.mean([(y_true[:, k] == (y_score[:, k] > threshold)).mean() for k in range(y_true.shape[1])]))
    if ttype == 'binary':
        return float((y_true == (y_score > threshold)).mean())
    return float((y_true == y_score.argmax(-1)).mean())


def get_auc(y_true, y_score, ttype):
    """Macro one-vs-rest AUC; classes without positives (or without negatives) in the evaluated split are skipped."""
    from sklearn.metrics import roc_auc_score
    y_true = np.asarray(y_true).squeeze()
    y_score = np.asarray(y_score)
    if ttype == 'binary':
        return float(roc_auc_score(y_true, y_score)) if 0 < y_true.sum() < len(y_true) else float('nan')
    vals = []
    for k in range(y_score.shape[1]):
        t = y_true[:, k] if ttype == 'multilabel' else (y_true == k).astype(np.int64)
        if 0 < t.sum() < len(t):
            vals.append(roc_auc_score(t, y_score[:, k]))
    return float(np.mean(vals)) if vals else float('nan')


def save_json(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)
