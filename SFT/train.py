# -*- coding:utf-8 -*-
"""One training run of the supervised benchmark (linear probing or supervised fine-tuning).

See common.py for the protocol.  `run_one` is called by run_pair.py; it can also be used from the command line:
    python train.py --dataset DermaMNIST --backbone dino2_base --mode sft --lr_e 1e-5 --seed 0
"""
import os, sys, time, copy, argparse, gc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
from common import (BACKBONES, CNNS, out_channels, task_type, load_dataset, control_seed, Preprocess, to_prob, criterion,
                    get_acc, get_auc, save_json)
from protocol import resolve

CODE_VERSION = '2026-11-19b'   # written into every result.json
OPENAI_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


# ------------------------------------------------------------------------------------------------ model
def build_model(backbone, out_ch, img_size, ckpt_root, pretrained=True):
    """Returns (model, mean, std).  Pre-trained weights come from the timm hub (cache in $HF_HOME) except for the two
    medical FMs: BiomedCLIP (visual trunk of the open_clip checkpoint) and MedSAM (image encoder of medsam_vit_b.pth)."""
    import timm
    card = BACKBONES[backbone]
    if backbone == 'biomedclip':
        from huggingface_hub import hf_hub_download
        model = timm.create_model(card, pretrained=False, num_classes=out_ch)
        f = hf_hub_download('microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224', 'open_clip_pytorch_model.bin')
        sd = torch.load(f, map_location='cpu', weights_only=True)
        sd = {k[len('visual.trunk.'):]: v for k, v in sd.items() if k.startswith('visual.trunk.')}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert set(missing) <= {'head.weight', 'head.bias'} and not unexpected, (missing, unexpected)
        return model, OPENAI_CLIP_MEAN, OPENAI_CLIP_STD
    if backbone == 'medsam':
        from timm.models.vision_transformer_sam import checkpoint_filter_fn
        model = timm.create_model(card, pretrained=False, num_classes=out_ch)
        sd = torch.load(os.path.join(ckpt_root, 'SAM', 'medsam_vit_b.pth'), map_location='cpu', weights_only=True)
        sd = checkpoint_filter_fn(sd, model)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert all(k.startswith('head.') for k in missing) and not unexpected, (missing, unexpected)
        # MedSAM is trained on images scaled to [0, 1] without mean/std normalisation
        return model, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    kwargs = {}
    if backbone.startswith('dino2') and img_size != 518:
        kwargs['img_size'] = img_size          # timm resamples the position embedding of the 518-px checkpoint
    model = timm.create_model(card, pretrained=pretrained, num_classes=out_ch, **kwargs)
    cfg = model.pretrained_cfg
    return model, tuple(cfg['mean']), tuple(cfg['std'])


def split_params(model):
    head_params = list(model.get_classifier().parameters())      # a list, not a generator
    head_ids = set(id(p) for p in head_params)
    enc_params = [p for p in model.parameters() if id(p) not in head_ids]
    assert len(head_params) > 0 and len(enc_params) > 0
    return enc_params, head_params


def final_linear(model):
    """The last linear layer of the model (timm's SAM ViT and VGG wrap it in a ClassifierHead)."""
    clf = model.get_classifier()
    if isinstance(clf, nn.Linear):
        return clf
    assert hasattr(clf, 'fc') and isinstance(clf.fc, nn.Linear), type(clf)
    return clf.fc


def is_deterministic_encoder(model):
    """True if the frozen encoder gives the same features in train() and eval() mode (no BatchNorm, no active dropout)."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            return False
        if isinstance(m, (nn.Dropout, nn.Dropout2d)) and m.p > 0:
            return False
        if m.__class__.__name__ == 'DropPath' and getattr(m, 'drop_prob', 0.0) > 0:
            return False
    return True


# ----------------------------------------------------------------------------------------------- helpers
@torch.no_grad()
def predict(model, images, prep, ttype, amp, bs):
    model.eval()
    out = []
    for i in range(0, images.shape[0], bs):
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            logits = model(prep(images[i:i + bs]))
        out.append(to_prob(logits, ttype).cpu())
    return torch.cat(out).numpy().astype(np.float32)


@torch.no_grad()
def extract_features(model, images, prep, amp, bs):
    model.eval()
    out = []
    for i in range(0, images.shape[0], bs):
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            f = model.forward_head(model.forward_features(prep(images[i:i + bs])), pre_logits=True)
        # copy into compact storage: for ViTs the pooled feature is a view of the full token tensor (B, N, D), and
        # keeping the view would keep every token of every batch on the GPU
        out.append(f.float().clone(memory_format=torch.contiguous_format))
    return torch.cat(out)


def finite_probs(p):
    """Replaces non-finite probabilities (fp16 overflow) so that the metrics can be computed; returns the number of
    affected samples, which is recorded in result.json."""
    bad = ~np.isfinite(p)
    n_bad = int(bad.reshape(len(p), -1).any(axis=1).sum())
    if n_bad:
        p = np.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0)
    return p, n_bad


def eval_bs(img_size):
    return 256 if img_size <= 256 else (32 if img_size <= 600 else 2)


class Log(object):
    def __init__(self, path):
        self.fh = open(path, 'a')

    def __call__(self, msg):
        line = time.strftime('%m-%d %H:%M:%S ') + msg
        print(line, flush=True)
        self.fh.write(line + '\n'); self.fh.flush()


# ------------------------------------------------------------------------------------------------- run
def run_one(cfg, data, device, feat_cache=None):
    """cfg: namespace with dataset, backbone, mode ('lp'|'sft'), lr_e, seed, iters, batch_size, img_size, amp,
    head_lr, lr_decay, lr_decay_iters, num_evals, frozen_head, lp_bn_eval, out_dir, ckpt_root, save_model.
    data: dict split -> (uint8 NHWC tensor, int64 labels).  feat_cache: dict reused across seeds for cached LP."""
    os.makedirs(cfg.out_dir, exist_ok=True)
    res_file = os.path.join(cfg.out_dir, 'result.json')
    if os.path.exists(res_file):
        return None
    gc.collect()                                   # release whatever the previous run of this process left on the GPU
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    log = Log(os.path.join(cfg.out_dir, 'log.txt'))
    ttype, out_ch = task_type(cfg.dataset), out_channels(cfg.dataset)
    control_seed(cfg.seed)
    model, mean, std = build_model(cfg.backbone, out_ch, cfg.img_size, cfg.ckpt_root)
    model = model.to(device)
    is_cnn = cfg.backbone in CNNS
    if is_cnn and cfg.amp:
        model = model.to(memory_format=torch.channels_last)
    prep = Preprocess(mean, std, cfg.img_size, device)
    (xtr, ytr), (xva, yva), (xte, yte) = data['train'], data['val'], data['test']
    ntr = xtr.shape[0]
    bs = min(cfg.batch_size, ntr)
    ipe = ntr // bs                                    # incomplete last batch dropped
    enc_params, head_params = split_params(model)
    amp = bool(cfg.amp) and device.type == 'cuda'
    ebs = eval_bs(cfg.img_size)

    cached, feat_time = False, 0.0
    if cfg.mode == 'lp':
        for p in enc_params:
            p.requires_grad = False
        opt_h = torch.optim.AdamW([{'params': head_params}], lr=cfg.head_lr, weight_decay=1e-2)
        opt_e = None
        cached = is_deterministic_encoder(model) and not cfg.no_cache
    elif cfg.mode == 'sft':
        opt_e = torch.optim.AdamW([{'params': enc_params}], lr=cfg.lr_e, weight_decay=1e-2)
        opt_h = None if cfg.frozen_head else torch.optim.AdamW([{'params': head_params}], lr=cfg.head_lr, weight_decay=1e-2)
    else:
        raise ValueError(cfg.mode)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt_h, gamma=cfg.lr_decay) if opt_h is not None else None
    cosine = []
    if cfg.mode == 'sft' and getattr(cfg, 'lr_schedule', 'const') == 'cosine':
        # single-cycle cosine annealing of every parameter group (encoder from lr_e, head from head_lr) to 0 over the
        # iteration budget, as in Doerrich et al.; it replaces the constant encoder lr and the exponential head decay
        sched = None
        cosine = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=cfg.iters) for o in (opt_e, opt_h) if o is not None]
    scaler = torch.amp.GradScaler('cuda', enabled=amp and not cached)   # fp16 forward: SFT and non-cached LP
    n_enc = sum(p.numel() for p in enc_params); n_head = sum(p.numel() for p in head_params)
    log('run %s %s %s lr_e=%g seed=%d | img %d | bs %d | %d it/epoch | enc %.1fM head %d params | amp=%d cached_lp=%d frozen_head=%d'
        % (cfg.dataset, cfg.backbone, cfg.mode, cfg.lr_e, cfg.seed, cfg.img_size, bs, ipe, n_enc / 1e6, n_head, amp, cached, int(cfg.frozen_head)))

    if cached:
        key = 'feats'
        if feat_cache is not None and key in feat_cache:
            ftr, fva, fte = feat_cache[key]
        else:
            t0 = time.time()
            ftr = extract_features(model, xtr, prep, amp, ebs); fva = extract_features(model, xva, prep, amp, ebs)
            fte = extract_features(model, xte, prep, amp, ebs)
            with torch.no_grad():                       # the cached path must reproduce the full forward pass
                nchk = min(8, ebs)                      # 2 images at >600 px (SAM at 1024 px: 8 images do not fit)
                ref = model.eval()(prep(xva[:nchk])).float()
                got = final_linear(model)(fva[:nchk])
            tol = 5e-2 * (float(ref.abs().max()) + 1e-6)      # relative: the logits of some heads start very small
            assert torch.allclose(ref, got, atol=tol, rtol=5e-2), 'cached features do not reproduce the forward pass'
            feat_time = time.time() - t0
            log('features cached in %.0f s: train %s' % (feat_time, tuple(ftr.shape)))
            if feat_cache is not None:
                feat_cache[key] = (ftr, fva, fte)
        head = final_linear(model)

    eval_every = max(1, cfg.iters // cfg.num_evals)
    best = {'acc': -1.0, 'it': -1, 'state': None}
    val_trace, loss_sum, loss_n = [], 0.0, 0
    n_bad_loss, consec_bad, stopped_at, n_bad_val_max = 0, 0, None, 0
    ytr_d = ytr.to(device)
    t_start = time.time()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    perm = None
    for it in range(cfg.iters):
        if it % ipe == 0:
            perm = torch.randperm(ntr)
            if cfg.mode == 'lp' and cfg.lp_bn_eval:
                model.eval()
            else:
                model.train()
        idx = perm[(it % ipe) * bs:(it % ipe + 1) * bs]
        y = ytr_d[idx.to(device)]
        if cached:
            logits = head(ftr[idx.to(device)])
            loss = criterion(logits, y, ttype)
            opt_h.zero_grad(set_to_none=True); loss.backward(); opt_h.step()
        else:
            x = prep(xtr[idx])
            if is_cnn and amp:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = criterion(logits, y, ttype)
            if opt_e is not None:
                opt_e.zero_grad(set_to_none=True)
            if opt_h is not None:
                opt_h.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()                  # the scaler is a no-op when disabled (fp32)
            if opt_e is not None:
                scaler.step(opt_e)                         # steps with inf/nan gradients are skipped by the scaler
            if opt_h is not None:
                scaler.step(opt_h)
            scaler.update()
        lv = float(loss.detach())
        if np.isfinite(lv):
            loss_sum += lv; loss_n += 1; consec_bad = 0
        else:
            n_bad_loss += 1; consec_bad += 1
            if not scaler.is_enabled() or consec_bad >= 50:
                stopped_at = it + 1
                log('stopping at iteration %d: %d consecutive non-finite losses' % (it + 1, consec_bad)); break
        if (it + 1) % cfg.lr_decay_iters == 0 and sched is not None:
            sched.step()
        for c in cosine:
            c.step()
        if (it + 1) % eval_every == 0 or it + 1 == cfg.iters:
            if cached:
                with torch.no_grad():
                    pva = to_prob(head(fva), ttype).cpu().numpy().astype(np.float32)
            else:
                pva = predict(model, xva, prep, ttype, amp, ebs)
            pva, nb = finite_probs(pva)
            if nb:
                n_bad_val_max = max(n_bad_val_max, nb); log('non-finite validation probabilities for %d samples' % nb)
            acc, auc = get_acc(yva.numpy(), pva, ttype), get_auc(yva.numpy(), pva, ttype)
            val_trace.append({'iter': it + 1, 'acc': acc, 'auc': auc, 'train_loss': loss_sum / max(loss_n, 1)})
            log('it %5d | loss %.4f | val acc %.4f auc %.4f | %.2f it/s' % (it + 1, loss_sum / max(loss_n, 1), acc, auc, (it + 1) / (time.time() - t_start)))
            loss_sum, loss_n = 0.0, 0
            if acc > best['acc']:
                src = head if cached else model
                best = {'acc': acc, 'it': it + 1, 'state': {k: v.detach().cpu().clone() for k, v in src.state_dict().items()}, 'val_prob': pva}
            if not cached:
                if cfg.mode == 'lp' and cfg.lp_bn_eval:
                    model.eval()
                else:
                    model.train()
    train_time = time.time() - t_start

    # test the checkpoint with the best validation accuracy
    if best['state'] is None:
        # the run diverged before the first evaluation: record it so that the learning-rate selection can proceed
        log('no valid checkpoint (non-finite loss before the first evaluation)')
        res = {'dataset': cfg.dataset, 'backbone': cfg.backbone, 'mode': cfg.mode, 'lr_e': cfg.lr_e, 'seed': cfg.seed, 'img_size': cfg.img_size,
               'iters': cfg.iters, 'batch_size': bs, 'amp': int(amp), 'cached_lp': int(cached), 'frozen_head': int(cfg.frozen_head), 'lr_schedule': getattr(cfg, 'lr_schedule', 'const'),
               'lp_bn_eval': int(cfg.lp_bn_eval), 'failed': True, 'best_val_acc': -1.0, 'best_iter': -1, 'test_acc': None, 'test_auc': None,
               'val_trace': val_trace, 'train_time_s': train_time, 'n_nonfinite_loss': n_bad_loss, 'stopped_at': stopped_at}
        save_json(res, res_file)
        return res
    if cached:
        head.load_state_dict(best['state'])
        with torch.no_grad():
            pte = to_prob(head(fte), ttype).cpu().numpy().astype(np.float32)
    else:
        model.load_state_dict(best['state'])
        pte = predict(model, xte, prep, ttype, amp, ebs)
    pte, n_bad_test = finite_probs(pte)
    test_acc, test_auc = get_acc(yte.numpy(), pte, ttype), get_auc(yte.numpy(), pte, ttype)
    np.save(os.path.join(cfg.out_dir, 'test_prob.npy'), pte); np.save(os.path.join(cfg.out_dir, 'test_gt.npy'), yte.numpy())
    np.save(os.path.join(cfg.out_dir, 'val_prob.npy'), best['val_prob']); np.save(os.path.join(cfg.out_dir, 'val_gt.npy'), yva.numpy())
    if cfg.save_model:
        torch.save(best['state'], os.path.join(cfg.out_dir, 'model_best.pt'))
    res = {'dataset': cfg.dataset, 'backbone': cfg.backbone, 'mode': cfg.mode, 'lr_e': cfg.lr_e, 'seed': cfg.seed, 'img_size': cfg.img_size,
           'iters': cfg.iters, 'batch_size': bs, 'amp': int(amp), 'cached_lp': int(cached), 'frozen_head': int(cfg.frozen_head), 'lr_schedule': getattr(cfg, 'lr_schedule', 'const'),
           'lp_bn_eval': int(cfg.lp_bn_eval), 'best_val_acc': best['acc'], 'best_iter': best['it'], 'test_acc': test_acc, 'test_auc': test_auc,
           'val_trace': val_trace, 'train_time_s': train_time, 'feat_time_s': feat_time, 'it_per_s': (stopped_at or cfg.iters) / max(train_time, 1e-6),
           'max_mem_gb': (torch.cuda.max_memory_allocated() / 2 ** 30) if device.type == 'cuda' else 0.0,
           'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu',
           'torch': torch.__version__, 'n_train': int(ntr), 'n_val': int(xva.shape[0]), 'n_test': int(xte.shape[0]),
           'n_nonfinite_loss': n_bad_loss, 'stopped_at': stopped_at, 'n_nonfinite_val_max': n_bad_val_max, 'n_nonfinite_test': n_bad_test,
           'code_version': CODE_VERSION}
    save_json(res, res_file)
    log('done: best val %.4f @ %d | test acc %.4f auc %.4f | %.0f s' % (best['acc'], best['it'], test_acc, test_auc, train_time))
    del model, enc_params, head_params, opt_e, opt_h, sched, scaler, best
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return res


def add_common_args(p):
    home = os.path.expanduser('~')
    p.add_argument('--dataset', required=True)
    p.add_argument('--backbone', required=True)
    p.add_argument('--img_size', type=int, default=0, help='model input size (the images are 224 px and are resized bilinearly '
                   'if the input size differs); 0: protocol of the paper (518 for the DINOv2 models, 224 otherwise)')
    p.add_argument('--iters', type=int, default=0, help='0: protocol of the paper (15,000 on the five largest datasets, 5,000 otherwise)')
    p.add_argument('--batch_size', type=int, default=0, help='0: protocol of the paper (64; 32 for fine-tuning DINOv2 ViT-B/14 at 518 px)')
    p.add_argument('--head_lr', type=float, default=1e-3)
    p.add_argument('--lr_decay', type=float, default=0.9)
    p.add_argument('--lr_decay_iters', type=int, default=200)
    p.add_argument('--lr_schedule', default='const', choices=['const', 'cosine'],
                   help="SFT only. const: constant encoder lr, head decayed by --lr_decay every --lr_decay_iters; cosine: both annealed to 0 over --iters")
    p.add_argument('--num_evals', type=int, default=10)
    p.add_argument('--amp', type=int, default=1)
    p.add_argument('--frozen_head', type=int, default=0, help='1: the head stays at its random initialization under SFT (control)')
    p.add_argument('--lp_bn_eval', type=int, default=0, help='1 keeps BatchNorm statistics frozen during linear probing')
    p.add_argument('--no_cache', type=int, default=0, help='1 disables feature caching for linear probing')
    p.add_argument('--save_model', type=int, default=0)
    p.add_argument('--device', default='cuda', help="'cpu' is only meant for dry runs")
    p.add_argument('--medmnist_root', default=os.environ.get('FMMIC_MEDMNIST', os.path.join(home, 'Datasets/MedMNIST')))
    p.add_argument('--medimeta_root', default=os.environ.get('FMMIC_MEDIMETA', os.path.join(home, 'Datasets/MedIMeta')))
    p.add_argument('--ckpt_root', default=os.environ.get('FMMIC_CKPT', os.path.join(home, 'FoundCheckpoints')))
    p.add_argument('--out_root', default=os.environ.get('FMMIC_OUT', os.path.join(os.getcwd(), 'runs')))
    return p


def run_dir(cfg, mode, lr_e, seed):
    tag = '%s_%d' % (cfg.backbone, cfg.img_size)
    sub = 'lp' if mode == 'lp' else 'sft_%g' % lr_e
    if mode == 'sft' and cfg.frozen_head:
        sub = 'sftfrozenhead_%g' % lr_e
    if mode == 'sft' and getattr(cfg, 'lr_schedule', 'const') == 'cosine':
        sub = sub.replace('sft', 'sftcos', 1)
    if mode == 'lp' and cfg.lp_bn_eval:
        sub = 'lpbneval'
    if not cfg.amp:
        sub += '_fp32'
    return os.path.join(cfg.out_root, cfg.dataset, tag, sub, 'seed%d' % seed)


def setup_env(cfg):
    os.environ.setdefault('HF_HOME', os.path.join(cfg.ckpt_root, 'TIMM'))
    torch.backends.cudnn.benchmark = True
    return torch.device(getattr(cfg, 'device', 'cuda'))


if __name__ == '__main__':
    p = add_common_args(argparse.ArgumentParser())
    p.add_argument('--mode', default='sft', choices=['lp', 'sft'])
    p.add_argument('--lr_e', type=float, default=1e-5)
    p.add_argument('--seed', type=int, default=0)
    cfg = resolve(p.parse_args(), mode=None)
    device = setup_env(cfg)
    data = load_dataset(cfg.dataset, cfg.medmnist_root, cfg.medimeta_root)
    cfg.out_dir = run_dir(cfg, cfg.mode, cfg.lr_e, cfg.seed)
    run_one(cfg, data, device)
