# YOLOv5 by Ultralytics, GPL-3.0 license.
# Adapted from train_rgbt_distillation_earlyFusion.py (EME authors).
"""M3FD: train EME (ShaPE + WeakSup + SelectiveKD) on a single device.

The teacher is trained separately. --smoke-test is an isolated diagnostic;
without teacher weights it uses an untrained teacher and never saves a model.
"""
import argparse
import csv
import os
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import lr_scheduler
from tqdm import tqdm

import val_rgbt_earlyFusion as validate
from models.yolo_distillation import Model
from models.yolo_mediumFuse_notSharing import Model as MidFusionModel
from models.eme_weak_sup import EMEWeakSupHeads, DAClipAdapter
from utils.dataloaders_rgbt import create_dataloader
from utils.eme_targets import build_weak_targets
from utils.eme_clip import EMEClipScorer
from utils.eme_loss import compute_eme_loss
from utils.kd_losses.selectiveKD import SelectiveKD
from utils.loss import ComputeLoss
from utils.general import (LOGGER, TQDM_BAR_FORMAT, check_dataset, check_img_size,
                           increment_path, init_seeds, intersect_dicts,
                           labels_to_class_weights, one_cycle)
from utils.metrics import fitness
from utils.torch_utils import ModelEMA, smart_optimizer, select_device

ROOT = Path(__file__).resolve().parent
EXPECTED_NAMES = ['people', 'car', 'bus', 'motorcycle', 'lamp', 'truck']
LOSS_KEYS = ('Detection', 'Image-level', 'Box-level', 'WeakSup',
             'WeakSup scaled', 'CoreKD', 'CoreKD scaled', 'Total')
METRIC_KEYS = ('precision', 'recall', 'mAP50', 'mAP50-95',
               'val_box', 'val_obj', 'val_cls')


def load_checkpoint(path):
    # Only load trusted local checkpoints: YOLOv5 stores serialized modules.
    return torch.load(path, map_location='cpu', weights_only=False)


def module_state_cpu(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def ordered_names(names):
    return [str(names[i]).lower() for i in range(len(names))]


def eme_forward(model, teacher_model, weak_heads, daclip_adapter,
                images, clip_scores):
    # Notebook cell 160: capture the backbone without detaching its features.
    # yolo_distillation.py already exposes neck layers 17, 20, 23.
    captured = {}
    def capture(layer):
        def hook(module, inputs, output):
            captured[layer] = output
        return hook

    handles = []
    try:
        for layer in (4, 6, 9):
            handles.append(model.model[layer].register_forward_hook(capture(layer)))
        pred, neck_features = model(images, distillation=True)
    finally:
        for handle in handles:
            handle.remove()

    backbone_features = [captured[i] for i in (4, 6, 9)]
    cls_logits, seg_logits = weak_heads(backbone_features)
    ad_logits = daclip_adapter(clip_scores.detach().float())
    with torch.no_grad():
        teacher_pred, teacher_features = teacher_model(images, distillation=True)

    assert len(neck_features) == len(teacher_features) == 3
    return dict(student_pred=pred, neck_features=neck_features,
                cls_logits=cls_logits, seg_logits=seg_logits,
                adapter_logits=ad_logits, teacher_pred=teacher_pred[1],
                teacher_features=teacher_features)


def fp32_outputs(outputs):
    # CoreKD uses eps=1e-10; use FP32 for losses even with AMP forward.
    # Tensor.float() retains the student computation graph.
    return {k: [t.float() for t in v] if isinstance(v, (list, tuple))
            else v.float() for k, v in outputs.items()}


def verify_optimizer(optimizer, modules, teacher, clip_model):
    ids = [id(p) for g in optimizer.param_groups for p in g['params']]
    expected = {id(p) for m in modules for p in m.parameters() if p.requires_grad}
    forbidden = {id(p) for m in (teacher, clip_model) for p in m.parameters()}
    if len(ids) != len(set(ids)) or set(ids) != expected or set(ids) & forbidden:
        raise RuntimeError('Optimizer does not contain exactly the trainable EME parameters')
    LOGGER.info(f'Optimizer verified: {len(ids)} trainable parameter tensors')


def smoke_gradients(modules, teacher, clip_model):
    for name, module in modules.items():
        params = [p for p in module.parameters() if p.requires_grad]
        if not params or any(p.grad is None or not torch.isfinite(p.grad).all()
                             for p in params):
            raise RuntimeError(f'Missing or non-finite gradient: {name}')
        if not any(torch.count_nonzero(p.grad).item() for p in params):
            raise RuntimeError(f'All gradients zero: {name}')
        LOGGER.info(f'{name}: {len(params)}/{len(params)} finite gradients; nonzero present')
    for name, module in [('teacher', teacher), ('CLIP', clip_model)]:
        if any(p.requires_grad or p.grad is not None for p in module.parameters()):
            raise RuntimeError(f'{name} is not frozen')
        LOGGER.info(f'{name}: frozen, no gradients')


def save_checkpoint(path, model, ema, weak_heads, adapter, optimizer, scheduler,
                    scaler, epoch, best_fitness, best_epoch, opt):
    # Keep training state in FP32, not stripped; inference model and auxiliary
    # state are separate. No CLIP or teacher parameters are duplicated here.
    ckpt = dict(epoch=epoch, best_fitness=best_fitness, best_epoch=best_epoch,
                model=deepcopy(model).cpu(), ema=deepcopy(ema.ema).cpu(),
                updates=ema.updates, weak_heads=module_state_cpu(weak_heads),
                daclip_adapter=module_state_cpu(adapter),
                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(), opt=vars(opt).copy(),
                date=datetime.now().isoformat())
    tmp = path.with_suffix('.tmp')
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def train(opt, device):
    init_seeds(opt.seed, deterministic=True)
    with open(opt.hyp, encoding='utf-8') as f:
        hyp = yaml.safe_load(f)
    if hyp.get('feature_kd_type') != 'SelectiveKD' or len(hyp.get('kd_feats', [])) != 3:
        raise ValueError('This EME implementation requires SelectiveKD and three kd_feats weights')
    data = check_dataset(opt.data, autodownload=False)
    nc = int(data['nc'])
    if nc != 6 or ordered_names(data['names']) != EXPECTED_NAMES:
        raise ValueError('Expected M3FD class order: People, Car, Bus, Motorcycle, Lamp, Truck')
    names = data['names']
    resume_ckpt = load_checkpoint(opt.resume) if opt.resume else None
    if resume_ckpt is not None:
        for key in ('cfg', 'teacher_cfg', 'teacher_weights', 'data', 'hyp', 'epochs',
                    'batch_size', 'imgsz', 'optimizer', 'seed', 'amp', 'cos_lr',
                    'label_smoothing', 'clip_chunk_size', 'workers', 'val_batch_size',
                    'patience'):
            if resume_ckpt['opt'].get(key) != getattr(opt, key):
                raise ValueError(f'Resume requires the original option: {key}')

    # Original script lines 121-136: COCO initialization by intersection.
    model = Model(opt.cfg, ch=6, nc=nc, anchors=hyp.get('anchors')).to(device)
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt['model'].float().state_dict(), strict=True)
    else:
        ckpt = load_checkpoint(opt.weights)
        csd = ckpt['model'].float().state_dict()
        transferred = intersect_dicts(csd, model.state_dict(), exclude=['anchor'])
        model.load_state_dict(transferred, strict=False)
        LOGGER.info(f'Student: transferred {len(transferred)}/{len(model.state_dict())} state entries')
        del ckpt, csd, transferred
    model.requires_grad_(True)

    # Original lines 140-159: independent RGB/T teacher, frozen for CoreKD.
    teacher_model = MidFusionModel(opt.teacher_cfg, ch=3, nc=nc,
                                  anchors=hyp.get('anchors')).to(device)
    if opt.teacher_weights:
        ckpt = load_checkpoint(opt.teacher_weights)
        source = ckpt.get('ema') if ckpt.get('ema') is not None else ckpt['model']
        if ordered_names(source.names) != EXPECTED_NAMES:
            raise ValueError('Teacher class order does not match M3FD')
        teacher_model.load_state_dict(source.float().state_dict(), strict=True)
        del ckpt, source
        LOGGER.info('Trained teacher checkpoint loaded (strict=True)')
    else:
        LOGGER.warning('SMOKE TEST ONLY: random teacher; losses have no experimental meaning')
    teacher_model.eval().requires_grad_(False)
    sd, td = model.model[-1], teacher_model.model[-1]
    if (sd.nc, sd.na, sd.nl) != (td.nc, td.na, td.nl) or not torch.equal(sd.stride, td.stride):
        raise RuntimeError('Teacher/student detection layouts are not aligned')
    # Teacher may have undergone AutoAnchor: use its learned anchor layout in
    # the newly initialized student, rather than optimize anchors independently.
    if resume_ckpt is not None and not torch.equal(sd.anchors, td.anchors):
        raise RuntimeError('Resume checkpoint anchors differ from teacher anchors')
    with torch.no_grad():
        sd.anchors.copy_(td.anchors)
    LOGGER.info('Student anchors aligned to teacher; independent AutoAnchor disabled')
    corekd = SelectiveKD([128, 256, 512], loss_weights=hyp['kd_feats'], nc=nc,
                        na=sd.na, teacher_head=td.m, device=device).to(device)
    corekd.eval().requires_grad_(False)

    weak_heads = EMEWeakSupHeads(num_classes=nc).to(device)
    adapter = DAClipAdapter(num_classes=nc).to(device)
    clip_scorer = EMEClipScorer(device=device, chunk_size=opt.clip_chunk_size)
    if resume_ckpt is not None:
        weak_heads.load_state_dict(resume_ckpt['weak_heads'], strict=True)
        adapter.load_state_dict(resume_ckpt['daclip_adapter'], strict=True)

    # Use the original optimizer grouping, including both auxiliary modules.
    # Teacher and CLIP are deliberately not members of this ModuleList.
    trainable = nn.ModuleList([model, weak_heads, adapter])
    nbs = 64
    accumulate = max(round(nbs / opt.batch_size), 1)
    hyp['weight_decay'] *= opt.batch_size * accumulate / nbs
    optimizer = smart_optimizer(trainable, opt.optimizer, hyp['lr0'],
                                hyp['momentum'], hyp['weight_decay'])
    verify_optimizer(optimizer, trainable, teacher_model, clip_scorer.clip_model)
    lf = (one_cycle(1, hyp['lrf'], opt.epochs) if opt.cos_lr else
          lambda x: (1 - x / opt.epochs) * (1 - hyp['lrf']) + hyp['lrf'])
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    amp = bool(opt.amp and device.type == 'cuda')
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # Original lines 223-256: paired dataloaders; mosaic train, rect val.
    gs = max(int(model.stride.max()), 32)
    imgsz = check_img_size(opt.imgsz, gs, floor=gs * 2)
    train_loader, dataset = create_dataloader(
        data['train'], imgsz, opt.batch_size, gs, hyp=hyp,
        augment=True, cache=False, rect=False, workers=opt.workers,
        shuffle=True, seed=opt.seed, prefix='train: ')
    val_loader = None
    if not opt.smoke_test:
        val_loader = create_dataloader(
            data['val'], imgsz, opt.val_batch_size or opt.batch_size, gs,
            hyp=hyp, augment=False, cache=False, rect=True, workers=opt.workers,
            pad=0.5, prefix='val: ')[0]

    # Original lines 271-282, but only standard detection gains.
    hyp['box'] *= 3 / sd.nl
    hyp['cls'] *= nc / 80 * 3 / sd.nl
    hyp['obj'] *= (imgsz / 640) ** 2 * 3 / sd.nl
    hyp['label_smoothing'] = opt.label_smoothing
    model.nc, model.names, model.hyp = nc, names, hyp
    model.class_weights = labels_to_class_weights(dataset.labels, nc).to(device) * nc
    compute_loss = ComputeLoss(model)
    ema = ModelEMA(model)
    start_epoch, best_fitness, best_epoch = 0, -float('inf'), -1
    if resume_ckpt is not None:
        optimizer.load_state_dict(resume_ckpt['optimizer'])
        scheduler.load_state_dict(resume_ckpt['scheduler'])
        scaler.load_state_dict(resume_ckpt['scaler'])
        ema.ema.load_state_dict(resume_ckpt['ema'].float().state_dict(), strict=True)
        ema.updates = resume_ckpt['updates']
        start_epoch = resume_ckpt['epoch'] + 1
        best_fitness, best_epoch = resume_ckpt['best_fitness'], resume_ckpt['best_epoch']
        del resume_ckpt
        if start_epoch >= opt.epochs:
            raise ValueError('Checkpoint already reached the requested total epochs')

    save_dir = None
    if not opt.smoke_test:
        save_dir = Path(opt.resume).resolve().parent.parent if opt.resume else increment_path(
            Path(opt.project) / opt.name, exist_ok=False)
        (save_dir / 'weights').mkdir(parents=True, exist_ok=True)
        if not opt.resume:
            (save_dir / 'opt.yaml').write_text(yaml.safe_dump(vars(opt), sort_keys=False), encoding='utf-8')
            (save_dir / 'hyp_effective.yaml').write_text(yaml.safe_dump(hyp, sort_keys=False), encoding='utf-8')
        LOGGER.info(f'Run directory: {save_dir}')

    nb = len(train_loader)
    nw = max(round(hyp['warmup_epochs'] * nb), 100)
    if opt.smoke_test and nb < opt.smoke_batches:
        raise ValueError('Not enough batches for the smoke test')
    modules = {'ShaPE': model.model[0], 'Backbone': model.model[1:10],
               'Neck': model.model[10:24], 'Detect': sd,
               'WeakSup': weak_heads, 'DA-CLIP adapter': adapter}
    started = time.time()
    for epoch in range(start_epoch, opt.epochs):
        model.train()
        weak_heads.train()
        adapter.train()
        teacher_model.eval()
        sums = np.zeros(len(LOSS_KEYS), dtype=np.float64)
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        pbar = tqdm(enumerate(train_loader), total=opt.smoke_batches if opt.smoke_test else nb,
                    bar_format=TQDM_BAR_FORMAT)
        for i, (rgbs, thermals, targets, _, _) in pbar:
            ni = i + nb * epoch
            if opt.smoke_test:
                accumulate = 1  # diagnostic: ensure an optimizer step each batch
            elif ni <= nw:
                accumulate = max(1, round(float(np.interp(ni, [0, nw], [1, nbs / opt.batch_size]))))
                for j, group in enumerate(optimizer.param_groups):
                    group['lr'] = float(np.interp(ni, [0, nw], [hyp['warmup_bias_lr'] if j == 0 else 0,
                                                               group['initial_lr'] * lf(epoch)]))
                    if 'momentum' in group:
                        group['momentum'] = float(np.interp(ni, [0, nw], [hyp['warmup_momentum'], hyp['momentum']]))
            if rgbs.shape != thermals.shape:
                raise RuntimeError('Unaligned RGB/T batch')
            images = torch.cat((rgbs, thermals), dim=1).to(device).float() / 255.0
            # Targets are still on CPU here; the helper allocates masks on device.
            image_targets, masks = build_weak_targets(images, targets, nc)
            targets = targets.to(device)
            clip_scores = clip_scorer(images, image_targets, masks)
            if opt.smoke_test:
                assert torch.isfinite(clip_scores).all() and not clip_scores.requires_grad
                assert torch.all(clip_scores[image_targets == 1] == 1)

            # One student forward; AMP only for the forward if requested.
            with torch.amp.autocast("cuda", enabled=amp):
                outputs = eme_forward(model, teacher_model, weak_heads, adapter, images, clip_scores)
            loss, parts = compute_eme_loss(fp32_outputs(outputs), images, targets,
                                           image_targets, masks, compute_loss, corekd)
            if not torch.isfinite(loss).all():
                raise FloatingPointError(f'Non-finite loss at epoch {epoch}, batch {i}')
            scaler.scale(loss).backward()
            pending += 1
            # Flush the last partial accumulation at each epoch boundary.
            if pending >= accumulate or i + 1 == nb:
                scaler.unscale_(optimizer)
                if opt.smoke_test:
                    smoke_gradients(modules, teacher_model, clip_scorer.clip_model)
                    before = {name: [p.detach().clone() for p in m.parameters()]
                              for name, m in modules.items()}
                torch.nn.utils.clip_grad_norm_(trainable.parameters(), max_norm=10.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    ema.update(model)
                if opt.smoke_test:
                    for name, m in modules.items():
                        changed = any(not torch.equal(p.detach(), old)
                                      for p, old in zip(m.parameters(), before[name]))
                        if not changed:
                            raise RuntimeError(f'No parameter update: {name}')
                        LOGGER.info(f'{name}: parameters updated')
                    del before
                optimizer.zero_grad(set_to_none=True)
                pending = 0
            values = np.array([parts[k].item() for k in LOSS_KEYS])
            sums += values
            avg = sums / (i + 1)
            pbar.set_description(f'{epoch+1}/{opt.epochs} det {avg[0]:.4g} image {avg[1]:.4g} '
                                 f'box {avg[2]:.4g} KD {avg[5]:.4g} total {avg[-1]:.4g}')
            if opt.smoke_test:
                LOGGER.info(f'Smoke batch {i+1}: ' + ', '.join(f'{k}={v:.6g}' for k, v in zip(LOSS_KEYS, values)))
                if i + 1 == opt.smoke_batches:
                    pbar.close()
                    LOGGER.info('SMOKE TEST COMPLETED: no checkpoint saved; no validation metrics')
                    return
            del outputs, loss, parts, images, masks, clip_scores

        lr = [g['lr'] for g in optimizer.param_groups]
        scheduler.step()
        # Student-only validation; use standard detection criterion, no CLIP or teacher.
        ema.update_attr(model, include=['yaml', 'nc', 'hyp', 'names', 'stride', 'class_weights'])
        results, _, _ = validate.run(data, batch_size=opt.val_batch_size or opt.batch_size,
                                     imgsz=imgsz, model=ema.ema, dataloader=val_loader,
                                     save_dir=save_dir, half=False, plots=False,
                                     compute_loss=ComputeLoss(ema.ema))
        fi = float(fitness(np.array(results).reshape(1, -1)).item())
        if not np.isfinite(fi):
            raise FloatingPointError('Non-finite validation fitness')
        improved = fi >= best_fitness
        if improved:
            best_fitness, best_epoch = fi, epoch
        row = dict(epoch=epoch + 1, **dict(zip(LOSS_KEYS, sums / nb)),
                   **dict(zip(METRIC_KEYS, results)), fitness=fi,
                   lr0=lr[0], lr1=lr[1], lr2=lr[2])
        csv_path = save_dir / 'results.csv'
        with csv_path.open('a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        w = save_dir / 'weights'
        args = (model, ema, weak_heads, adapter, optimizer, scheduler, scaler,
                epoch, best_fitness, best_epoch, opt)
        save_checkpoint(w / 'last.pt', *args)
        if improved:
            save_checkpoint(w / 'best.pt', *args)
        LOGGER.info(f'Epoch {epoch+1}: mAP50={results[2]:.5f}, mAP50-95={results[3]:.5f}')
        if opt.patience and epoch - best_epoch >= opt.patience:
            LOGGER.info('Early stopping')
            break
    LOGGER.info(f'EME training completed in {(time.time()-started)/3600:.3f} hours; best epoch={best_epoch+1}')


def parse_opt():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', default='yolov5s.pt')
    p.add_argument('--teacher-weights', '--teacher_weights', dest='teacher_weights', default=None)
    p.add_argument('--cfg', default='models/yolov5s_eme.yaml')
    p.add_argument('--teacher-cfg', '--teacher_cfg', dest='teacher_cfg', default='models/yolov5l_mediumFusion.yaml')
    p.add_argument('--data', default='data/m3fd-visible-sceneSplit.yaml')
    p.add_argument('--hyp', default='data/hyps/hyp.scratch-low-rgbt.yaml')
    p.add_argument('--epochs', type=int, default=36)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--val-batch-size', type=int, default=None)
    p.add_argument('--imgsz', '--img', type=int, default=640)
    p.add_argument('--device', default='0')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--optimizer', choices=['SGD', 'Adam', 'AdamW'], default='SGD')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--project', default='runs/train')
    p.add_argument('--name', default='M3FD_student_EME')
    p.add_argument('--patience', type=int, default=100)
    p.add_argument('--cos-lr', action='store_true')
    p.add_argument('--label-smoothing', type=float, default=0.0)
    p.add_argument('--clip-chunk-size', type=int, default=8)
    p.add_argument('--amp', action='store_true', help='optional CUDA AMP forward; losses FP32')
    p.add_argument('--resume', default=None, help='path to last.pt; same training options required')
    p.add_argument('--smoke-test', action='store_true', help='two diagnostic batches; no saved checkpoint')
    p.add_argument('--smoke-batches', type=int, default=2)
    return p.parse_args()


def main():
    opt = parse_opt()
    if os.getenv('WORLD_SIZE', '1') != '1' or ',' in opt.device:
        raise ValueError('Only single-device training is supported')
    if opt.batch_size < 1 or opt.epochs < 1 or opt.imgsz < 224 or opt.clip_chunk_size < 1 or opt.smoke_batches < 1:
        raise ValueError('Invalid batch size, epochs, image size or chunk size')
    if opt.val_batch_size is not None and opt.val_batch_size < 1:
        raise ValueError('Invalid validation batch size')
    if opt.resume and Path(opt.resume).name != 'last.pt':
        raise ValueError('Resume from last.pt, not best.pt or an inference checkpoint')
    if opt.smoke_test and opt.resume:
        raise ValueError('Smoke test cannot resume training')
    if not opt.smoke_test and not opt.teacher_weights:
        raise ValueError('A trained M3FD teacher checkpoint is required (except --smoke-test)')
    if opt.smoke_test and opt.amp:
        raise ValueError('Use FP32 for the diagnostic smoke test')
    for path in (opt.cfg, opt.teacher_cfg, opt.data, opt.hyp,
                 opt.resume or opt.weights, opt.teacher_weights):
        if path is not None and not Path(path).is_file():
            raise FileNotFoundError(path)
    device = select_device(opt.device, batch_size=opt.batch_size)
    train(opt, device)


if __name__ == '__main__':
    main()
