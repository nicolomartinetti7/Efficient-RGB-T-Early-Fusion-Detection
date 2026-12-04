def main():
    import torch
    import yaml
    from pathlib import Path

    from models.yolo_mediumFuse_notSharing import Model
    from utils.general import zx_intersect_dicts_notSharing
    from utils.dataloaders_rgbt import create_dataloader
    from utils.loss import ComputeLoss

    device = torch.device("cuda:0")

    # Hyperparameters
    with open("data/hyps/hyp.scratch-low.yaml") as f:
        hyp = yaml.safe_load(f)

    # Inizializzazione teacher
    ckpt = torch.load(
        "yolov5l.pt",
        map_location="cpu",
        weights_only=False
    )

    teacher = Model(
        "models/yolov5l_mediumFusion.yaml",
        ch=3,
        nc=6
    )

    csd = zx_intersect_dicts_notSharing(
        ckpt["model"].float().state_dict(),
        teacher.state_dict(),
        exclude=["anchor"]
    )

    teacher.load_state_dict(csd, strict=False)
    teacher = teacher.to(device).train()

    # Dataset M3FD
    train_path = str(Path(
        "../dataset/M3FD_zxSceneSplit_yolov5Format/images/visible/train"
    ).resolve())

    loader, dataset = create_dataloader(
        train_path,
        imgsz=640,
        batch_size=16,
        stride=32,
        single_cls=False,
        hyp=hyp,
        augment=True,
        workers=0,
        shuffle=True
    )

    print("Dataset samples:", len(dataset))

    # Detection loss
    teacher.hyp = hyp.copy()
    teacher.hyp["cls"] *= 6 / 80
    teacher.nc = 6

    criterion = ComputeLoss(teacher)

    optimizer = torch.optim.SGD(
        teacher.parameters(),
        lr=0.01,
        momentum=0.937,
        weight_decay=0.0005
    )

    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)

    # Caricamento batch reale
    rgb, thermal, targets, paths, _ = next(iter(loader))

    print("\n--- REAL BATCH ---")
    print("RGB:", rgb.shape)
    print("Thermal:", thermal.shape)
    print("Targets:", targets.shape)

    rgb = rgb.to(device).float() / 255
    thermal = thermal.to(device).float() / 255
    targets = targets.to(device)

    x = torch.cat([rgb, thermal], dim=1)

    # Forward e loss
    # Forward e loss con Automatic Mixed Precision
    optimizer.zero_grad()

    with torch.amp.autocast("cuda"):
        predictions = teacher(x)
        loss, loss_items = criterion(predictions, targets)

    print("\n--- DETECTION LOSS ---")
    print("Total:", loss.item())
    print("Box:", loss_items[0].item())
    print("Objectness:", loss_items[1].item())
    print("Classification:", loss_items[2].item())

    assert torch.isfinite(loss).all()


    # Backward
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)

    grads = [
        p.grad for p in teacher.parameters()
        if p.grad is not None
    ]

    finite = all(
        torch.isfinite(g).all().item()
        for g in grads
    )

    print("\n--- GRADIENT TEST ---")
    print("Tensors with gradients:", len(grads))
    print("All gradients finite:", finite)

    assert len(grads) > 0 and finite

    # Aggiornamento parametri
    parameter = next(teacher.parameters())
    before = parameter.detach().clone()

    scaler.step(optimizer)
    scaler.update()

    print("Parameters updated:",
          not torch.equal(before, parameter.detach()))

    torch.cuda.synchronize()

    print("Peak GPU memory (GiB):",
          torch.cuda.max_memory_allocated() / 1024**3)

    print("\nTEACHER TRAINING TEST COMPLETED")


if __name__ == "__main__":
    main()