import torch


@torch.no_grad()
def build_weak_targets(images, targets, num_classes=6):

    batch_size = images.shape[0]
    img_h, img_w = images.shape[-2:]
    device = images.device

    # Target multi-label per ogni immagine.
    image_targets = torch.zeros(
        batch_size,
        num_classes,
        device=device
    )

    # Maschere delle bounding box per classe.
    full_box_targets = torch.zeros(
        batch_size,
        num_classes,
        img_h,
        img_w,
        device=device
    )

    for target in targets.detach().cpu().tolist():

        image_idx = int(target[0])
        class_idx = int(target[1])

        xc, yc, bw, bh = target[2:]

        # Image-level target.
        image_targets[image_idx, class_idx] = 1.0

        # Conversione delle coordinate YOLO in pixel.
        x1 = round((xc - bw / 2) * img_w)
        y1 = round((yc - bh / 2) * img_h)

        x2 = round((xc + bw / 2) * img_w)
        y2 = round((yc + bh / 2) * img_h)

        # Controllo dei bordi dell'immagine.
        x1 = max(0, min(x1, img_w))
        x2 = max(0, min(x2, img_w))

        y1 = max(0, min(y1, img_h))
        y2 = max(0, min(y2, img_h))

        # Box-level target.
        full_box_targets[
            image_idx,
            class_idx,
            y1:y2,
            x1:x2
        ] = 1.0

    return image_targets, full_box_targets