import torch
import torch.nn.functional as F


def compute_eme_loss(
    outputs,
    images,
    detection_targets,
    image_labels,
    full_masks,
    detection_criterion,
    corekd_criterion
):

    # 1. Detection Loss

    det_loss, det_items = detection_criterion(
        outputs["student_pred"],
        detection_targets.to(images.device)
    )

    # 2. Image-level Mutual Learning

    ad_logits = outputs["adapter_logits"]

    q = image_labels.to(ad_logits)

    q_ad = ad_logits.sigmoid()

    soft_target_ad = (
        0.9 * q + 0.1 * q_ad.detach()
    )

    image_losses = []

    for logits in outputs["cls_logits"]:

        soft_target_bb = (
            0.9 * q
            + 0.1 * logits.sigmoid().detach().to(q)
        )

        bb_loss = F.binary_cross_entropy_with_logits(
            logits,
            soft_target_ad.to(logits)
        )

        ad_loss = F.binary_cross_entropy_with_logits(
            ad_logits,
            soft_target_bb
        )

        image_losses.append(
            0.5 * (bb_loss + ad_loss.to(bb_loss))
        )

    loss_image = torch.stack(image_losses).mean()

    # 3. Box-level Weak Supervision

    box_losses = []

    for pred_mask in outputs["seg_logits"]:

        target_mask = F.interpolate(
            full_masks.float(),
            size=pred_mask.shape[-2:],
            mode="nearest"
        ).to(pred_mask)

        box_losses.append(
            F.binary_cross_entropy_with_logits(
                pred_mask,
                target_mask
            )
        )

    loss_box = torch.stack(box_losses).mean()

    loss_weak = loss_image + loss_box

    # 4. Core Knowledge Distillation

    rgb, thermal = images.chunk(2, dim=1)

    loss_feat, feat_items = corekd_criterion(
        outputs["neck_features"],
        outputs["teacher_features"],
        rgb,
        thermal,
        outputs["teacher_pred"],
        outputs["student_pred"],
        detection_criterion.balance
    )

    # 5. Loss complessiva EME

    batch_size = images.shape[0]

    loss_weak_scaled = batch_size * loss_weak

    total_loss = (
        det_loss
        + loss_weak_scaled.to(det_loss)
        + loss_feat
    )

    # Componenti per il monitoraggio del training.

    loss_components = {
        "Detection": det_loss.detach(),
        "Image-level": loss_image.detach(),
        "Box-level": loss_box.detach(),
        "WeakSup": loss_weak.detach(),
        "WeakSup scaled": loss_weak_scaled.detach(),
        "CoreKD": feat_items.detach(),
        "CoreKD scaled": loss_feat.detach(),
        "Total": total_loss.detach()
    }

    return total_loss, loss_components