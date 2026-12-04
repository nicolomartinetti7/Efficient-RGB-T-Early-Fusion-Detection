import os
import torch
import torch.nn.functional as F
import clip


class EMEClipScorer:

    def __init__(self, device, chunk_size=8):

        self.device = torch.device(device)
        self.chunk_size = chunk_size

        # CLIP viene caricato una sola volta.
        self.clip_model, _ = clip.load(
            "ViT-B/32",
            device=self.device,
            download_root=os.getenv("EME_CLIP_CACHE")
        )

        self.clip_model.eval()
        self.clip_model.requires_grad_(False)

        self.detection_classes = [
            "person",
            "car",
            "bus",
            "motorcycle",
            "traffic light",
            "truck"
        ]

        self.extra_classes = [
            "building",
            "plant",
            "sky",
            "streetlamp",
            "streetlight",
            "others"
        ]

        classes = (
            self.detection_classes
            + self.extra_classes
        )

        prompts = [
            f"a photo of the {c}"
            for c in classes
        ]

        text_tokens = clip.tokenize(
            prompts
        ).to(self.device)

        # I prompt non cambiano durante il training.
        with torch.no_grad():

            text_features = self.clip_model.encode_text(
                text_tokens
            )

            self.text_features = F.normalize(
                text_features, dim=-1
            )

        self.clip_mean = torch.tensor([
            0.48145466,
            0.4578275,
            0.40821073
        ], device=self.device).view(1, 1, 3, 1, 1)

        self.clip_std = torch.tensor([
            0.26862954,
            0.26130258,
            0.27577711
        ], device=self.device).view(1, 1, 3, 1, 1)

    @staticmethod
    def divide_images(images, crop_size=224, stride=112):

        b, c, h, w = images.shape

        patches = F.unfold(
            images,
            kernel_size=crop_size,
            stride=stride
        )

        num_crops = patches.shape[-1]

        return patches.transpose(1, 2).reshape(
            b, num_crops, c, crop_size, crop_size
        )

    @torch.no_grad()
    def predict_crops(self, crops):

        b, n, c, h, w = crops.shape

        crops = crops.reshape(b * n, c, h, w)

        all_scores = []

        for chunk in crops.split(self.chunk_size):

            features = self.clip_model.encode_image(
                chunk
            )

            features = F.normalize(
                features, dim=-1
            )

            similarity = features @ self.text_features.T

            scores = (100.0 * similarity).softmax(dim=-1)

            all_scores.append(scores)

        scores = torch.cat(all_scores, dim=0)

        return scores.reshape(b, n, -1)

    @torch.no_grad()
    def __call__(self, images, image_targets, box_targets):

        images = images.to(self.device).float()

        image_targets = image_targets.to(self.device)

        box_targets = box_targets.to(self.device)

        batch_scores = []

        # Elaborazione di una coppia RGB-T alla volta
        # per contenere la memoria utilizzata dai crop.
        for i in range(images.shape[0]):

            rgb, thermal = images[i:i+1].chunk(
                2, dim=1
            )

            # Unione delle maschere delle sei classi.
            clip_mask = box_targets[i:i+1].amax(
                dim=1,
                keepdim=True
            )

            masked_rgb = rgb * clip_mask
            masked_thermal = thermal * clip_mask

            # Estrazione dei crop.
            rgb_crops = self.divide_images(masked_rgb)

            thermal_crops = self.divide_images(
                masked_thermal
            )

            # Normalizzazione delle due modalità.
            rgb_crops_norm = (
                rgb_crops - self.clip_mean
            ) / self.clip_std.clamp_min(1e-8)

            thermal_crops_norm = (
                thermal_crops - self.clip_mean.mean()
            ) / self.clip_std.mean().clamp_min(1e-8)

            # Maschera di validità della modalità termica.
            valid_patches = (
                thermal_crops_norm.amax(
                    dim=(2, 3, 4)
                ) > 0
            ).float()

            # Similarità immagine-testo.
            rgb_scores = self.predict_crops(
                rgb_crops_norm
            )

            thermal_scores = self.predict_crops(
                thermal_crops_norm
            )

            valid_mask = valid_patches.unsqueeze(-1)

            rgb_scores = rgb_scores * valid_mask

            thermal_scores = thermal_scores * valid_mask

            # Massimo tra le modalità e tra i crop.
            local_similarity = torch.maximum(
                rgb_scores,
                thermal_scores
            )

            local_similarity = local_similarity.max(
                dim=1
            ).values

            # Manteniamo soltanto le classi M3FD.
            scores = local_similarity[
                :, :len(self.detection_classes)
            ]

            # Correzione attraverso la ground truth.
            q_gt = image_targets[i:i+1].to(scores)

            scores = scores + q_gt * (1.0 - scores)

            batch_scores.append(scores)

        return torch.cat(
            batch_scores, dim=0
        ).float()