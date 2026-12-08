"""Multi-task CenterNet loss functions implemented from scratch in PyTorch.

Total Loss:
    L = w_hm * L_heatmap + w_wh * L_size + w_off * L_offset

1. `L_heatmap`: Penalty-Reduced Pixelwise Logistic Focal Loss (alpha=2, beta=4).
   Focuses gradient updates on hard center pixels while smoothly reducing the negative
   penalty near ground-truth centers using the 2D Gaussian values `Y_{xyc} in [0, 1)`.
2. `L_size`: Masked L1 (or Smooth L1) loss evaluated strictly at ground-truth center cells.
3. `L_offset`: Masked L1 loss on sub-pixel discretization offsets `(cx - floor(cx), cy - floor(cy))`.
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def gather_at_indices(feat_map: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    """Gather spatial predictions from `(B, C, H, W)` at flattened spatial indices `(B, K)`.

    Returns tensor of shape `(B, K, C)`.
    """
    bsz, channels, height, width = feat_map.shape
    feat_flat = feat_map.permute(0, 2, 3, 1).contiguous().view(bsz, height * width, channels)
    ind_expanded = ind.unsqueeze(-1).expand(bsz, ind.size(1), channels)
    return feat_flat.gather(dim=1, index=ind_expanded)


def modified_focal_loss(
    pred_logits: torch.Tensor,
    gt_heatmap: torch.Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
) -> torch.Tensor:
    """Penalty-reduced focal loss for Gaussian center heatmaps (CornerNet / CenterNet).

    Casts inputs to float32 and uses `logsigmoid` to prevent FP16 overflow when
    accumulating pixelwise focal losses across large spatial heatmaps under CUDA AMP.
    """
    pred_logits = pred_logits.float()
    gt_heatmap = gt_heatmap.float()
    pred_prob = torch.sigmoid(pred_logits)
    log_p = F.logsigmoid(pred_logits)
    log_one_minus_p = F.logsigmoid(-pred_logits)

    pos_mask = gt_heatmap.eq(1.0).float()
    neg_mask = gt_heatmap.lt(1.0).float()
    neg_weights = torch.pow(1.0 - gt_heatmap, beta)

    pos_loss = -torch.pow(1.0 - pred_prob, alpha) * log_p * pos_mask
    neg_loss = -torch.pow(pred_prob, alpha) * neg_weights * log_one_minus_p * neg_mask

    num_pos = pos_mask.sum()
    pos_loss_sum = pos_loss.sum()
    neg_loss_sum = neg_loss.sum()

    if num_pos < 1.0:
        return neg_loss_sum
    return (pos_loss_sum + neg_loss_sum) / num_pos


def masked_l1_loss(
    pred_map: torch.Tensor,
    target: torch.Tensor,
    ind: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """L1 regression loss evaluated only at active ground-truth object centers."""
    pred_gathered = gather_at_indices(pred_map.float(), ind)  # (B, K, 2)
    target = target.float()
    mask_expanded = mask.float().unsqueeze(-1).expand_as(pred_gathered)
    loss = F.l1_loss(pred_gathered * mask_expanded, target * mask_expanded, reduction="sum")
    normalizer = mask.sum() + 1e-4
    return loss / normalizer


class CenterNetCriterion(nn.Module):
    """Combined multi-task criterion for TrafficSignCenterNet."""

    def __init__(
        self,
        hm_weight: float = 1.0,
        wh_weight: float = 0.1,
        off_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.hm_weight = hm_weight
        self.wh_weight = wh_weight
        self.off_weight = off_weight

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        hm_loss = modified_focal_loss(outputs["hm_logits"], batch["heatmap"])
        wh_loss = masked_l1_loss(outputs["wh"], batch["wh"], batch["ind"], batch["reg_mask"])
        off_loss = masked_l1_loss(outputs["off"], batch["off"], batch["ind"], batch["reg_mask"])

        total_loss = (
            self.hm_weight * hm_loss
            + self.wh_weight * wh_loss
            + self.off_weight * off_loss
        )
        return {
            "loss": total_loss,
            "hm_loss": hm_loss.detach(),
            "wh_loss": wh_loss.detach(),
            "off_loss": off_loss.detach(),
        }
