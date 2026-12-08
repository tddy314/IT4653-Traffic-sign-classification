"""CenterNet decoding (peak extraction + box reconstruction + NMS) and COCO detection metrics.

Metrics implemented from scratch:
- Box IoU matrix (`box_iou_np`)
- Class-aware Non-Maximum Suppression (`nms_boxes`)
- COCO 101-point interpolated Average Precision per class and IoU threshold
- Summary metrics: Precision, Recall, F1, mAP@0.5, and mAP@0.5:0.95
"""

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.config import CATEGORY_NAMES
from src.loss import gather_at_indices


def heatmap_nms(heatmap: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    """Fast 3x3 max-pooling local peak extraction on center heatmaps."""
    pad = (kernel - 1) // 2
    hmax = F.max_pool2d(heatmap, kernel_size=kernel, stride=1, padding=pad)
    keep = (hmax == heatmap).float()
    return heatmap * keep


def box_iou_np(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix `(N, M)` between `boxes1 (N, 4)` and `boxes2 (M, 4)`."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(
        0.0, boxes1[:, 3] - boxes1[:, 1]
    )
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(
        0.0, boxes2[:, 3] - boxes2[:, 1]
    )

    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-8), 0.0)


def class_aware_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    iou_threshold: float = 0.50,
) -> np.ndarray:
    """Apply greedy Non-Maximum Suppression independently per predicted class."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)

    keep_indices: List[int] = []
    for cls_id in np.unique(labels):
        cls_mask = np.where(labels == cls_id)[0]
        cls_boxes = boxes[cls_mask]
        cls_scores = scores[cls_mask]
        order = cls_scores.argsort()[::-1]

        while order.size > 0:
            i = order[0]
            keep_indices.append(int(cls_mask[i]))
            if order.size == 1:
                break
            ious = box_iou_np(cls_boxes[i : i + 1], cls_boxes[order[1:]])[0]
            remaining = np.where(ious <= iou_threshold)[0]
            order = order[remaining + 1]

    # Sort final kept indices by confidence descending
    keep_arr = np.array(keep_indices, dtype=np.int64)
    if len(keep_arr) > 0:
        keep_arr = keep_arr[np.argsort(-scores[keep_arr])]
    return keep_arr


@torch.no_grad()
def decode_centernet_predictions(
    outputs: Dict[str, torch.Tensor],
    orig_sizes: List[Tuple[int, int]],
    input_size: Tuple[int, int],
    down_stride: int = 4,
    topk: int = 50,
    conf_threshold: float = 0.25,
    nms_iou_threshold: float = 0.50,
) -> List[Dict[str, np.ndarray]]:
    """Decode model head tensors into original-image `(x1, y1, x2, y2)` boxes, labels, and scores."""
    hm_prob = torch.sigmoid(outputs["hm_logits"].float())
    hm_peaks = heatmap_nms(hm_prob, kernel=3)

    bsz, num_classes, feat_h, feat_w = hm_peaks.shape
    in_w, in_h = input_size

    # Top-K peaks across all (class, y, x) entries
    flat_scores, flat_all_idx = torch.topk(hm_peaks.view(bsz, -1), k=min(topk, num_classes * feat_h * feat_w))
    cls_ids = (flat_all_idx // (feat_h * feat_w)).long()
    spatial_ind = (flat_all_idx % (feat_h * feat_w)).long()

    ys = (spatial_ind // feat_w).float()
    xs = (spatial_ind % feat_w).float()

    wh = gather_at_indices(outputs["wh"].float(), spatial_ind)  # (B, K, 2)
    off = gather_at_indices(outputs["off"].float(), spatial_ind)  # (B, K, 2)

    cx = xs + off[:, :, 0]
    cy = ys + off[:, :, 1]
    bw = wh[:, :, 0]
    bh = wh[:, :, 1]

    # Convert from feature grid units to network pixel coordinates
    x1 = (cx - 0.5 * bw) * down_stride
    y1 = (cy - 0.5 * bh) * down_stride
    x2 = (cx + 0.5 * bw) * down_stride
    y2 = (cy + 0.5 * bh) * down_stride
    boxes_net = torch.stack([x1, y1, x2, y2], dim=-1).cpu().numpy()
    scores_np = flat_scores.cpu().numpy()
    labels_np = cls_ids.cpu().numpy()

    results: List[Dict[str, np.ndarray]] = []
    for b in range(bsz):
        orig_w, orig_h = orig_sizes[b]
        sx = float(orig_w) / float(in_w)
        sy = float(orig_h) / float(in_h)

        mask = scores_np[b] >= conf_threshold
        b_boxes = boxes_net[b][mask].copy()
        b_scores = scores_np[b][mask].copy()
        b_labels = labels_np[b][mask].copy()

        if len(b_boxes) > 0:
            b_boxes[:, [0, 2]] = np.clip(b_boxes[:, [0, 2]] * sx, 0.0, float(orig_w))
            b_boxes[:, [1, 3]] = np.clip(b_boxes[:, [1, 3]] * sy, 0.0, float(orig_h))
            valid_area = (b_boxes[:, 2] - b_boxes[:, 0] >= 2.0) & (
                b_boxes[:, 3] - b_boxes[:, 1] >= 2.0
            )
            b_boxes = b_boxes[valid_area]
            b_scores = b_scores[valid_area]
            b_labels = b_labels[valid_area]

            keep = class_aware_nms(b_boxes, b_scores, b_labels, iou_threshold=nms_iou_threshold)
            b_boxes = b_boxes[keep]
            b_scores = b_scores[keep]
            b_labels = b_labels[keep]

        results.append(
            {
                "boxes": b_boxes.astype(np.float32),
                "scores": b_scores.astype(np.float32),
                "labels": b_labels.astype(np.int64),
            }
        )
    return results


def compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO-style 101-point interpolated Average Precision."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))

    # Make precision monotonically non-increasing
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    recall_thresholds = np.linspace(0.0, 1.0, 101)
    inds = np.searchsorted(mrec, recall_thresholds, side="left")
    ap_vals = np.array([mpre[idx] if idx < len(mpre) else 0.0 for idx in inds], dtype=np.float64)
    return float(np.mean(ap_vals))


def evaluate_detections(
    predictions: List[Dict[str, np.ndarray]],
    ground_truths: List[Dict[str, np.ndarray]],
    num_classes: int = 4,
    op_conf_threshold: float = 0.30,
) -> Dict[str, Any]:
    """Compute Precision, Recall, F1 (at `op_conf_threshold` & IoU=0.5), mAP@0.5, and mAP@0.5:0.95."""
    iou_thresholds = np.round(np.arange(0.50, 0.96, 0.05), 2)
    ap_matrix = np.full((num_classes, len(iou_thresholds)), np.nan, dtype=np.float64)

    # Also track operating-point TP / FP / FN at IoU=0.50 and confidence >= op_conf_threshold
    total_tp_50 = 0
    total_fp_50 = 0
    total_gt_all = 0
    per_class_op: Dict[str, Dict[str, float]] = {}

    for cls_id in range(num_classes):
        cls_name = CATEGORY_NAMES[cls_id]
        # Collect GT boxes per image for this class
        gt_by_img: Dict[int, np.ndarray] = {}
        num_gt_cls = 0
        for img_idx, gt in enumerate(ground_truths):
            mask = gt["labels"] == cls_id
            cls_gt_boxes = gt["boxes"][mask]
            gt_by_img[img_idx] = cls_gt_boxes
            num_gt_cls += len(cls_gt_boxes)

        total_gt_all += num_gt_cls

        # Collect all predictions for this class across dataset
        pred_records: List[Tuple[float, int, np.ndarray]] = []
        for img_idx, pred in enumerate(predictions):
            mask = pred["labels"] == cls_id
            for box, score in zip(pred["boxes"][mask], pred["scores"][mask]):
                pred_records.append((float(score), img_idx, box))

        pred_records.sort(key=lambda x: -x[0])

        if num_gt_cls == 0:
            per_class_op[cls_name] = {"precision": 0.0, "recall": 0.0, "ap50": 0.0, "ap50_95": 0.0}
            continue

        for t_idx, iou_thr in enumerate(iou_thresholds):
            matched_gt = {img_idx: np.zeros(len(boxes), dtype=bool) for img_idx, boxes in gt_by_img.items()}
            tp = np.zeros(len(pred_records), dtype=np.float64)
            fp = np.zeros(len(pred_records), dtype=np.float64)

            for p_idx, (score, img_idx, p_box) in enumerate(pred_records):
                gt_boxes = gt_by_img[img_idx]
                if len(gt_boxes) == 0:
                    fp[p_idx] = 1.0
                    continue

                ious = box_iou_np(p_box[None, :], gt_boxes)[0]
                best_gt_idx = int(np.argmax(ious))
                best_iou = float(ious[best_gt_idx])

                if best_iou >= iou_thr and not matched_gt[img_idx][best_gt_idx]:
                    tp[p_idx] = 1.0
                    matched_gt[img_idx][best_gt_idx] = True
                else:
                    fp[p_idx] = 1.0

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recalls = tp_cum / float(num_gt_cls)
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)
            ap_matrix[cls_id, t_idx] = compute_ap_101(recalls, precisions)

            # Record operating-point TP / FP at IoU=0.50
            if t_idx == 0:
                op_mask = np.array([r[0] >= op_conf_threshold for r in pred_records], dtype=bool)
                cls_tp = int(tp[op_mask].sum()) if len(tp) > 0 else 0
                cls_fp = int(fp[op_mask].sum()) if len(fp) > 0 else 0
                total_tp_50 += cls_tp
                total_fp_50 += cls_fp
                cls_prec = cls_tp / max(cls_tp + cls_fp, 1) if (cls_tp + cls_fp) > 0 else 0.0
                cls_rec = cls_tp / float(num_gt_cls)
                per_class_op[cls_name] = {
                    "num_gt": num_gt_cls,
                    "tp": cls_tp,
                    "fp": cls_fp,
                    "fn": num_gt_cls - cls_tp,
                    "precision": round(float(cls_prec), 4),
                    "recall": round(float(cls_rec), 4),
                    "ap50": 0.0,  # filled right after loop
                    "ap50_95": 0.0,
                }

        per_class_op[cls_name]["ap50"] = round(float(ap_matrix[cls_id, 0]), 4)
        per_class_op[cls_name]["ap50_95"] = round(float(np.nanmean(ap_matrix[cls_id])), 4)

    overall_precision = total_tp_50 / max(total_tp_50 + total_fp_50, 1) if (total_tp_50 + total_fp_50) > 0 else 0.0
    overall_recall = total_tp_50 / max(total_gt_all, 1)
    overall_f1 = (
        2.0 * overall_precision * overall_recall / max(overall_precision + overall_recall, 1e-8)
    )
    map_50 = float(np.nanmean(ap_matrix[:, 0]))
    map_50_95 = float(np.nanmean(ap_matrix))

    return {
        "precision": round(float(overall_precision), 4),
        "recall": round(float(overall_recall), 4),
        "f1": round(float(overall_f1), 4),
        "mAP@0.5": round(map_50, 4),
        "mAP@0.5:0.95": round(map_50_95, 4),
        "operating_conf_threshold": op_conf_threshold,
        "total_gt": int(total_gt_all),
        "total_tp": int(total_tp_50),
        "total_fp": int(total_fp_50),
        "total_fn": int(total_gt_all - total_tp_50),
        "per_class": per_class_op,
    }
