"""Auxiliary single-positive supervision. Generated with Antigravity and checked against the training run."""
import torch
import torch.nn.functional as F


def extra_loss(pred, ix, iy, classes, boxes):
    batch_idx = torch.arange(pred.shape[0], device=pred.device)
    ix = ix.to(device=pred.device, dtype=torch.long)
    iy = iy.to(device=pred.device, dtype=torch.long)
    classes = classes.to(device=pred.device, dtype=torch.long)
    boxes = boxes.to(device=pred.device, dtype=pred.dtype)

    selected = pred[batch_idx, iy, ix]

    obj_logit = selected[:, 0]
    obj_prob = torch.sigmoid(obj_logit)
    obj_bce = F.binary_cross_entropy_with_logits(
        obj_logit, torch.ones_like(obj_logit), reduction="none"
    )
    obj_loss = (((1.0 - obj_prob) ** 2) * obj_bce).mean()

    cls_logits = selected[:, 5:11]
    cls_loss = F.cross_entropy(cls_logits, classes, reduction="mean")

    pred_xy = torch.sigmoid(selected[:, 1:3])
    pred_wh = torch.exp(selected[:, 3:5].clamp(-3.0, 4.0))

    gt_xy = boxes[:, 0:2]
    gt_wh = boxes[:, 2:4]

    pred_x1 = pred_xy[:, 0] - 0.5 * pred_wh[:, 0]
    pred_y1 = pred_xy[:, 1] - 0.5 * pred_wh[:, 1]
    pred_x2 = pred_xy[:, 0] + 0.5 * pred_wh[:, 0]
    pred_y2 = pred_xy[:, 1] + 0.5 * pred_wh[:, 1]

    gt_x1 = gt_xy[:, 0] - 0.5 * gt_wh[:, 0]
    gt_y1 = gt_xy[:, 1] - 0.5 * gt_wh[:, 1]
    gt_x2 = gt_xy[:, 0] + 0.5 * gt_wh[:, 0]
    gt_y2 = gt_xy[:, 1] + 0.5 * gt_wh[:, 1]

    inter_w = (torch.minimum(pred_x2, gt_x2) - torch.maximum(pred_x1, gt_x1)).clamp(min=0.0)
    inter_h = (torch.minimum(pred_y2, gt_y2) - torch.maximum(pred_y1, gt_y1)).clamp(min=0.0)
    inter = inter_w * inter_h

    pred_area = pred_wh[:, 0] * pred_wh[:, 1]
    gt_area = gt_wh[:, 0] * gt_wh[:, 1]
    union = pred_area + gt_area - inter
    iou = inter / (union + 1e-7)

    iou_loss = (1.0 - iou).mean()
    xy_loss = F.l1_loss(pred_xy, gt_xy, reduction="mean")
    wh_loss = F.l1_loss(
        torch.log(pred_wh), torch.log(gt_wh.clamp(min=1e-7)), reduction="mean"
    )

    return obj_loss + cls_loss + 2.0 * (iou_loss + xy_loss + wh_loss)
