"""Locality control for frozen visual tokens. Does not use language-model outputs."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def unfold_tokens(t, h, w):
    """Qwen vision packs each 2x2 neighborhood contiguously before the merger."""
    if t.ndim != 2 or min(h, w) < 2 or h % 2 or w % 2 or len(t) % (h*w):
        raise ValueError('Invalid packed tensor or grid')
    z = t.reshape(-1, h//2, w//2, 2, 2, t.shape[-1])
    return z.permute(0, 5, 1, 3, 2, 4).reshape(-1, t.shape[-1], h, w).contiguous()


def block_mean(x):
    return F.interpolate(F.avg_pool2d(x, 2), scale_factor=2, mode='nearest')


class Locator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2048, 96, 1, bias=False),
                                  nn.GroupNorm(8, 96), nn.SiLU(),
                                  nn.Conv2d(96, 96, 3, padding=1, bias=False),
                                  nn.GroupNorm(8, 96), nn.SiLU(),
                                  nn.Conv2d(96, 64, 3, padding=1, bias=False),
                                  nn.GroupNorm(8, 64), nn.SiLU())
        self.head = nn.Conv2d(64, 11, 1)
        with torch.no_grad():
            self.head.bias[0] = -4
            self.head.bias[3:5] = math.log(3)

    def forward(self, x, pooled=False):
        return self.head(self.conv(block_mean(x) if pooled else x)).permute(0, 2, 3, 1)


def targets(rows, grid=32):
    y = torch.zeros((len(rows), grid, grid, 6))
    for index, items in enumerate(rows):
        for k, cx, cy, width, height in sorted(items, key=lambda b: b[3]*b[4]):
            x, t = cx*grid, cy*grid
            y[index, int(t), int(x)] = torch.tensor(
                [1, x-int(x), t-int(t), width*grid, height*grid, k])
    return y


def local_boxes(a):
    return torch.cat([a[:, 1:3].sigmoid(), a[:, 3:5].clamp(-3,4).exp()], 1)


def loss(pred, y, weight, focus):
    active = y[..., 0].bool()
    logits = pred[..., 0]
    bce = F.binary_cross_entropy_with_logits(logits, y[..., 0], reduction='none')
    focal = (bce * (logits.sigmoid() - y[..., 0]).square()).sum() / active.sum().clamp_min(1)
    a, b = pred[active], y[active]
    if not len(a):
        return focal
    box = local_boxes(a)
    half = box[:, 2:] / 2
    ref = b[:, 1:5]
    rhalf = ref[:, 2:] / 2
    hi = torch.minimum(box[:, :2]+half, ref[:, :2]+rhalf)
    lo = torch.maximum(box[:, :2]-half, ref[:, :2]-rhalf)
    inter = (hi-lo).clamp_min(0).prod(1)
    iou = inter / (box[:, 2:].prod(1) + ref[:, 2:].prod(1) - inter + 1e-7)
    loc = (1-iou).mean() + F.l1_loss(box[:, :2], ref[:, :2])
    loc += F.l1_loss(box[:, 2:].log(), ref[:, 2:].log())
    labels = b[:, 5].long()
    cls = F.cross_entropy(a[:, 5:], labels, weight=weight)
    if focus:
        ix = (labels >= 1) & (labels <= 4)
        if ix.any():
            cls += .5 * F.cross_entropy(a[ix, 6:10], labels[ix]-1)
    return focal + 2*loc + cls


def decode(pred, size, conf=.25, nms=.5):
    from torchvision.ops import batched_nms
    import torch
    out = []
    for row in pred:
        prob, cls = row[..., 5:].softmax(-1).max(-1)
        score = row[..., 0].sigmoid() * prob
        keep = score >= conf
        origin = torch.nonzero(keep).flip(1)
        box = local_boxes(row[keep])
        center, extent = box[:, :2]+origin, box[:, 2:]/2
        boxes = torch.cat([center-extent, center+extent], 1).clamp(0, len(row))*(size/len(row))
        scores, labels = score[keep], cls[keep]
        idx = batched_nms(boxes, scores, labels, nms)[:300]
        out.append(torch.cat([boxes[idx], scores[idx,None], labels[idx,None]],1).tolist())
    return out
