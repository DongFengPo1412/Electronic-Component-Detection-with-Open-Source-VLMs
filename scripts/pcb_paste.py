"""Pure batch transform for the one-pass P1 continuation experiment."""
import random
from PIL import Image


def transform(image, boxes, pieces, arm, slot, step):
    """Take class,xc,yc,w,h (normalized). Return canvas and slot-prefixed targets.

    pieces[class_id] is an ordered list of tight real training crops. No test
    images or outputs are used to choose positions, sizes or labels.
    """
    if arm not in ('A', 'B', 'C') or slot not in range(4) or step not in range(144):
        raise ValueError('Unknown training arm, slot or step')
    side = 768 if arm == 'A' or slot < 2 else (384 if slot == 2 else 192)
    margin = (768-side)//2
    canvas = Image.new('RGB', (768, 768), (114,)*3)
    canvas.paste(image.convert('RGB').resize((side, side), Image.Resampling.BILINEAR),
                 (margin, margin))
    targets = [[slot, label, (cx*side+margin)/768, (cy*side+margin)/768,
                width*side/768, height*side/768] for label, cx, cy, width, height in boxes]
    if arm == 'C' and slot >= 2:
        rng = random.Random(426 + step*4 + slot)
        classes = list(range(6))
        rng.shuffle(classes)
        for j, label in enumerate(classes):
            bank = pieces[label]
            patch = bank[(2*step+slot-2) % len(bank)]
            factor = rng.choice([32, 48, 64]) / max(patch.size)
            width, height = [max(1, round(t*factor)) for t in patch.size]
            left = 48 + 240*(j%3) + rng.randrange(84)
            top = (48 if j < 3 else 608) + rng.randrange(64)
            if top+height > margin and top < margin+side:
                raise ValueError('Paste would cover original tile')
            canvas.paste(patch.resize((width, height), Image.Resampling.BILINEAR),
                         (left, top))
            targets.append([slot, label, (left+width/2)/768, (top+height/2)/768,
                            width/768, height/768])
    return canvas, targets
