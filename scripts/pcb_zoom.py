"""Fixed 4x effective linear zoom for 1024px inputs. No annotations needed."""
from pcb_transfer import in_core, global_box

PATCHES = tuple((x, y) for y in range(0, 769, 192) for x in range(0, 769, 192))
SETTINGS = {'base': (1024, 768), 'tile': (256, 192), 'zoom': (256, 768)}


def views(image, arm):
    if image.size != (1024, 1024):
        raise ValueError('Requires 1024 x 1024')
    if arm == 'base':
        yield (0, 0), image
    else:
        if arm not in SETTINGS:
            raise ValueError(arm)
        for x, y in PATCHES:
            yield (x, y), image.crop((x, y, x + 256, y + 256))


def restore(arm, offset, box):
    side = SETTINGS[arm][0]
    offsets = ((0, 0),) if arm == 'base' else PATCHES
    if offset not in offsets:
        raise ValueError('Not an offset for this arm')
    if in_core(box, offset, offsets, side):
        return global_box(box, offset)
    return None
