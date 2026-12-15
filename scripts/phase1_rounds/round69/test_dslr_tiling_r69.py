"""Unit tests for R69 DSLR ROI tiling, midline ownership, inverse mapping, NMS, and VLM parsers."""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dslr_tiling_r69 import (
    PAD_RGB,
    compute_board_roi,
    generate_padded_tiles_768,
    inverse_map_box_from_tile,
    inverse_map_box_from_whole,
    parse_deepseek_json_output,
    parse_qwen2_native_output,
    parse_qwen3_json_output,
    reconstruct_board_from_tile_preds,
    render_tile_image,
    same_class_nms,
    tile_owns_center,
)


def test_grid_partition_and_padding() -> None:
    roi = [100, 200, 100 + 3489, 200 + 1926]
    tiles, stride = generate_padded_tiles_768(roi, tile_size=768, overlap=0.20)
    assert stride == 614
    assert len(tiles) == 18, f"Expected 18 tiles for 3489x1926, got {len(tiles)}"

    # Every integer point in [rx1, rx2) x [ry1, ry2) must belong to EXACLTY one tile
    rx1, ry1, rx2, ry2 = roi
    for px in range(rx1, rx2, 23):
        for py in range(ry1, ry2, 23):
            owners = [t.tile_index for t in tiles if tile_owns_center(t, float(px), float(py))]
            assert len(owners) == 1, f"Point ({px},{py}) has owners={owners}"

    # Also test exact midline boundary points between col 0 and col 1
    mid_x = 0.5 * ((tiles[0].roi_x1 + 768) + tiles[1].roi_x1)
    owners_mid = [t.tile_index for t in tiles if tile_owns_center(t, mid_x, float(ry1 + 10))]
    assert owners_mid == [1], f"Midline left-closed/right-open failed: {owners_mid}"

    # Test edge padding rendering and padding center rejection
    board = Image.new("RGB", (4000, 2500), (10, 40, 10))
    last_tile = tiles[-1]
    assert last_tile.valid_w < 768 and last_tile.valid_h < 768
    tile_img = render_tile_image(board, last_tile)
    assert tile_img.size == (768, 768)
    assert tile_img.getpixel((767, 767)) == PAD_RGB

    # Box whose center lies in padding must be rejected
    in_pad = inverse_map_box_from_tile([950, 950, 990, 990], last_tile)
    assert in_pad is None, f"Box in padding should be rejected, got {in_pad}"


def test_roundtrip_inverse_mapping_and_nms() -> None:
    roi = [50, 80, 50 + 1400, 80 + 900]
    tiles, _ = generate_padded_tiles_768(roi, tile_size=768, overlap=0.20)
    t0 = tiles[0]
    # Box inside valid content
    true_gx1, true_gy1, true_gx2, true_gy2 = 200.0, 250.0, 280.0, 310.0
    nx1 = ((true_gx1 - t0.roi_x1) / 768.0) * 1000.0
    ny1 = ((true_gy1 - t0.roi_y1) / 768.0) * 1000.0
    nx2 = ((true_gx2 - t0.roi_x1) / 768.0) * 1000.0
    ny2 = ((true_gy2 - t0.roi_y1) / 768.0) * 1000.0
    mapped = inverse_map_box_from_tile([nx1, ny1, nx2, ny2], t0)
    assert mapped is not None
    for a, b in zip(mapped["bbox"], [true_gx1, true_gy1, true_gx2, true_gy2]):
        assert abs(a - b) < 0.01

    # Whole-board mapping accuracy
    w_mapped = inverse_map_box_from_whole([100, 200, 300, 500], roi)
    assert w_mapped == [50 + 140.0, 80 + 180.0, 50 + 420.0, 80 + 450.0]

    # Reconstruction stages + same-class NMS
    # Place duplicate resistor inside col 0 and col 1 around midline, plus overlapping same-class & diff-class
    mid_gx = tiles[0].own_gx2
    t1 = tiles[1]
    preds = {
        0: [
            {"label": "resistor", "norm_box": [((mid_gx - 60 - t0.roi_x1) / 768) * 1000, 100, ((mid_gx - 10 - t0.roi_x1) / 768) * 1000, 160], "score": 0.9},
            {"label": "capacitor", "norm_box": [100, 100, 180, 160], "score": 0.8},
            {"label": "capacitor", "norm_box": [102, 102, 178, 158], "score": 0.7},  # heavy overlap same class -> suppressed
        ],
        1: [
            # Center shifted right of midline -> owned by tile 1, clipped & NMS checked
            {"label": "resistor", "norm_box": [((mid_gx + 5 - t1.roi_x1) / 768) * 1000, 100, ((mid_gx + 55 - t1.roi_x1) / 768) * 1000, 160], "score": 0.85},
            # Center left of midline -> dropped in midline_owned stage
            {"label": "inductor", "norm_box": [((mid_gx - 50 - t1.roi_x1) / 768) * 1000, 200, ((mid_gx - 10 - t1.roi_x1) / 768) * 1000, 260], "score": 0.95},
        ],
    }
    rec = reconstruct_board_from_tile_preds(tiles, preds, iou_thresh=0.50)
    assert rec["counts"]["raw_global"] == 5
    assert rec["counts"]["midline_owned"] == 4
    assert rec["counts"]["post_nms"] == 3


def test_parsers() -> None:
    q3_ok = parse_qwen3_json_output('```json\n[{"bbox_2d": [10, 20, 50, 60], "label": "Resistor"}, {"bbox_2d": [100, 100, 200, 200], "label": "ic"}]\n```')
    assert len(q3_ok["items"]) == 2 and q3_ok["parse_status"] == "ok"

    q3_trunc = parse_qwen3_json_output('[{"bbox_2d": [10, 20, 50, 60], "label": "capacitor"}, {"bbox_2d": [1, 2', stopped_cleanly=False)
    assert len(q3_trunc["items"]) == 1 and q3_trunc["parse_status"] == "partial_recovered"

    q3_empty = parse_qwen3_json_output("[]", stopped_cleanly=True)
    assert q3_empty["parse_status"] == "explicit_empty" and q3_empty["items"] == []

    q2_native = parse_qwen2_native_output(
        "<|object_ref_start|>resistor<|object_ref_end|><|box_start|>(12,34),(56,78)<|box_end|>"
        "<|object_ref_start|>diode<|object_ref_end|><|box_start|>(100,200),(150,240)<|box_end|><|im_end|>"
    )
    assert len(q2_native["items"]) == 2 and q2_native["format_used"] == "qwen2_native_tags"

    ds_ok = parse_deepseek_json_output('[{"bbox_2d": [50, 60, 90, 120], "label": "transistor"}]<｜end▁of▁sentence｜>')
    assert len(ds_ok["items"]) == 1 and ds_ok["items"][0]["label"] == "transistor"

    ds_tag = parse_deepseek_json_output("<|ref|>inductor<|/ref|><|det|>[[20, 30, 80, 90]]<|/det|>")
    assert len(ds_tag["items"]) == 1 and ds_tag["format_used"] == "deepseek_ref_det_fallback"


def test_roi_synthetic() -> None:
    tmp_dir = SCRIPTS_DIR.parent / "raw"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    p = tmp_dir / "_tmp_roi_test.png"
    im = Image.new("RGB", (300, 200), (255, 255, 255))
    for x in range(100, 200):
        for y in range(60, 140):
            im.putpixel((x, y), (30, 80, 40))
    im.save(p)
    roi_info = compute_board_roi(p, roi_pad=10, white_thresh=248)
    assert roi_info["roi_box"] == [90, 50, 210, 150], roi_info
    p.unlink()


if __name__ == "__main__":
    test_grid_partition_and_padding()
    test_roundtrip_inverse_mapping_and_nms()
    test_parsers()
    test_roi_synthetic()
    print("DSLR_TILING_TESTS_OK")
