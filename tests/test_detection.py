"""Tiled detection's merge step, with the YOLO network stubbed out."""
import numpy as np

import src.detection as detection_mod
from src.detection import PersonDetector, _tile_fragment_mask


class _Boxes:
    def __init__(self, rows):
        a = np.array(rows, dtype=np.float32).reshape(-1, 5)
        self.xyxy = _T(a[:, :4])
        self.conf = _T(a[:, 4])

    def __len__(self):
        return len(self.xyxy.a)


class _T:
    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Result:
    def __init__(self, rows):
        self.boxes = _Boxes(rows)


def _detector(per_tile_rows):
    d = PersonDetector.__new__(PersonDetector)
    d.device = "cpu"
    d.half = False

    def predict_tiles(frame, origins, conf):
        rows = per_tile_rows[:len(origins)] + [[]] * max(0, len(origins) - len(per_tile_rows))
        return [_Result([r for r in tile if r[4] >= conf]) for tile in rows]
    d._predict_tiles_cpu = predict_tiles
    return d


def test_tiled_confidence_floor_keeps_every_box_above_it(monkeypatch):
    """Regression: the per-box loop variable once shadowed the floor, so NMS
    used the LAST box's confidence as the threshold and dropped everyone
    less confident than it -- 0 of 16 people on a real street frame."""
    monkeypatch.setattr(detection_mod, "TILE_SIZE_PX", 640)
    frame = np.zeros((640, 640, 3), dtype=np.uint8)    # exactly one tile
    rows = [[[10, 10, 50, 110, 0.3], [100, 10, 140, 110, 0.5],
             [200, 10, 240, 110, 0.15], [300, 10, 340, 110, 0.9]]]
    d = _detector(rows)
    assert sorted(x.confidence for x in d.detect_tiled(frame)) == [
        np.float32(0.3), np.float32(0.5), np.float32(0.9)]
    assert len(d.detect_tiled(frame, conf=0.1)) == 4


def test_fragment_cut_by_a_tile_edge_is_merged_into_the_whole_person(monkeypatch):
    """Live street camera: a person close to the camera, taller than the tile
    overlap, came out as a full box (from the tile that saw all of them)
    PLUS a half-body box cut at the neighbouring tile's edge -- two
    'people', and a track that kept hopping between them."""
    monkeypatch.setattr(detection_mod, "TILE_SIZE_PX", 640)
    frame = np.zeros((640, 1152, 3), dtype=np.uint8)   # two tiles: x=0 and x=512
    # tile 1 (x from 512) sees the whole person at x 600..800; tile 0 (x up
    # to 640) sees only a sliver of them, cut at its right edge. IoU 0.2:
    # NMS alone keeps both.
    sliver = [600, 100, 640, 400, 0.6]
    whole_local = [88, 100, 288, 400, 0.9]
    d = _detector([[sliver], [whole_local]])
    boxes = [x.box for x in d.detect_tiled(frame)]
    assert boxes == [(600, 100, 800, 400)]


def test_two_people_side_by_side_at_a_seam_both_survive(monkeypatch):
    monkeypatch.setattr(detection_mod, "TILE_SIZE_PX", 640)
    frame = np.zeros((640, 1152, 3), dtype=np.uint8)
    left = [400, 100, 500, 400, 0.9]                   # tile 0
    right_local = [0, 100, 90, 400, 0.8]               # tile 1: x 512..602, cut at seam
    d = _detector([[left], [right_local]])
    assert len(d.detect_tiled(frame)) == 2


def test_fragment_mask_only_touches_cut_boxes():
    boxes = np.array([[0, 0, 100, 300], [10, 10, 90, 150]], dtype=float)
    assert _tile_fragment_mask(boxes, np.array([False, False])).all()
    assert _tile_fragment_mask(boxes, np.array([False, True])).tolist() == [True, False]
