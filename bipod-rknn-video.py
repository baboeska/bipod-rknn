#!/usr/bin/env python3
"""
Video event extractor using RKNN YOLO11 / YOLO26.

Requires:
    pip install opencv-python tqdm supervision av numpy
    pip install rknn-toolkit-lite2

Example:
    python bipod-video-rknn.py -i ~/Videos -o ~/Video_Events \
        -m ./yolo26s-rk3568.rknn --sample-sec 2.0

BETA! May be glitchy!
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import av
import cv2
import supervision as sv
from tqdm import tqdm
from rknnlite.api import RKNNLite
import numpy as np

# --- CONFIGURATION ---
MODEL_PATH = "./yolo26s-rk3568-int8.rknn"
DEFAULT_SOURCE = "~/Videos"
DEFAULT_OUTPUT = "~/Video_Events"
DEFAULT_CONF = 0.25
DEFAULT_SAMPLE_SEC = 0.5

# Class priority: first matching class wins.
PRIORITY = [
    "person", "car", "bus", "truck",
    "motorcycle", "bicycle", "train", "boat",
    # Livestock and animals
    "cow", "sheep", "horse", "bird", "dog", "cat"
]

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".mjpg"}


def pick_primary(detected):
    """Choose the highest-priority detected class."""
    for class_name in PRIORITY:
        if class_name in detected:
            return class_name
    return sorted(detected)[0] if detected else "empty_or_unknown"


def is_within(path, parent):
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def parse_args():
    parser = argparse.ArgumentParser(prog="bipod-video-rknn")
    parser.add_argument("--input", "-i", default=DEFAULT_SOURCE)
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT)
    parser.add_argument("--model", "-m", default=MODEL_PATH)
    parser.add_argument("--conf", "-c", type=float, default=DEFAULT_CONF)
    parser.add_argument(
        "--sample-sec", type=float, default=DEFAULT_SAMPLE_SEC,
        help="Process 1 frame every X seconds"
    )
    parser.add_argument(
        "--mode", choices=["resize", "tile", "auto"], default="tile",
        help="resize: fast; tile: slow/high accuracy; auto: resize small, tile large"
    )
    parser.add_argument(
        "--tile-threshold", type=int, default=1000,
        help="Tile frames larger than this in auto mode"
    )
    parser.add_argument(
        "--tile-size", type=int, default=640,
        help="Tile dimensions"
    )
    parser.add_argument(
        "--tile-overlap", type=int, default=100,
        help="Tile overlap in pixels"
    )
    parser.add_argument(
        "--max-edge", type=int, default=1920,
        help="Downscale frames larger than this before processing"
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--tile-nms-threshold", type=float, default=0.50)
    return parser.parse_args()


RKNN_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]
RKNN_NAMES = {i: name for i, name in enumerate(RKNN_CLASSES)}


def log_failure(log_path, video_path, reason):
    p = Path(log_path)
    new = not p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "video_file", "reason"])
        w.writerow([
            datetime.now().isoformat(timespec="seconds"),
            str(video_path),
            reason,
        ])


def make_tiles(frame: np.ndarray, tile_size: int, overlap: int):
    h, w = frame.shape[:2]
    if tile_size <= 0 or (h <= tile_size and w <= tile_size):
        yield 0, 0, frame
        return
    step = max(1, tile_size - overlap)
    ys = list(range(0, max(1, h - tile_size + 1), step))
    xs = list(range(0, max(1, w - tile_size + 1), step))
    if not ys or ys[-1] != max(0, h - tile_size):
        ys.append(max(0, h - tile_size))
    if not xs or xs[-1] != max(0, w - tile_size):
        xs.append(max(0, w - tile_size))
    for y in ys:
        for x in xs:
            yield x, y, frame[y: min(h, y + tile_size), x: min(w, x + tile_size)]


def letterbox_with_info(
    img: np.ndarray, new_shape: tuple = (640, 640), color=(114, 114, 114)
):
    """Letterbox resize returning (padded_img, scale_ratio, pad_left, pad_top)."""
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (new_shape[0] - nh) // 2
    bottom = new_shape[0] - nh - top
    left = (new_shape[1] - nw) // 2
    right = new_shape[1] - nw - left
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, r, float(left), float(top)


def _nms_per_class(boxes, scores, class_ids, iou_thresh=0.45):
    """Applies class-aware OpenCV NMS to (N, 4) xyxy boxes."""
    if len(boxes) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=int),
        )
    keep_all = []
    for cid in np.unique(class_ids):
        inds = np.where(class_ids == cid)[0]
        b = boxes[inds]
        rects = np.column_stack(
            [b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]]
        ).tolist()
        selected = cv2.dnn.NMSBoxes(rects, scores[inds].tolist(), 0.001, iou_thresh)
        if selected is not None and len(selected):
            keep_all.extend(inds[np.asarray(selected).reshape(-1)].tolist())
    if not keep_all:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=int),
        )
    keep_idx = np.asarray(keep_all, dtype=int)
    return boxes[keep_idx], scores[keep_idx], class_ids[keep_idx]


def predict_frame(img, args, rknn_lite):
    """RKNN inference with max-edge downscale, resize/tile/auto modes, tile stitching + NMS."""
    long_edge = max(img.shape[:2])

    if long_edge > args.max_edge:
        scale = args.max_edge / long_edge
        new_size = (
            max(1, int(img.shape[1] * scale)),
            max(1, int(img.shape[0] * scale)),
        )
        img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)

    use_tiles = (
        args.mode == "tile"
        or (args.mode == "auto" and max(img.shape[:2]) >= args.tile_threshold)
    )

    if use_tiles:
        tile_iter = make_tiles(img, args.tile_size, args.tile_overlap)
    else:
        tile_iter = [(0, 0, img)]

    boxes = []
    scores = []
    classes = []

    for ox, oy, tile in tile_iter:
        tile_rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
        tile_lb, ratio, pad_left, pad_top = letterbox_with_info(
            tile_rgb, (args.imgsz, args.imgsz)
        )
        img_input = np.expand_dims(tile_lb, axis=0).astype(np.uint8)

        outputs = rknn_lite.inference(inputs=[img_input], data_format="nhwc")

        xyxy, confs, cls_ids = decode_rknn_outputs(
            outputs,
            conf_thresh=args.conf,
            imgsz=args.imgsz,
            iou_thresh=args.iou,
        )

        if len(xyxy) == 0:
            continue

        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad_left) / ratio + ox
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad_top) / ratio + oy

        boxes.extend(xyxy.tolist())
        scores.extend(confs.tolist())
        classes.extend(cls_ids.tolist())

    if not boxes:
        return sv.Detections.empty(), img

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    classes = np.asarray(classes, dtype=int)

    boxes, scores, classes = _nms_per_class(
        boxes, scores, classes, args.tile_nms_threshold
    )

    detections = sv.Detections(
        xyxy=boxes,
        confidence=scores,
        class_id=classes,
    )
    return detections, img


def _dfl_decode_boxes(box_tensor, reg_max=16):
    n = box_tensor.shape[0]
    probs = box_tensor.reshape(n, 4, reg_max)
    probs = np.exp(probs - np.max(probs, axis=-1, keepdims=True))
    probs /= np.sum(probs, axis=-1, keepdims=True)
    bins = np.arange(reg_max, dtype=np.float32).reshape(1, 1, reg_max)
    return np.sum(probs * bins, axis=-1)


def _decode_yolo26_split(outputs, conf_thresh, imgsz, iou_thresh, debug=False):
    """Decodes YOLO26 split-head RKNN exports.

    Box channels are (left, top, right, bottom) distances in **stride units**
    (matching YOLO11 RKNN Model Zoo convention), relative to the anchor cell
    center. Multiply by stride to get pixel distances in letterboxed space.

    Class logits -> sigmoid, then 8-neighbor peak filter before thresholding.
    """
    all_boxes, all_scores, all_cids = [], [], []

    for i in range(3):
        box = np.squeeze(outputs[i], axis=0)        # (4, H, W)
        cls = np.squeeze(outputs[i + 3], axis=0)    # (C, H, W)
        _, H, W = box.shape
        stride = imgsz / float(H)

        if cls.max() > 1.0 or cls.min() < 0.0:
            cls = 1.0 / (1.0 + np.exp(-cls))

        max_scores = np.max(cls, axis=0)
        cids = np.argmax(cls, axis=0)

        # ---- 8-neighbor local-maximum filter ----
        padded = np.pad(max_scores, 1, mode="constant", constant_values=-1.0)
        local_max = np.ones_like(max_scores, dtype=bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                neighbor = padded[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
                local_max &= max_scores >= neighbor

        mask = (max_scores >= conf_thresh) & local_max
        ys, xs = np.where(mask)

        if debug:
            print(f"    scale {i} ({H}x{W}): stride={stride} "
                  f"sig_max={float(cls.max()):.3f} after_peak={len(ys)}")

        if len(ys) == 0:
            continue

        ltrb = box[:, ys, xs].T.astype(np.float32)

        # Anchor center in pixel space
        gx = (xs.astype(np.float32) + 0.5) * stride
        gy = (ys.astype(np.float32) + 0.5) * stride

        # ltrb is in stride units -> scale to pixels
        x1 = gx - ltrb[:, 0] * stride
        y1 = gy - ltrb[:, 1] * stride
        x2 = gx + ltrb[:, 2] * stride
        y2 = gy + ltrb[:, 3] * stride

        all_boxes.append(np.stack([x1, y1, x2, y2], axis=-1))
        all_scores.append(max_scores[ys, xs].astype(np.float32))
        all_cids.append(cids[ys, xs].astype(int))

    if not all_boxes:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=int),
        )

    return _nms_per_class(
        np.concatenate(all_boxes, axis=0),
        np.concatenate(all_scores, axis=0),
        np.concatenate(all_cids, axis=0),
        iou_thresh=iou_thresh,
    )


def decode_rknn_outputs(outputs, conf_thresh, imgsz, iou_thresh=0.45):
    """Decodes RKNN YOLO outputs into (xyxy, scores, class_ids) in letterboxed input space."""
    if not outputs:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=int),
        )
    # Decoupled INT8 Head: [boxes (1, 4, 8400), class_scores (1, 80, 8400)]
    if len(outputs) == 2 and outputs[0].ndim == 3 and outputs[1].ndim == 3:
        outputs = [np.concatenate([outputs[0], outputs[1]], axis=1)]


    first = outputs[0]

    # Case A: Rockchip RKNN Model Zoo 9-output format (3 scales x [box(64), cls(C), obj(1)])
    if len(outputs) == 9 and first.ndim == 4 and first.shape[1] == 64:
        all_boxes, all_scores, all_cids = [], [], []
        for i in range(0, 9, 3):
            box = np.squeeze(outputs[i], axis=0)
            cls = np.squeeze(outputs[i + 1], axis=0)
            obj = np.squeeze(outputs[i + 2], axis=0)
            if obj.ndim == 2:
                obj = obj[None, :, :]

            _, H, W = box.shape
            stride = imgsz / float(H)

            conf = cls # conf = obj * cls
            max_scores = np.max(conf, axis=0)
            cids = np.argmax(conf, axis=0)

            ys, xs = np.where(max_scores >= conf_thresh)
            if len(ys) == 0:
                continue

            valid_box = box[:, ys, xs].T
            ltrb = _dfl_decode_boxes(valid_box, reg_max=16)

            gx = xs.astype(np.float32) + 0.5
            gy = ys.astype(np.float32) + 0.5
            x1 = (gx - ltrb[:, 0]) * stride
            y1 = (gy - ltrb[:, 1]) * stride
            x2 = (gx + ltrb[:, 2]) * stride
            y2 = (gy + ltrb[:, 3]) * stride

            all_boxes.append(np.stack([x1, y1, x2, y2], axis=-1))
            all_scores.append(max_scores[ys, xs].astype(np.float32))
            all_cids.append(cids[ys, xs].astype(int))

        if not all_boxes:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=int),
            )
        return _nms_per_class(
            np.concatenate(all_boxes, axis=0),
            np.concatenate(all_scores, axis=0),
            np.concatenate(all_cids, axis=0),
            iou_thresh=iou_thresh,
        )

    # Case A2: YOLO26 split-head format
    if (
        len(outputs) == 6
        and first.ndim == 4
        and first.shape[1] == 4
        and outputs[3].ndim == 4
        and outputs[3].shape[1] == len(RKNN_CLASSES)
    ):
        return _decode_yolo26_split(outputs, conf_thresh, imgsz, iou_thresh)

    # Case B: End-to-End RKNN export (1, N, 6)
    if first.ndim == 3 and first.shape[2] == 6:
        o = np.squeeze(first, axis=0)
        keep = o[:, 4] >= conf_thresh
        o = o[keep]
        return (
            o[:, :4].astype(np.float32),
            o[:, 4].astype(np.float32),
            o[:, 5].astype(int),
        )

    # Case C: Single fused raw tensor (1, 84, 8400) or (1, 8400, 84)
    if 84 in first.shape:
        o = np.squeeze(first)
        if o.shape[0] == 84:
            o = o.T
        class_scores = o[:, 4:]
        cids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(o)), cids]
        keep = scores >= conf_thresh
        if not np.any(keep):
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=int),
            )
        cx, cy, w, h = o[keep, 0], o[keep, 1], o[keep, 2], o[keep, 3]
        boxes = np.stack(
            [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1
        ).astype(np.float32)
        return _nms_per_class(
            boxes, scores[keep].astype(np.float32), cids[keep].astype(int),
            iou_thresh=iou_thresh,
        )

    raise ValueError(f"Unrecognized RKNN model output shapes: {[x.shape for x in outputs]}")


def process_video(video_path, args, snapshot_dir, rknn_lite, class_names):
    video_basename = os.path.basename(video_path)
    active_tracks = {}

    with av.open(video_path) as container:
        try:
            stream = container.streams.video[0]
        except Exception as e:
            raise ValueError(f"FFmpeg failed to find a video stream: {e}")

        if stream.average_rate is None:
            raise ValueError("Could not determine the video's average frame rate")

        native_fps = float(stream.average_rate)
        if native_fps <= 0:
            raise ValueError(f"Invalid video frame rate: {native_fps}")

        frames_to_skip = max(1, round(native_fps * args.sample_sec))
        sampled_fps = max(1, round(native_fps / frames_to_skip))
        tracker = sv.ByteTrack(
            frame_rate=sampled_fps,
            lost_track_buffer=int(sampled_fps * 10),
            track_activation_threshold=0.25,
            minimum_matching_threshold=0.5,
            minimum_consecutive_frames=1,
        )
        frame_idx = 0

        try:
            for frame in container.decode(video=0):
                if frame_idx % frames_to_skip != 0:
                    frame_idx += 1
                    continue

                img = frame.to_ndarray(format="bgr24")
                timestamp_sec = (
                    float(frame.time)
                    if frame.time is not None
                    else frame_idx / native_fps
                )

                detections, proc_img = predict_frame(img, args, rknn_lite)
                detections = tracker.update_with_detections(detections)

                if detections.tracker_id is not None:
                    for xyxy, conf, cls_id, track_id in zip(
                        detections.xyxy,
                        detections.confidence,
                        detections.class_id,
                        detections.tracker_id,
                    ):
                        track_id = int(track_id)
                        cls_idx = int(cls_id)
                        class_name = str(class_names.get(cls_idx, cls_idx))
                        conf_float = float(conf)

                        if track_id not in active_tracks:
                            active_tracks[track_id] = {
                                "class_name": class_name,
                                "start_time": timestamp_sec,
                                "last_seen": timestamp_sec,
                                "peak_conf": -1.0,
                                "peak_crop_bytes": b"",
                                "snapshot_file": "",
                            }

                        active_tracks[track_id]["last_seen"] = timestamp_sec

                        if conf_float > active_tracks[track_id]["peak_conf"]:
                            x1, y1, x2, y2 = map(int, xyxy)
                            pad_x = int((x2 - x1) * 0.1)
                            pad_y = int((y2 - y1) * 0.1)

                            cx1 = max(0, x1 - pad_x)
                            cy1 = max(0, y1 - pad_y)
                            cx2 = min(proc_img.shape[1], x2 + pad_x)
                            cy2 = min(proc_img.shape[0], y2 + pad_y)

                            crop = proc_img[cy1:cy2, cx1:cx2]
                            if crop.size > 0:
                                ok, buf = cv2.imencode(".jpg", crop)
                                if ok:
                                    active_tracks[track_id]["peak_conf"] = conf_float
                                    active_tracks[track_id]["peak_crop_bytes"] = buf.tobytes()

                frame_idx += 1

        except Exception as e:
            raise RuntimeError(f"Error decoding frames in {video_basename}: {e}")

    for track_id, data in active_tracks.items():
        if data["peak_crop_bytes"]:
            snap_name = (
                f"{Path(video_basename).stem}"
                f"_track{track_id}_{data['class_name']}.jpg"
            )
            snap_path = os.path.join(snapshot_dir, snap_name)
            with open(snap_path, "wb") as f:
                f.write(data["peak_crop_bytes"])
            data["snapshot_file"] = snap_name
        else:
            data["snapshot_file"] = ""

    class_counts = Counter()
    for data in active_tracks.values():
        class_counts[data["class_name"]] += 1

    video_primary_class = pick_primary(set(class_counts.keys()))

    events = []
    for track_id, data in active_tracks.items():
        start_sec = round(float(data["start_time"]), 3)
        end_sec = round(float(data["last_seen"]), 3)
        events.append({
            "video_file": video_basename,
            "video_primary_class": video_primary_class,
            "class_name": data["class_name"],
            "start_time_sec": start_sec,
            "end_time_sec": end_sec,
            "duration_sec": round(max(0.0, end_sec - start_sec), 3),
            "peak_confidence": round(max(0.0, float(data["peak_conf"])), 4),
            "track_id": track_id,
            "snapshot_file": data["snapshot_file"],
        })

    summary = {
        "video_file": video_basename,
        "primary_class": video_primary_class,
        "total_unique_objects": len(active_tracks),
        "class_counts": dict(class_counts),
        "unique_track_ids": len(active_tracks),
        "sampled_fps": sampled_fps,
    }

    return events, summary


def main():
    args = parse_args()
    if args.sample_sec <= 0:
        print("Error: --sample-sec must be greater than zero.", file=sys.stderr)
        return 2
    if args.tile_size <= 0 or args.max_edge <= 0 or args.tile_threshold <= 0:
        print("Error: tile-size, max-edge, and tile-threshold must be positive.", file=sys.stderr)
        return 2
    if not 0 <= args.tile_overlap < args.tile_size:
        print("Error: tile-overlap must be >= 0 and smaller than tile-size.", file=sys.stderr)
        return 2

    cumulative_counts = Counter()
    source_dir = os.path.abspath(os.path.expanduser(args.input))
    output_root = os.path.abspath(os.path.expanduser(args.output))
    model_path = os.path.abspath(os.path.expanduser(args.model))

    if is_within(output_root, source_dir):
        print("Error: output directory cannot be inside the input directory.", file=sys.stderr)
        return 2
    if not os.path.isdir(source_dir):
        print(f"Error: source directory does not exist: {source_dir}", file=sys.stderr)
        return 1
    if not os.path.exists(model_path):
        print(f"Error: model path not found: {model_path}", file=sys.stderr)
        return 1

    snapshot_dir = os.path.join(output_root, "snapshots")
    os.makedirs(snapshot_dir, exist_ok=True)

    csv_out = os.path.join(output_root, "events.csv")
    csv_sum = os.path.join(output_root, "video_summary.csv")
    csv_err = os.path.join(output_root, "failures.csv")

    print(f"--> Loading RKNN model: {model_path}")

    rknn_lite = RKNNLite()

    if rknn_lite.load_rknn(model_path) != 0:
        raise RuntimeError(f"Failed loading RKNN model {model_path}")
    if rknn_lite.init_runtime() != 0:
        raise RuntimeError("Failed initializing RKNN runtime")

    class_names = RKNN_NAMES

    print(f"--> Scanning for videos in {source_dir}...")
    all_videos = []
    for root, dirs, files in os.walk(source_dir):
        dirs[:] = [d for d in dirs if not is_within(os.path.join(root, d), output_root)]
        for f in files:
            if Path(f).suffix.lower() in VIDEO_EXTENSIONS:
                all_videos.append(os.path.join(root, f))

    all_videos.sort()
    print(
        f"--> Found {len(all_videos)} videos. "
        f"Mode: {args.mode}, Sample: {args.sample_sec}s"
    )

    file_exists = os.path.exists(csv_out)
    csv_file = open(csv_out, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=[
        "video_file", "video_primary_class", "class_name",
        "start_time_sec", "end_time_sec", "duration_sec",
        "peak_confidence", "track_id", "snapshot_file",
    ])
    if not file_exists:
        writer.writeheader()

    summary_exists = os.path.exists(csv_sum)
    summary_file = open(csv_sum, "a", newline="", encoding="utf-8")
    summary_writer = csv.DictWriter(summary_file, fieldnames=[
        "video_file", "primary_class", "total_unique_objects",
        "unique_track_ids", "sampled_fps", "class_counts",
    ])
    if not summary_exists:
        summary_writer.writeheader()

    try:
        pbar = tqdm(all_videos, desc="Processing Videos", unit="vid")

        for vid_path in pbar:
            try:
                events, summary = process_video(
                    vid_path, args, snapshot_dir, rknn_lite, class_names,
                )

                for event in events:
                    writer.writerow(event)
                csv_file.flush()

                summary_writer.writerow({
                    "video_file": summary["video_file"],
                    "primary_class": summary["primary_class"],
                    "total_unique_objects": summary["total_unique_objects"],
                    "unique_track_ids": summary["unique_track_ids"],
                    "sampled_fps": summary["sampled_fps"],
                    "class_counts": json.dumps(summary["class_counts"], sort_keys=True),
                })
                cumulative_counts.update(summary["class_counts"])
                summary_file.flush()

                running_total = sum(cumulative_counts.values())
                running_text = ", ".join(
                    f"{name}:{count}"
                    for name, count in cumulative_counts.most_common()
                )
                pbar.set_postfix_str(
                    f"video={summary['primary_class']} "
                    f"({summary['total_unique_objects']}) | "
                    f"total={running_total} | {running_text}"
                )

            except Exception as e:
                print(
                    f"\n[skip] {os.path.basename(vid_path)}: {e}",
                    file=sys.stderr,
                )
                log_failure(csv_err, vid_path, str(e))

    finally:
        csv_file.close()
        summary_file.close()
        rknn_lite.release()

    print(f"\nAll done! Events saved to: {csv_out}")
    print(f"Video summaries saved to: {csv_sum}")
    print(f"Snapshots saved to: {snapshot_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
