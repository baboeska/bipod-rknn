#!/usr/bin/env python3
"""Bipod Live v4.22 - supervised multi-camera event recorder (multi-camera fix).

Architecture:
  * One restartable capture process per camera (RTSP/OpenCV reconnection).
  * One supervised inference process sharing a single YOLO model across cameras.
  * Main process owns event recording, pre-event buffers, SQLite archive and cleanup.
  * Bounded IPC queues with active request/generation tracking and recovery.

Changes in v4.22:
  * FIX: inference results are delivered with a blocking put() so one camera's
    result can never be evicted by another camera's result under load.
  * FIX: pending_inference is cleared on ANY result for that camera, even if the
    generation doesn't match (protects against orphaned stale results).
  * FIX: pending_expire reduced from 30s to 10s so a lost result only blacks out
    a camera for a few seconds rather than half a minute.

Designed for Linux first (systemd Type=notify supported); Windows/macOS supported
for interactive testing. Test with one camera before unattended deployment.
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
import queue
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import csv

import cv2
import numpy as np
try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

VERSION = "4.22"
SCRIPT_DIR = Path(__file__).resolve().parent
LOG = logging.getLogger("bipod")

READY_SENTINEL = "__BIPOD_READY__"
HEARTBEAT_SENTINEL = "__BIPOD_INFER_HEARTBEAT__"


def resolve_path(value: str | Path, base: Path = SCRIPT_DIR) -> Path:
    p = Path(os.path.expandvars(str(value))).expanduser()
    return (p if p.is_absolute() else base / p).resolve()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_name(value: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in value).strip("_") or "camera"


def load_config(path: Path) -> dict[str, Any]:
    if yaml is None:
        raise RuntimeError('PyYAML is required to load configuration files (pip install PyYAML)')
    with path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream) or {}
    if not isinstance(cfg, dict):
        raise ValueError("Configuration root must be a YAML mapping")
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    cameras = cfg.get("cameras")
    if not isinstance(cameras, dict) or not cameras:
        raise ValueError("Configure at least one camera under 'cameras'")
    for name, item in cameras.items():
        if not isinstance(item, dict) or "source" not in item or item["source"] in (None, ""):
            raise ValueError(f"Camera {name!r} must have a non-empty 'source'")
        if "confidence" in item and not 0 < float(item["confidence"]) <= 1:
            raise ValueError(f"Camera {name!r} confidence must be >0 and <=1")
        if "interval" in item and float(item["interval"]) <= 0:
            raise ValueError(f"Camera {name!r} interval must be >0")

    detection = cfg.get("detection", {})
    if not 0 < float(detection.get("confidence", 0.4)) <= 1:
        raise ValueError("detection.confidence must be >0 and <=1")
    if float(detection.get("interval", 1.0)) <= 0:
        raise ValueError("detection.interval must be >0")
    if int(detection.get("imgsz", 640)) <= 0:
        raise ValueError("detection.imgsz must be >0")
    overlap = int(detection.get("tile_overlap", 128))
    tile = int(detection.get("tile_size", 640))
    if tile > 0 and not 0 <= overlap < tile:
        raise ValueError("detection.tile_overlap must be >=0 and smaller than tile_size")

    recording = cfg.get("recording", {})
    if float(recording.get("fps", 15)) <= 0:
        raise ValueError("recording.fps must be >0")
    if float(recording.get("prebuffer_seconds", 5)) < 0:
        raise ValueError("recording.prebuffer_seconds must be >=0")
    if float(recording.get("prebuffer_max_mb", 128)) < 0:
        raise ValueError("recording.prebuffer_max_mb must be >=0")
    if float(recording.get("post_event_seconds", 10)) < 0:
        raise ValueError("recording.post_event_seconds must be >=0")
    if float(recording.get("max_event_seconds", 3600)) < 0:
        raise ValueError("recording.max_event_seconds must be >=0")

    tracks = cfg.get("tracks", {})
    if not isinstance(tracks, dict):
        raise ValueError("'tracks' must be a YAML mapping")
    if float(tracks.get("expiry_seconds", 15)) <= 0:
        raise ValueError("tracks.expiry_seconds must be >0")
    if float(tracks.get("min_duration_seconds", 0)) < 0:
        raise ValueError("tracks.min_duration_seconds must be >=0")

    storage = cfg.get("storage", {})
    trigger = float(storage.get("cleanup_trigger_percent", 95))
    target = float(storage.get("cleanup_target_percent", 85))
    if not 0 < target < trigger <= 100:
        raise ValueError("Storage cleanup_target_percent must be below trigger and trigger <=100")
    if float(storage.get("max_size_gb", 100)) < 0:
        raise ValueError("storage.max_size_gb must be >=0")
    if float(storage.get("minimum_free_disk_gb", 10)) < 0:
        raise ValueError("storage.minimum_free_disk_gb must be >=0")

    health = cfg.get("health", {})
    if float(health.get("model_load_timeout_seconds", 180)) <= 0:
        raise ValueError("health.model_load_timeout_seconds must be >0")
    if float(health.get("inference_timeout_seconds", 90)) <= 0:
        raise ValueError("health.inference_timeout_seconds must be >0")
    if float(health.get("camera_frame_timeout_seconds", 45)) <= 0:
        raise ValueError("health.camera_frame_timeout_seconds must be >0")


def sd_notify(message: str) -> None:
    address = os.environ.get("NOTIFY_SOCKET")
    if not address:
        return
    import socket
    if address.startswith("@"):
        address = "\0" + address[1:]
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        sock.connect(address)
        sock.sendall(message.encode("utf-8"))
    except OSError:
        LOG.debug("systemd notify unavailable", exc_info=True)
    finally:
        sock.close()


def put_latest(target: mp.Queue, item: Any) -> Any | None:
    evicted = None
    try:
        target.put_nowait(item)
        return None
    except (queue.Full, ValueError, OSError):
        pass
    try:
        evicted = target.get_nowait()
    except (queue.Empty, ValueError, OSError):
        pass
    try:
        target.put_nowait(item)
    except (queue.Full, ValueError, OSError):
        pass
    return evicted


def close_mp_queue(q: Any) -> None:
    if q is None:
        return
    try:
        while True:
            q.get_nowait()
    except Exception:
        pass
    try:
        q.cancel_join_thread()
    except Exception:
        pass
    try:
        q.close()
    except Exception:
        pass


def force_kill_tree(proc: mp.Process | None) -> None:
    if proc is None or not proc.is_alive():
        return
    pid = proc.pid
    if pid is None:
        return
    if sys.platform.startswith("win"):
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except Exception:
            LOG.debug("taskkill failed for pid %s", pid, exc_info=True)
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                proc.kill()
            except Exception:
                pass
    try:
        proc.join(timeout=2.0)
    except Exception:
        pass


def terminate_process(proc: mp.Process | None, stop_ev: Any = None, grace_sec: float = 5.0) -> None:
    if proc is None:
        return
    if stop_ev is not None:
        try:
            stop_ev.set()
        except Exception:
            pass
    try:
        if proc.is_alive():
            proc.join(timeout=grace_sec)
        if proc.is_alive():
            if sys.platform.startswith("win"):
                force_kill_tree(proc)
            else:
                proc.terminate()
                proc.join(timeout=3.0)
        if proc.is_alive() and hasattr(proc, "kill"):
            proc.kill()
            proc.join(timeout=2.0)
    except Exception:
        LOG.debug("Error terminating child process", exc_info=True)


class HttpMjpegStream:
    """Lightweight HTTP MJPEG / multipart stream reader for endpoints like :81/stream."""

    def __init__(self, url: str, open_timeout_sec: float = 10.0, read_timeout_sec: float = 10.0) -> None:
        self.url = url
        self.open_timeout_sec = max(1.0, open_timeout_sec)
        self.read_timeout_sec = max(1.0, read_timeout_sec)
        self._resp = None
        self._buf = bytearray()
        self._opened = False

    def open(self) -> bool:
        import urllib.request

        self.release()
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": "BipodLive/4.22", "Accept": "multipart/x-mixed-replace, image/jpeg, */*"},
        )
        try:
            self._resp = urllib.request.urlopen(req, timeout=self.open_timeout_sec)
            try:
                if hasattr(self._resp, "fp") and hasattr(self._resp.fp, "raw") and hasattr(self._resp.fp.raw, "_sock"):
                    sock = self._resp.fp.raw._sock
                    if sock is not None:
                        sock.settimeout(self.read_timeout_sec)
            except Exception:
                pass
            self._buf.clear()
            self._opened = True
            return True
        except Exception:
            self.release()
            return False

    def isOpened(self) -> bool:
        return self._opened and self._resp is not None

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.isOpened():
            return False, None
        soi = b"\xff\xd8"
        eoi = b"\xff\xd9"
        try:
            while True:
                start = self._buf.find(soi)
                if start != -1:
                    end = self._buf.find(eoi, start + 2)
                    if end != -1:
                        jpg = bytes(self._buf[start : end + 2])
                        del self._buf[: end + 2]
                        arr = np.frombuffer(jpg, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if frame is not None and frame.size > 0:
                            return True, frame
                        continue
                    elif start > 0:
                        del self._buf[:start]

                chunk = self._resp.read(4096)
                if not chunk:
                    self.release()
                    return False, None
                self._buf.extend(chunk)
                if len(self._buf) > 4_000_000:
                    soi_last = self._buf.rfind(soi)
                    if soi_last > 0:
                        del self._buf[:soi_last]
                    else:
                        del self._buf[:-65536]
        except Exception:
            self.release()
            return False, None

    def release(self) -> None:
        self._opened = False
        self._buf.clear()
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None


def _ignore_worker_sigint() -> None:
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass


def camera_process(
    name: str,
    source: Any,
    cfg: dict[str, Any],
    initial_generation: int,
    stop_event: Any,
    output: mp.Queue,
    status: mp.Queue,
) -> None:
    """Isolated camera capture/reconnect loop. A native backend hang is killable by supervisor."""
    _ignore_worker_sigint()
    logging.basicConfig(
        level=getattr(logging, str(cfg.get("logging", {}).get("level", "INFO")).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(processName)s %(message)s",
    )
    cv2.setNumThreads(1)
    capture_cfg = cfg.get("capture", {})
    reconnect = cfg.get("reconnection", {})
    initial = max(0.2, float(reconnect.get("initial_delay", 1.0)))
    maximum = max(initial, float(reconnect.get("maximum_delay", 30.0)))
    multiplier = max(1.1, float(reconnect.get("backoff_multiplier", 2.0)))
    max_failed = max(1, int(reconnect.get("maximum_failed_reads", 5)))
    frozen_timeout = max(0.0, float(reconnect.get("frozen_frame_timeout", 0.0)))
    stable_reset = max(5.0, float(reconnect.get("stable_connection_reset", 60.0)))
    reconnect_enabled = bool(reconnect.get("enabled", True))
    delay = initial
    generation = int(initial_generation)
    sequence = 0
    cap = None

    try:
        while not stop_event.is_set():
            if cap is None:
                put_latest(status, (name, generation, "connecting", ""))
                src_str = str(source).strip()
                src_lower = src_str.lower()
                is_http = src_lower.startswith(("http://", "https://"))
                is_rtsp = src_lower.startswith(("rtsp://", "rtsps://"))
                open_timeout_sec = max(1.0, float(capture_cfg.get("open_timeout_ms", 10000)) / 1000.0)
                read_timeout_sec = max(1.0, float(capture_cfg.get("read_timeout_ms", 10000)) / 1000.0)

                cap = None
                if not is_http:
                    backend = cv2.CAP_FFMPEG if is_rtsp else cv2.CAP_ANY
                    vcap = cv2.VideoCapture()
                    opened = False
                    try:
                        opened = bool(
                            vcap.open(
                                source,
                                backend,
                                [
                                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                                    int(capture_cfg.get("open_timeout_ms", 10000)),
                                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                                    int(capture_cfg.get("read_timeout_ms", 10000)),
                                    cv2.CAP_PROP_BUFFERSIZE,
                                    2,
                                ],
                            )
                        )
                    except (TypeError, cv2.error):
                        opened = False

                    if not opened:
                        try:
                            opened = bool(vcap.open(source, backend))
                            if opened:
                                try:
                                    vcap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
                                except Exception:
                                    pass
                        except Exception:
                            opened = False

                    if opened and vcap.isOpened():
                        cap = vcap
                    else:
                        try:
                            vcap.release()
                        except Exception:
                            pass

                if cap is None and is_http:
                    mjpeg = HttpMjpegStream(src_str, open_timeout_sec=open_timeout_sec, read_timeout_sec=read_timeout_sec)
                    if mjpeg.open() and mjpeg.isOpened():
                        cap = mjpeg
                    else:
                        mjpeg.release()

                if cap is None or not cap.isOpened():
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
                    cap = None
                    put_latest(status, (name, generation, "disconnected", "open failed"))
                    if not reconnect_enabled:
                        put_latest(status, (name, generation, "disabled", "automatic reconnection disabled"))
                        stop_event.wait()
                        break
                    if stop_event.wait(delay):
                        break
                    delay = min(maximum, delay * multiplier)
                    continue

                generation += 1
                failed = 0
                last_change = time.monotonic()
                last_sig = None
                connected_at = time.monotonic()
                put_latest(status, (name, generation, "connected", f"generation={generation}"))

            ok, frame = cap.read()
            now = time.monotonic()
            if not ok or frame is None or frame.size == 0:
                failed += 1
                if failed < max_failed:
                    if stop_event.wait(0.05):
                        break
                    continue
                reason = "consecutive read failures"
            else:
                failed = 0
                reason = ""
                if frozen_timeout > 0:
                    small = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA)
                    signature = hash(small.tobytes())
                    if signature != last_sig:
                        last_sig, last_change = signature, now
                    elif now - last_change >= frozen_timeout:
                        reason = "frozen frame timeout"
                        ok = False

                if ok:
                    sequence += 1
                    put_latest(output, (name, generation, sequence, now, frame))
                    if now - connected_at >= stable_reset:
                        delay = initial
                    continue

            put_latest(status, (name, generation, "disconnected", reason))
            try:
                cap.release()
            except Exception:
                pass
            cap = None
            if not reconnect_enabled:
                put_latest(status, (name, generation, "disabled", "automatic reconnection disabled"))
                stop_event.wait()
                break
            if stop_event.wait(delay):
                break
            delay = min(maximum, delay * multiplier)
    except BaseException as exc:
        put_latest(status, (name, generation, "worker_error", repr(exc)))
        LOG.exception("Camera process %s failed", name)
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        put_latest(status, (name, generation, "stopped", ""))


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
            yield x, y, frame[y : min(h, y + tile_size), x : min(w, x + tile_size)]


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


def letterbox_with_info(
    img: np.ndarray, new_shape: tuple[int, int] = (640, 640), color=(114, 114, 114)
) -> tuple[np.ndarray, float, float, float]:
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


def _dfl_decode_boxes(box_tensor: np.ndarray, reg_max: int = 16) -> np.ndarray:
  """Decodes (N, 4 * reg_max) DFL distributions into (N, 4) ltrb distances."""
  n = box_tensor.shape[0]
  probs = box_tensor.reshape(n, 4, reg_max)
  probs = np.exp(probs - np.max(probs, axis=-1, keepdims=True))
  probs /= np.sum(probs, axis=-1, keepdims=True)
  bins = np.arange(reg_max, dtype=np.float32).reshape(1, 1, reg_max)
  return np.sum(probs * bins, axis=-1)


def _nms_per_class(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_thresh: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    rects = np.column_stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]]).tolist()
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


def _decode_yolo26_split(
    outputs: list[np.ndarray],
    conf_thresh: float,
    imgsz: int,
    iou_thresh: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decodes YOLO26 split-head RKNN exports.

    Layout (6 outputs):
        out[0..2]  box  heads: (1, 4, H, W)  strides 8, 16, 32
        out[3..5]  class heads: (1, C, H, W)  CHW, raw logits

    Box channels are (left, top, right, bottom) distances in **stride units**
    (matching YOLO11 RKNN Model Zoo convention), relative to the anchor cell
    center. Multiply by stride to get pixel distances.

    Class logits -> sigmoid, then 8-neighbor peak filter before thresholding.
    """
    all_boxes, all_scores, all_cids = [], [], []

    for i in range(3):
        box = np.squeeze(outputs[i], axis=0)
        cls = np.squeeze(outputs[i + 3], axis=0)
        _, H, W = box.shape
        stride = imgsz / float(H)

        if cls.max() > 1.0 or cls.min() < 0.0:
            cls = 1.0 / (1.0 + np.exp(-cls))

        max_scores = np.max(cls, axis=0)
        cids = np.argmax(cls, axis=0)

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
        if len(ys) == 0:
            continue

        ltrb = box[:, ys, xs].T.astype(np.float32)
        gx = (xs.astype(np.float32) + 0.5) * stride
        gy = (ys.astype(np.float32) + 0.5) * stride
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


def decode_rknn_outputs(
    outputs: list[np.ndarray],
    conf_thresh: float,
    imgsz: int,
    iou_thresh: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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

  # Case A: Rockchip RKNN Model Zoo 9-output format (YOLO11: 3 x [box(64), cls, obj])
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

      conf = obj * cls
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

  # Case B: End-to-End RKNN export (1, N, 6) -> [x1, y1, x2, y2, score, class_id]
  if first.ndim == 3 and first.shape[2] == 6:
    o = np.squeeze(first, axis=0)
    keep = o[:, 4] >= conf_thresh
    o = o[keep]
    return (
        o[:, :4].astype(np.float32),
        o[:, 4].astype(np.float32),
        o[:, 5].astype(int),
    )

  # Case C: Single fused raw tensor (1, 84, 8400) or (1, 8400, 84) -> [cx, cy, w, h, cls...]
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
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1).astype(np.float32)
    return _nms_per_class(boxes, scores[keep].astype(np.float32), cids[keep].astype(int), iou_thresh=iou_thresh)

  raise ValueError(f"Unrecognized RKNN model output shapes: {[x.shape for x in outputs]}")

class StationaryFilter:
    """Suppresses recurring new track IDs for stationary vehicles in the same spot."""

    VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}

    def __init__(self, iou_thresh=0.75, min_move_ratio=0.06, anchor_ttl_sec=120.0):
        self.iou_thresh = iou_thresh
        self.min_move_ratio = min_move_ratio
        self.anchor_ttl_sec = anchor_ttl_sec
        # cam_name -> list of dicts: {"cls": str, "xyxy": np.ndarray, "last_seen": float}
        self.anchors = {}
        # (cam_name, track_id) -> {"start_xyxy": np.ndarray, "confirmed_moving": bool}
        self.track_history = {}

    @staticmethod
    def _iou(box_a, box_b):
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0:
            return 0.0
        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
        return inter / max(1e-6, area_a + area_b - inter)

    def should_trigger(self, cam_name, track_id, class_name, xyxy, frame_width, now_ts):
        """
        Returns True if this detection represents genuine new activity
        that should trigger/extend recording; False if it's a parked vehicle.
        """
        if class_name not in self.VEHICLE_CLASSES:
            return True

        cam_anchors = self.anchors.setdefault(cam_name, [])
        # Expire anchors only if the parked vehicle actually drove away
        cam_anchors[:] = [
            a for a in cam_anchors if (now_ts - a["last_seen"]) < self.anchor_ttl_sec
        ]

        # 1. Check if this box sits on top of a known parked vehicle spot
        for anchor in cam_anchors:
            if anchor["cls"] == class_name and self._iou(xyxy, anchor["xyxy"]) >= self.iou_thresh:
                anchor["last_seen"] = now_ts
                return False

        # 2. Track how far this track_id has moved since first appearance
        key = (cam_name, int(track_id))
        state = self.track_history.get(key)
        if state is None:
            self.track_history[key] = {
                "start_xyxy": xyxy.copy(),
                "confirmed_moving": False,
                "first_seen": now_ts,
            }
            return False  # Wait until it actually moves before triggering

        if state["confirmed_moving"]:
            return True

        start_cx = 0.5 * (state["start_xyxy"][0] + state["start_xyxy"][2])
        curr_cx  = 0.5 * (xyxy[0] + xyxy[2])
        start_cy = 0.5 * (state["start_xyxy"][1] + state["start_xyxy"][3])
        curr_cy  = 0.5 * (xyxy[1] + xyxy[3])

        dist = ((curr_cx - start_cx) ** 2 + (curr_cy - start_cy) ** 2) ** 0.5
        if dist >= (frame_width * self.min_move_ratio):
            state["confirmed_moving"] = True
            return True

        # If it has sat still for > 8 seconds, lock it in as a parked anchor
        if (now_ts - state["first_seen"]) > 8.0 and self._iou(xyxy, state["start_xyxy"]) >= self.iou_thresh:
            cam_anchors.append({
                "cls": class_name,
                "xyxy": xyxy.copy(),
                "last_seen": now_ts,
            })

        return False


def inference_process(
    model_path: str,
    device: str | None,
    det_cfg: dict[str, Any],
    track_cfg: dict[str, Any],
    cam_overrides: dict[str, dict[str, Any]],
    input_queues: dict[str, Any],
    output_queue: mp.Queue,
    stop_event: Any,
) -> None:
    """Single killable RKNN inference process; one NPU model shared across all cameras."""
    _ignore_worker_sigint()
    logging.basicConfig(
        level=getattr(logging, str(det_cfg.get("log_level", "INFO")).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(processName)s %(message)s",
    )
    cv2.setNumThreads(1)
    rknn_lite = None
    try:
        from rknnlite.api import RKNNLite
        import supervision as sv

        rknn_lite = RKNNLite()
        if rknn_lite.load_rknn(model_path) != 0:
            raise RuntimeError(f"Failed to load RKNN model: {model_path}")
        if rknn_lite.init_runtime() != 0:
            raise RuntimeError("Failed to initialize RKNN NPU runtime")

        put_latest(output_queue, (READY_SENTINEL, time.monotonic()))
        trackers: dict[str, Any] = {}
        stationary_filter = StationaryFilter(
    	    iou_thresh=0.75,
    	    min_move_ratio=0.06,
    	    anchor_ttl_sec=120.0,
	)
        generations: dict[str, int] = {}
        last_heartbeat = time.monotonic()
        rr_names = list(input_queues.keys())
        rr_index = 0
        logged_output_info = False

        while not stop_event.is_set():
            packet = None
            if rr_names:
                n_cams = len(rr_names)
                for _ in range(n_cams):
                    cam_name = rr_names[rr_index % n_cams]
                    rr_index = (rr_index + 1) % n_cams
                    q = input_queues.get(cam_name)
                    if q is None:
                        continue
                    try:
                        packet = q.get_nowait()
                        break
                    except queue.Empty:
                        continue
                    except (ValueError, OSError):
                        continue

            if packet is None:
                now = time.monotonic()
                if now - last_heartbeat >= 5.0:
                    put_latest(output_queue, (HEARTBEAT_SENTINEL, now))
                    last_heartbeat = now
                stop_event.wait(0.02)
                continue

            name, generation, sequence, timestamp, frame = packet
            cam_det = cam_overrides.get(name, {})
            conf_thresh = float(cam_det.get("confidence", det_cfg.get("confidence", 0.4)))
            iou_thresh = float(cam_det.get("iou_threshold", det_cfg.get("iou_threshold", 0.45)))
            tile_size = int(cam_det.get("tile_size", det_cfg.get("tile_size", 640)))
            tile_overlap = int(cam_det.get("tile_overlap", det_cfg.get("tile_overlap", 128)))
            imgsz = int(cam_det.get("imgsz", det_cfg.get("imgsz", 640)))
            allowed = cam_det.get("classes") if "classes" in cam_det else (det_cfg.get("classes") or [])

            if generations.get(name) != generation:
                generations[name] = generation
                trackers[name] = sv.ByteTrack(
                    track_activation_threshold=float(track_cfg.get("activation_threshold", 0.3)),
                    lost_track_buffer=int(track_cfg.get("lost_track_buffer", 60)),
                    minimum_matching_threshold=float(track_cfg.get("minimum_iou_threshold", 0.8)),
                    frame_rate=int(track_cfg.get("reference_fps", 10)),
                    minimum_consecutive_frames=int(track_cfg.get("minimum_consecutive_frames", 1)),
                )

            boxes, scores, classes = [], [], []
            for ox, oy, tile in make_tiles(frame, tile_size, tile_overlap):
                tile_rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
                tile_lb, ratio, pad_left, pad_top = letterbox_with_info(tile_rgb, new_shape=(imgsz, imgsz))
                img_input = np.expand_dims(tile_lb, axis=0).astype(np.uint8)

                raw_outputs = rknn_lite.inference(
                    inputs=[img_input],
                    data_format="nhwc"
                )

                # Diagnostic: inspect the raw YOLO26/RKNN output tensors
                if not logged_output_info:
                    LOG.info("=== RKNN RAW OUTPUT DIAGNOSTICS ===")

                    for i, out in enumerate(raw_outputs):
                        arr = np.asarray(out)
                        LOG.info(
                            "RKNN output %d: shape=%s dtype=%s min=%.5f max=%.5f",
                            i,
                            arr.shape,
                            arr.dtype,
                            float(arr.min()),
                            float(arr.max())
                        )

                    LOG.info("=== END RKNN DIAGNOSTICS ===")
                    logged_output_info = True

                xy, conf_raw, cls_raw = decode_rknn_outputs(
                    raw_outputs,
                    conf_thresh=conf_thresh,
                    imgsz=imgsz,
                    iou_thresh=iou_thresh,
                )
                if len(xy) == 0:
                    continue

                xy[:, [0, 2]] = (xy[:, [0, 2]] - pad_left) / ratio + ox
                xy[:, [1, 3]] = (xy[:, [1, 3]] - pad_top) / ratio + oy

                boxes.extend(xy.tolist())
                scores.extend(conf_raw.tolist())
                classes.extend(cls_raw.tolist())

            keep: list[int] = []
            if boxes:
                nms_thresh = float(det_cfg.get("tile_nms_threshold", 0.5))
                for cls in sorted(set(classes)):
                    inds = [i for i, c in enumerate(classes) if c == cls]
                    rects = [
                        [boxes[i][0], boxes[i][1], boxes[i][2] - boxes[i][0], boxes[i][3] - boxes[i][1]]
                        for i in inds
                    ]
                    selected = cv2.dnn.NMSBoxes(rects, [scores[i] for i in inds], 0.001, nms_thresh)
                    if selected is not None and len(selected):
                        keep.extend(inds[int(j)] for j in np.asarray(selected).reshape(-1))

            if keep:
                det = sv.Detections(
                    xyxy=np.asarray([boxes[i] for i in keep], dtype=np.float32),
                    confidence=np.asarray([scores[i] for i in keep], dtype=np.float32),
                    class_id=np.asarray([classes[i] for i in keep], dtype=int),
                )
            else:
                det = sv.Detections.empty()

            if allowed and len(det):
                if all(str(v).isdigit() for v in allowed):
                    allowed_ids = {int(v) for v in allowed}
                else:
                    allowed_ids = {int(i) for i, n in RKNN_NAMES.items() if n in allowed}
                det = det[np.isin(det.class_id, list(allowed_ids))]

            tracked = trackers[name].update_with_detections(det)


            if (
                len(tracked) > 0
                and tracked.tracker_id is not None
                and tracked.class_id is not None
            ):
                now_ts = time.monotonic()
                frame_w = frame.shape[1]
                keep_mask = []

                for xyxy, cls_id, track_id in zip(
                    tracked.xyxy,
                    tracked.class_id,
                    tracked.tracker_id,
                ):
                    if track_id is None:
                        keep_mask.append(False)
                        continue

                    cls_name = RKNN_NAMES.get(int(cls_id), str(cls_id))
                    keep_mask.append(
                        stationary_filter.should_trigger(
                            cam_name=name,
                            track_id=track_id,
                            class_name=cls_name,
                            xyxy=xyxy,
                            frame_width=frame_w,
                            now_ts=now_ts,
                        )
                    )

                tracked = tracked[np.array(keep_mask, dtype=bool)]

            found = sorted({RKNN_NAMES.get(int(c), str(c)) for c in tracked.class_id}) if len(tracked) else []
            tracks_out: list[tuple[int, str]] = []
            if len(tracked):
                tracker_ids = getattr(tracked, "tracker_id", None)
                confidences = getattr(tracked, "confidence", None)

                descriptions = []

                for idx in range(len(tracked)):
                    track_id = (
                        int(tracker_ids[idx])
                        if tracker_ids is not None
                        else -1
                    )

                    class_id = int(tracked.class_id[idx])
                    class_name = RKNN_NAMES.get(
                        class_id, f"class_{class_id}"
                    )

                    confidence = (
                        float(confidences[idx])
                        if confidences is not None
                        else 0.0
                    )
                    x1, y1, x2, y2 = tracked.xyxy[idx]

                    descriptions.append(
                        f"{class_name.upper()} "
                        f"id={track_id} "
                        f"conf={confidence:.3f} "
                        f"box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})"
                    )

                LOG.info(
                    "cam=%s seq=%s tracking: %s",
                    name,
                    sequence,
                    " | ".join(descriptions),
                )
                tracker_ids = getattr(tracked, "tracker_id", None)
                for idx in range(len(tracked)):
                    track_id = tracker_ids[idx] if tracker_ids is not None else None
                    if track_id is None or int(track_id) < 0:
                        continue
                    class_name = RKNN_NAMES.get(int(tracked.class_id[idx]), str(tracked.class_id[idx]))
                    tracks_out.append((int(track_id), class_name))

            done_at = time.monotonic()
            last_heartbeat = done_at

            # FIX (multi-camera): deliver the result with a blocking put so it
            # cannot evict another camera's pending result. The supervisor drains
            # this queue every ~20ms, so a 5s timeout is very generous. If the
            # supervisor is truly dead, drop the result and let the pending
            # timeout handle recovery on the supervisor side.
            result = (name, generation, sequence, done_at, found, len(tracked), tracks_out)
            try:
                output_queue.put(result, timeout=5.0)
            except (queue.Full, ValueError, OSError):
                LOG.warning(
                    "Could not deliver inference result for camera %s seq=%s; dropping",
                    name, sequence,
                )
    except BaseException:
        LOG.exception("RKNN inference process failed")
        raise
    finally:
        if rknn_lite is not None:
            try:
                rknn_lite.release()
            except Exception:
                pass


@dataclass
class FramePacket:
    frame: np.ndarray
    timestamp: float
    sequence: int
    generation: int

@dataclass
class TrackRecord:
    camera: str
    session: int
    track_id: int
    object_class: str
    first_seen_mono: float
    first_seen_iso: str
    last_seen_mono: float
    last_seen_iso: str
    detections: int = 1

class TrackCsvWriter:
    """Append-only CSV of completed tracks; one writer process only."""

    FIELDS = (
        "camera", "session", "track_id", "object_class",
        "first_seen_utc", "last_seen_utc", "duration_seconds", "detections",
    )

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._ensure_header()

    def _ensure_header(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists() or self.path.stat().st_size == 0:
                with self.path.open("w", newline="", encoding="utf-8") as fh:
                    csv.writer(fh).writerow(self.FIELDS)
        except OSError:
            LOG.exception("Could not initialize track CSV at %s", self.path)

    def append(self, rows: list[tuple]) -> None:
        if not rows:
            return
        with self._lock:
            try:
                with self.path.open("a", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    for row in rows:
                        writer.writerow(row)
            except OSError:
                LOG.exception("Failed to append %d track rows to %s", len(rows), self.path)


class TrackLedger:
    """Accumulates object tracks from inference results and logs completed ones to CSV."""

    def __init__(
        self,
        writer: TrackCsvWriter | None,
        expiry_seconds: float = 15.0,
        min_duration_seconds: float = 0.0,
    ) -> None:
        self.writer = writer
        self.expiry_seconds = max(1.0, float(expiry_seconds))
        self.min_duration_seconds = max(0.0, float(min_duration_seconds))
        self.active: dict[tuple[int, str, int], TrackRecord] = {}
        self._lock = threading.RLock()

    def update(self, camera: str, session: int, tracks: list[tuple[int, str]], now_mono: float) -> None:
        if self.writer is None:
            return
        now_iso = utc_now()
        with self._lock:
            for track_id, class_name in tracks:
                key = (session, camera, int(track_id))
                rec = self.active.get(key)
                if rec is None:
                    self.active[key] = TrackRecord(
                        camera=camera,
                        session=session,
                        track_id=int(track_id),
                        object_class=class_name,
                        first_seen_mono=now_mono,
                        first_seen_iso=now_iso,
                        last_seen_mono=now_mono,
                        last_seen_iso=now_iso,
                        detections=1,
                    )
                else:
                    rec.object_class = class_name
                    rec.last_seen_mono = now_mono
                    rec.last_seen_iso = now_iso
                    rec.detections += 1
            self._expire_locked(now_mono)

    def _row_for(self, rec: TrackRecord) -> tuple | None:
        duration = max(0.0, rec.last_seen_mono - rec.first_seen_mono)
        if duration < self.min_duration_seconds:
            return None
        return (
            rec.camera,
            rec.session,
            rec.track_id,
            rec.object_class,
            rec.first_seen_iso,
            rec.last_seen_iso,
            round(duration, 2),
            rec.detections,
        )

    def expire(self, now_mono: float | None = None) -> None:
        if self.writer is None:
            return
        with self._lock:
            self._expire_locked(time.monotonic() if now_mono is None else now_mono)

    def _expire_locked(self, now_mono: float) -> None:
        rows: list[tuple] = []
        stale = [k for k, r in self.active.items() if now_mono - r.last_seen_mono > self.expiry_seconds]
        for key in stale:
            rec = self.active.pop(key, None)
            if rec is not None:
                row = self._row_for(rec)
                if row:
                    rows.append(row)
        if rows and self.writer is not None:
            self.writer.append(rows)

    def finalize_camera(self, camera: str, reason: str = "") -> None:
        with self._lock:
            rows: list[tuple] = []
            for key in [k for k in self.active if k[1] == camera]:
                rec = self.active.pop(key, None)
                if rec is not None:
                    row = self._row_for(rec)
                    if row:
                        rows.append(row)
            if rows and self.writer is not None:
                self.writer.append(rows)
                LOG.info("Wrote %d track rows for camera %s (%s)", len(rows), camera, reason or "closed")

    def flush(self, reason: str = "") -> None:
        with self._lock:
            rows: list[tuple] = []
            for key in list(self.active):
                rec = self.active.pop(key, None)
                if rec is not None:
                    row = self._row_for(rec)
                    if row:
                        rows.append(row)
            if rows and self.writer is not None:
                self.writer.append(rows)
                LOG.info("Wrote %d track rows (%s)", len(rows), reason or "flush")

class StorageManager:
    """SQLite event index and disk space manager."""
    def __init__(self, cfg: dict[str, Any], output: Path):
        self.cfg = cfg
        self.output = output
        self.enabled = bool(cfg.get("enabled", True))
        self.max_bytes = max(0, int(float(cfg.get("max_size_gb", 100)) * 1024**3))
        self.min_free = max(0, int(float(cfg.get("minimum_free_disk_gb", 10)) * 1024**3))
        self.trigger = float(cfg.get("cleanup_trigger_percent", 95)) / 100.0
        self.target = float(cfg.get("cleanup_target_percent", 85)) / 100.0
        self.retention_days = max(0, int(cfg.get("retention_days", 30)))
        self.interval = max(30, int(cfg.get("cleanup_interval_minutes", 10)) * 60)
        self.lock = threading.RLock()
        self._closed = False
        self.db = sqlite3.connect(output / "bipod-index.sqlite3", timeout=30, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA busy_timeout=30000")
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY,
                camera TEXT NOT NULL,
                path TEXT NOT NULL UNIQUE,
                started TEXT NOT NULL,
                ended TEXT NOT NULL,
                size INTEGER NOT NULL,
                duration REAL NOT NULL,
                objects TEXT DEFAULT '',
                protected INTEGER DEFAULT 0,
                status TEXT DEFAULT 'complete'
            )"""
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_events_started ON events(started)")
        self.db.commit()
        self.reconcile()

    def _validate_media(self, path: Path) -> tuple[bool, float]:
        if not path.is_file() or path.stat().st_size < 4096:
            return False, 0.0
        probe = cv2.VideoCapture(str(path))
        try:
            if not probe.isOpened():
                return False, 0.0
            ok, frame = probe.read()
            if not ok or frame is None or frame.size == 0:
                return False, 0.0
            fps = float(probe.get(cv2.CAP_PROP_FPS) or 0.0)
            frames = float(probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            duration = round(frames / fps, 2) if fps > 0 and frames > 0 else 0.0
            return True, duration
        finally:
            probe.release()

    def reconcile(self) -> None:
        with self.lock:
            rows = self.db.execute("SELECT id, path FROM events").fetchall()
            known = {str(Path(raw).resolve()) for _, raw in rows}
            for event_id, raw in rows:
                if not Path(raw).is_file():
                    self.db.execute("DELETE FROM events WHERE id=?", (event_id,))

            for partial in sorted(self.output.glob("*.partial.mp4")):
                try:
                    ok, duration = self._validate_media(partial)
                    if ok:
                        recovered = partial.with_name("recovered_" + partial.name.replace(".partial", ""))
                        if recovered.exists():
                            recovered = partial.with_name(
                                f"recovered_{uuid.uuid4().hex[:6]}_{partial.name.replace('.partial', '')}"
                            )
                        os.replace(partial, recovered)
                        LOG.warning("Recovered readable partial recording: %s (duration=%.1fs)", recovered.name, duration)
                    else:
                        LOG.warning(
                            "Preserving unverified/small partial recording (%d bytes): %s",
                            partial.stat().st_size if partial.exists() else 0,
                            partial.name,
                        )
                except Exception:
                    LOG.exception("Could not inspect partial recording %s", partial)

            for path in sorted(self.output.glob("*.mp4")):
                if path.name.endswith(".partial.mp4"):
                    continue
                resolved = str(path.resolve())
                if resolved in known:
                    continue
                try:
                    st = path.stat()
                    is_recovered = path.name.startswith("recovered_")
                    protected = path.with_suffix(path.suffix + ".protect").exists() or is_recovered
                    _, duration = self._validate_media(path)
                    ts = datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(timespec="seconds")
                    self.db.execute(
                        "INSERT OR IGNORE INTO events VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (
                            path.stem,
                            "recovered",
                            str(path),
                            ts,
                            ts,
                            st.st_size,
                            duration,
                            "",
                            int(protected),
                            "recovered",
                        ),
                    )
                except OSError:
                    LOG.exception("Could not index %s", path)
            self.db.commit()

    def register(self, event: dict[str, Any]) -> None:
        path = Path(event["path"])
        try:
            size = path.stat().st_size
        except OSError:
            LOG.error("Finalized recording missing: %s", path)
            return
        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO events VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    event["id"],
                    event["camera"],
                    str(path),
                    event["started"],
                    event["ended"],
                    size,
                    event["duration"],
                    event.get("objects", ""),
                    int(event.get("protected", False)),
                    "complete",
                ),
            )
            self.db.commit()

    def disk_accounting(self) -> dict[str, int]:
        with self.lock:
            row = self.db.execute("SELECT COALESCE(SUM(size), 0) FROM events").fetchone()
            indexed_bytes = int(row[0] or 0)
        partial_bytes = 0
        try:
            for p in self.output.glob("*.partial.mp4"):
                try:
                    partial_bytes += p.stat().st_size
                except OSError:
                    pass
        except OSError:
            pass
        try:
            free_bytes = shutil.disk_usage(self.output).free
        except OSError:
            free_bytes = 0
        return {
            "indexed_bytes": indexed_bytes,
            "partial_bytes": partial_bytes,
            "total_archive_bytes": indexed_bytes + partial_bytes,
            "disk_free_bytes": free_bytes,
        }

    def cleanup_once(self) -> None:
        if not self.enabled:
            return
        try:
            with self.lock:
                if self._closed:
                    return
                rows = self.db.execute(
                    "SELECT id, path, size, started, protected FROM events "
                    "WHERE status IN ('complete', 'recovered') ORDER BY started ASC"
                ).fetchall()
                acct = self.disk_accounting()
                indexed_usage = acct["indexed_bytes"]
                total_usage = acct["total_archive_bytes"]
                free = acct["disk_free_bytes"]
                quota_hot = self.max_bytes > 0 and total_usage >= self.max_bytes * self.trigger
                disk_hot = free < self.min_free
                cutoff = time.time() - self.retention_days * 86400 if self.retention_days else None
                if not (quota_hot or disk_hot or cutoff is not None):
                    return
                target = int(self.max_bytes * self.target) if self.max_bytes else 0
                for event_id, raw, size, started, protected in rows:
                    marker = Path(raw + ".protect")
                    if protected or marker.exists():
                        if not protected:
                            self.db.execute("UPDATE events SET protected=1 WHERE id=?", (event_id,))
                        continue
                    expired = False
                    if cutoff is not None:
                        try:
                            expired = datetime.fromisoformat(started).timestamp() < cutoff
                        except (ValueError, TypeError):
                            pass
                    must_free = (disk_hot and free < self.min_free) or (
                        quota_hot and total_usage > target and indexed_usage > 0
                    )
                    if not expired and not must_free:
                        continue
                    try:
                        Path(raw).unlink(missing_ok=True)
                        self.db.execute("DELETE FROM events WHERE id=?", (event_id,))
                        indexed_usage = max(0, indexed_usage - int(size))
                        total_usage = max(0, total_usage - int(size))
                        free += int(size)
                        LOG.info("Removed oldest archive event %s (%d bytes)", event_id, size)
                    except OSError:
                        LOG.exception("Could not remove archive item %s", raw)
                self.db.commit()
                if shutil.disk_usage(self.output).free < self.min_free:
                    LOG.critical("Disk reserve remains below configured minimum (%d bytes)", self.min_free)
        except Exception:
            LOG.exception("Storage cleanup failed")

    def run(self, stop: threading.Event) -> None:
        while not stop.wait(self.interval):
            self.cleanup_once()

    def close(self) -> None:
        with self.lock:
            if self._closed:
                return
            self._closed = True
            self.db.commit()
            self.db.close()


class CameraRecorder:
    """Per-camera ring buffer and isolated event writer."""

    def __init__(self, name: str, cfg: dict[str, Any], output: Path, storage: StorageManager):
        self.name = name
        self.cfg = cfg
        self.output = output
        self.storage = storage
        self.rec = cfg.get("recording", {})
        self.pre_seconds = max(0.0, float(self.rec.get("prebuffer_seconds", 5.0)))
        self.prebuffer_max_bytes = max(0, int(float(self.rec.get("prebuffer_max_mb", 128)) * 1024**2))
        self.buffer_bytes = 0
        self.grace = max(0.0, float(self.rec.get("post_event_seconds", 10.0)))
        self.max_event = max(0.0, float(self.rec.get("max_event_seconds", 3600.0)))
        self.buffer: deque[FramePacket] = deque()
        self.last_activity = 0.0
        self.active_classes: set[str] = set()
        self.writer: cv2.VideoWriter | None = None
        self.tmp: Path | None = None
        self.final: Path | None = None
        self.event_id: str | None = None
        self.event_start = 0.0
        self.event_start_iso = ""
        self.last_written = -1.0
        self.last_frame_at = 0.0
        self.last_disk_check = 0.0
        self.inference_at = 0.0
        self.inference_count = 0
        self.error_count = 0
        self.last_error = ""

    def note_inference(self, generation: int, current_generation: int, result: tuple) -> None:
        if generation != current_generation:
            return
        _, _, _, result_time, classes, count, _tracks = result
        now = time.monotonic()
        self.inference_at = now
        self.inference_count += 1
        if count:
            self.last_activity = now
            self.active_classes.update(classes)

    def _start(self, packet: FramePacket) -> None:
        try:
            if shutil.disk_usage(self.output).free < self.storage.min_free:
                LOG.error("Refusing event for %s: minimum free-space reserve reached", self.name)
                return
        except OSError as exc:
            self.error_count += 1
            self.last_error = str(exc)
            LOG.exception("Disk check failed before starting event for %s", self.name)
            return

        self.event_id = uuid.uuid4().hex[:12]
        stem = f"{safe_name(self.name)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{self.event_id}"
        self.tmp = self.output / f"{stem}.partial.mp4"
        self.final = self.output / f"{stem}.mp4"
        h, w = packet.frame.shape[:2]
        try:
            writer = cv2.VideoWriter(
                str(self.tmp),
                cv2.VideoWriter_fourcc(*str(self.rec.get("fourcc", "mp4v"))),
                max(1.0, float(self.rec.get("fps", 15))),
                (w, h),
            )
        except Exception as exc:
            self.error_count += 1
            self.last_error = str(exc)
            self.tmp = self.final = self.event_id = None
            LOG.exception("VideoWriter threw exception for camera %s", self.name)
            return

        if not writer.isOpened():
            writer.release()
            if self.tmp:
                self.tmp.unlink(missing_ok=True)
            self.tmp = self.final = self.event_id = None
            self.error_count += 1
            self.last_error = "VideoWriter failed to open"
            LOG.error("VideoWriter could not open for camera %s", self.name)
            return

        self.writer = writer
        self.event_start = packet.timestamp
        self.event_start_iso = utc_now()
        self.last_written = -1.0

        for old in list(self.buffer):
            if (
                old.generation == packet.generation
                and old.timestamp <= packet.timestamp
                and packet.timestamp - old.timestamp <= self.pre_seconds + 0.5
            ):
                try:
                    self.writer.write(old.frame)
                    self.last_written = old.timestamp
                except Exception as exc:
                    self.error_count += 1
                    self.last_error = str(exc)
                    LOG.exception("Prebuffer write failed for %s", self.name)
                    self._close("prebuffer_write_error")
                    return

    def _close(self, reason: str) -> None:
        if self.writer is None:
            return
        writer, self.writer = self.writer, None
        tmp, final, event_id = self.tmp, self.final, self.event_id
        event_start, event_start_iso = self.event_start, self.event_start_iso
        last_written = self.last_written
        objects_csv = ",".join(sorted(self.active_classes))
        end_mono = last_written if last_written >= event_start else time.monotonic()
        try:
            writer.release()
            if tmp and tmp.exists():
                size = tmp.stat().st_size
                if size >= 4096:
                    os.replace(tmp, final)
                    self.storage.register(
                        {
                            "id": event_id,
                            "camera": self.name,
                            "path": str(final),
                            "started": event_start_iso,
                            "ended": utc_now(),
                            "duration": round(max(0.0, end_mono - event_start), 2),
                            "objects": objects_csv,
                        }
                    )
                    LOG.info("Finalized event camera=%s id=%s reason=%s size=%d", self.name, event_id, reason, size)
                elif size > 0:
                    LOG.warning("Preserving tiny partial recording (%d bytes) for %s: %s", size, self.name, tmp.name)
                else:
                    tmp.unlink(missing_ok=True)
        except Exception as exc:
            self.error_count += 1
            self.last_error = str(exc)
            LOG.exception("Could not finalize event for %s (partial preserved if present)", self.name)
        finally:
            self.tmp = self.final = self.event_id = None
            self.last_written = -1.0
            self.active_classes.clear()

    def consume(self, packet: FramePacket) -> None:
        try:
            self.last_frame_at = packet.timestamp
            self.buffer.append(packet)
            self.buffer_bytes += int(packet.frame.nbytes)
            cutoff = packet.timestamp - self.pre_seconds
            while self.buffer and (
                self.buffer[0].timestamp < cutoff
                or (self.prebuffer_max_bytes > 0 and self.buffer_bytes > self.prebuffer_max_bytes)
            ):
                removed = self.buffer.popleft()
                self.buffer_bytes = max(0, self.buffer_bytes - int(removed.frame.nbytes))

            now = time.monotonic()
            if self.writer is not None and now - self.last_disk_check >= 5.0:
                self.last_disk_check = now
                try:
                    if shutil.disk_usage(self.output).free < self.storage.min_free:
                        LOG.critical("Stopping active event for %s: disk reserve reached", self.name)
                        self._close("disk_reserve_reached")
                except OSError:
                    LOG.exception("Could not check disk space for %s", self.name)

            active = bool(self.last_activity and now <= self.last_activity + self.grace)
            if active and self.writer is None:
                self._start(packet)

            if self.writer is not None:
                if self.max_event and packet.timestamp - self.event_start >= self.max_event:
                    self._close("maximum_duration")
                    if active:
                        self._start(packet)
                if self.writer is not None and packet.timestamp > self.last_written:
                    try:
                        self.writer.write(packet.frame)
                        self.last_written = packet.timestamp
                    except Exception as exc:
                        self.error_count += 1
                        self.last_error = str(exc)
                        LOG.exception("Video write failed for %s", self.name)
                        self._close("write_error")
                if self.writer is not None and not self.writer.isOpened():
                    self.error_count += 1
                    self.last_error = "VideoWriter became unavailable"
                    LOG.error("Video writer became unavailable for %s", self.name)
                    self._close("writer_unavailable")
                if not active:
                    self._close("event_timeout")
        except Exception as exc:
            self.error_count += 1
            self.last_error = str(exc)
            LOG.exception("Isolated recorder error on camera %s", self.name)
            self._close("recorder_exception")

    def disconnect(self, reason: str) -> None:
        self._close(reason)
        self.buffer.clear()
        self.buffer_bytes = 0
        self.last_activity = 0.0
        self.active_classes.clear()

    def close(self) -> None:
        self._close("shutdown")
        self.buffer.clear()
        self.buffer_bytes = 0


class Supervisor:
    def __init__(self, cfg: dict[str, Any], model_path: Path, output: Path):
        self.cfg = cfg
        self.output = output
        self.ctx = mp.get_context("spawn")
        self.stop = self.ctx.Event()
        self.thread_stop = threading.Event()
        self.status_queue = self.ctx.Queue(maxsize=64)
        self.inference_inputs: dict[str, Any] = {}
        self.inference_output: Any = None
        self.model_path = str(model_path)
        self.model_cfg = cfg.get("detection", {})
        self.track_cfg = cfg.get("tracking", {})
        self.cam_overrides = {
            name: {k: v for k, v in item.items() if k in ("confidence", "interval", "tile_size", "tile_overlap", "imgsz", "classes")}
            for name, item in cfg["cameras"].items()
        }
        self.storage = StorageManager(cfg.get("storage", {}), output)
        self.recorders = {name: CameraRecorder(name, cfg, output, self.storage) for name in cfg["cameras"]}

        tracks_cfg = cfg.get("tracks", {})
        csv_path = output / str(tracks_cfg.get("csv", "tracks.csv"))
        self.track_writer = TrackCsvWriter(csv_path) if bool(tracks_cfg.get("enabled", True)) else None
        expiry_default = max(10.0, float(self.model_cfg.get("interval", 1.0)) * 10.0)
        self.track_ledger = TrackLedger(
            self.track_writer,
            expiry_seconds=float(tracks_cfg.get("expiry_seconds", expiry_default)),
            min_duration_seconds=float(tracks_cfg.get("min_duration_seconds", 0.0)),
        )
        self.inference_session = 0
        if self.track_writer is not None:
            LOG.info(
                "Track CSV: %s (expiry=%.1fs, min_duration=%.2fs)",
                csv_path,
                self.track_ledger.expiry_seconds,
                self.track_ledger.min_duration_seconds,
            )

        self.camera_processes: dict[str, mp.Process] = {}
        self.frame_queues: dict[str, Any] = {}
        self.camera_stop: dict[str, Any] = {}
        self.camera_generation: dict[str, int] = {name: 0 for name in cfg["cameras"]}
        self.camera_active_gen: dict[str, int] = {name: 0 for name in cfg["cameras"]}
        self.camera_status: dict[str, str] = {name: "starting" for name in cfg["cameras"]}
        self.last_camera_restart: dict[str, float] = {name: 0.0 for name in cfg["cameras"]}
        self.camera_started_at: dict[str, float] = {name: 0.0 for name in cfg["cameras"]}
        self.camera_restart_initial = max(1.0, float(cfg.get("health", {}).get("camera_restart_delay_seconds", 5.0)))
        self.camera_restart_backoff: dict[str, float] = {name: self.camera_restart_initial for name in cfg["cameras"]}

        self.infer_process: mp.Process | None = None
        self.inference_ready = False
        self.service_ready = False
        self.infer_started = 0.0
        self.last_infer_heartbeat = 0.0
        self.last_infer_result = 0.0
        self.infer_restart_initial = max(1.0, float(cfg.get("health", {}).get("inference_restart_delay_seconds", 5.0)))
        self.infer_restart_backoff = self.infer_restart_initial
        self.next_inference_restart = 0.0

        self.pending_inference: dict[str, tuple[int, int, float]] = {}
        self.next_infer: dict[str, float] = {name: 0.0 for name in cfg["cameras"]}
        self.last_infer_sequence: dict[str, int] = {name: 0 for name in cfg["cameras"]}
        self.latest: dict[str, FramePacket] = {}
        self.last_frame_seen_at: dict[str, float] = {name: 0.0 for name in cfg["cameras"]}
        self.last_heartbeat = time.monotonic()

    def start_camera(self, name: str) -> None:
        old = self.camera_processes.get(name)
        old_ev = self.camera_stop.get(name)
        if old and old.is_alive():
            return
        if old:
            terminate_process(old, old_ev, grace_sec=2.0)
        close_mp_queue(self.frame_queues.get(name))

        q = self.ctx.Queue(maxsize=2)
        ev = self.ctx.Event()
        self.camera_generation[name] += 1
        base_gen = self.camera_generation[name] * 1_000_000
        self.camera_active_gen[name] = base_gen

        p = self.ctx.Process(
            target=camera_process,
            args=(name, self.cfg["cameras"][name]["source"], self.cfg, base_gen, ev, q, self.status_queue),
            name=f"bipod-camera-{name}",
            daemon=True,
        )
        p.start()
        now = time.monotonic()
        self.frame_queues[name] = q
        self.camera_stop[name] = ev
        self.camera_processes[name] = p
        self.camera_status[name] = "connecting"
        self.last_camera_restart[name] = now
        self.camera_started_at[name] = now
        self.last_infer_sequence[name] = 0
        self.next_infer[name] = 0.0
        self.pending_inference.pop(name, None)
        LOG.info("Started camera worker %s pid=%s base_gen=%s", name, p.pid, base_gen)

    def start_inference(self) -> None:
        if self.infer_process and self.infer_process.is_alive():
            return
        if self.infer_process:
            terminate_process(self.infer_process, grace_sec=2.0)
        for q in self.inference_inputs.values():
            close_mp_queue(q)
        close_mp_queue(self.inference_output)

        self.track_ledger.flush(reason="inference_restart")
        self.inference_session += 1

        self.inference_inputs = {
            name: self.ctx.Queue(maxsize=1) for name in self.recorders
        }
        self.inference_output = self.ctx.Queue(maxsize=max(4, len(self.recorders) * 4))
        self.inference_ready = False
        self.pending_inference.clear()
        for name in self.recorders:
            self.last_infer_sequence[name] = 0
            self.next_infer[name] = 0.0

        p = self.ctx.Process(
            target=inference_process,
            args=(
                self.model_path,
                self.model_cfg.get("device"),
                self.model_cfg,
                self.track_cfg,
                self.cam_overrides,
                self.inference_inputs,
                self.inference_output,
                self.stop,
            ),
            name="bipod-inference",
            daemon=True,
        )
        p.start()
        now = time.monotonic()
        self.infer_process = p
        self.infer_started = now
        self.last_infer_heartbeat = now
        self.last_infer_result = now
        LOG.info("Started inference worker pid=%s", p.pid)

    def _restart_inference(self, reason: str) -> None:
        now = time.monotonic()
        LOG.error("Restarting inference worker (%s)", reason)
        terminate_process(self.infer_process, grace_sec=3.0)
        self.infer_process = None
        self.inference_ready = False
        self.pending_inference.clear()
        self.track_ledger.flush(reason="inference_restart")
        self.next_inference_restart = now + self.infer_restart_backoff
        self.infer_restart_backoff = min(60.0, self.infer_restart_backoff * 2.0)

    def _drain_status(self) -> None:
        while True:
            try:
                item = self.status_queue.get_nowait()
            except queue.Empty:
                break
            if len(item) == 4:
                name, msg_gen, status, detail = item
            else:
                name, status, detail = item
                msg_gen = self.camera_active_gen.get(name, 0)

            if name not in self.recorders:
                continue
            if msg_gen < self.camera_active_gen.get(name, 0):
                LOG.debug("Ignoring stale status from %s gen=%s (active=%s): %s", name, msg_gen, self.camera_active_gen[name], status)
                continue

            previous_gen = self.camera_active_gen.get(name, 0)
            self.camera_active_gen[name] = max(previous_gen, msg_gen)
            if previous_gen and msg_gen > previous_gen:
                self.track_ledger.finalize_camera(name, f"generation_change {previous_gen}->{msg_gen}")
            self.camera_status[name] = status
            if status in ("disconnected", "worker_error", "disabled"):
                self.latest.pop(name, None)
                self.last_frame_seen_at[name] = 0.0
                self.last_infer_sequence[name] = 0
                self.next_infer[name] = 0.0
                self.pending_inference.pop(name, None)
                self.recorders[name].disconnect(status)
                self.track_ledger.finalize_camera(name, status)
                LOG.warning("Camera %s status=%s detail=%s", name, status, detail)
            else:
                LOG.info("Camera %s status=%s %s", name, status, detail)

    def _drain_inference(self) -> None:
        if self.inference_output is None:
            return
        while True:
            try:
                result = self.inference_output.get_nowait()
            except queue.Empty:
                break
            if not result:
                continue
            tag = result[0]
            if tag == READY_SENTINEL:
                self.inference_ready = True
                self.last_infer_heartbeat = float(result[1])
                LOG.info("Inference worker loaded model and is ready")
                continue
            if tag == HEARTBEAT_SENTINEL:
                self.last_infer_heartbeat = float(result[1])
                continue

            name, generation, sequence, result_time, classes, count, tracks = result
            self.last_infer_heartbeat = result_time
            self.last_infer_result = result_time

            # FIX (multi-camera): clear the pending latch for this camera on ANY
            # result, even if the generation doesn't match. A stale result from
            # before a camera restart must not black out the camera for the
            # entire pending_expire window.
            self.pending_inference.pop(name, None)

            packet = self.latest.get(name)
            if packet is None or packet.generation != generation:
                continue
            self.recorders[name].note_inference(generation, packet.generation, result)
            self.track_ledger.update(name, self.inference_session, tracks, result_time)

    def _dispatch_inference(self, name: str, packet: FramePacket, pending_timeout: float) -> None:
        if not self.inference_ready:
            return
        q = self.inference_inputs.get(name)
        if q is None:
            return

        now = time.monotonic()
        pending = self.pending_inference.get(name)
        if pending is not None:
            if now - pending[2] > pending_timeout:
                LOG.warning("Clearing stale pending inference request for %s (seq=%s)", name, pending[1])
                self.pending_inference.pop(name, None)
            else:
                return

        cam_interval = self.cam_overrides.get(name, {}).get("interval", self.model_cfg.get("interval", 1.0))
        interval = max(0.1, float(cam_interval))
        if packet.sequence <= self.last_infer_sequence[name] or packet.timestamp < self.next_infer[name]:
            return

        payload = (name, packet.generation, packet.sequence, packet.timestamp, packet.frame)
        try:
            q.put_nowait(payload)
        except queue.Full:
            LOG.debug("Inference queue full for %s; dropping seq=%s", name, packet.sequence)
            return
        except (ValueError, OSError):
            return

        self.pending_inference[name] = (packet.generation, packet.sequence, now)
        self.last_infer_sequence[name] = packet.sequence
        self.next_infer[name] = packet.timestamp + interval

    def run(self) -> None:
        for name in self.recorders:
            self.start_camera(name)
        self.start_inference()

        health_cfg = self.cfg.get("health", {})
        health_interval = max(5, int(health_cfg.get("interval_seconds", 30)))
        model_load_timeout = max(15.0, float(health_cfg.get("model_load_timeout_seconds", 180.0)))
        inference_timeout = max(15.0, float(health_cfg.get("inference_timeout_seconds", 90.0)))
        camera_frame_timeout = max(10.0, float(health_cfg.get("camera_frame_timeout_seconds", 45.0)))
        stable_reset = max(5.0, float(self.cfg.get("reconnection", {}).get("stable_connection_reset", 60.0)))
        # FIX (multi-camera): shorten the pending latch timeout from 30s to 10s.
        # If a result is somehow lost, the camera recovers in 10s rather than 30s.
        pending_expire = max(5.0, min(inference_timeout * 0.5, 10.0))
        last_health = 0.0

        storage_thread = threading.Thread(
            target=self.storage.run,
            args=(self.thread_stop,),
            name="storage-manager",
            daemon=True,
        )
        storage_thread.start()

        try:
            while not self.stop.is_set():
                self._drain_status()
                now = time.monotonic()

                for name, proc in list(self.camera_processes.items()):
                    seen_at = self.last_frame_seen_at.get(name, 0.0)
                    stale_since = seen_at if seen_at > 0 else self.camera_started_at[name]
                    age = now - stale_since if stale_since > 0 else 0.0
                    camera_stale = (
                        proc.is_alive()
                        and age > camera_frame_timeout
                        and self.camera_status[name] in ("connected", "connecting", "starting")
                    )
                    restart_due = now - self.last_camera_restart[name] >= self.camera_restart_backoff[name]
                    if (not proc.is_alive() or camera_stale) and restart_due:
                        LOG.error(
                            "Camera process %s unhealthy (alive=%s stale=%s exit=%s); restarting",
                            name,
                            proc.is_alive(),
                            camera_stale,
                            proc.exitcode,
                        )
                        self.recorders[name].disconnect("camera_process_restart")
                        self.track_ledger.finalize_camera(name, "camera_process_restart")
                        self.latest.pop(name, None)
                        self.last_frame_seen_at[name] = 0.0
                        self.pending_inference.pop(name, None)
                        if proc.is_alive():
                            terminate_process(proc, self.camera_stop.get(name), grace_sec=3.0)
                        self.camera_restart_backoff[name] = min(60.0, self.camera_restart_backoff[name] * 2.0)
                        self.start_camera(name)

                    q = self.frame_queues.get(name)
                    if q is not None:
                        newest = None
                        while True:
                            try:
                                newest = q.get_nowait()
                            except queue.Empty:
                                break
                        if newest is not None:
                            _n, generation, sequence, timestamp, frame = newest
                            if generation >= self.camera_active_gen[name]:
                                self.camera_active_gen[name] = generation
                                packet = FramePacket(frame, timestamp, sequence, generation)
                                previous = self.latest.get(name)
                                if previous is None or generation != previous.generation or sequence > previous.sequence:
                                    if (
                                        self.camera_status[name] == "connected"
                                        and now - self.camera_started_at[name] >= stable_reset
                                    ):
                                        self.camera_restart_backoff[name] = self.camera_restart_initial
                                    self.latest[name] = packet
                                    self.last_frame_seen_at[name] = now
                                    self.recorders[name].consume(packet)
                                    self._dispatch_inference(name, packet, pending_expire)

                self._drain_inference()

                if self.inference_ready and not self.service_ready:
                    sd_notify(f"READY=1\nSTATUS=Bipod Live v{VERSION} running")
                    self.service_ready = True

                now = time.monotonic()
                if self.infer_process is None:
                    if now >= self.next_inference_restart:
                        self.start_inference()
                elif not self.infer_process.is_alive():
                    exitcode = self.infer_process.exitcode
                    self.infer_process = None
                    self.inference_ready = False
                    self.pending_inference.clear()
                    self.next_inference_restart = now + self.infer_restart_backoff
                    self.infer_restart_backoff = min(60.0, self.infer_restart_backoff * 2.0)
                    LOG.error(
                        "Inference process exited (code=%s); scheduling restart in %.1fs",
                        exitcode,
                        self.next_inference_restart - now,
                    )
                else:
                    if not self.inference_ready and (now - self.infer_started) > model_load_timeout:
                        self._restart_inference(
                            f"model load timeout after {now - self.infer_started:.1f}s"
                        )
                    elif self.inference_ready:
                        pending_ages = [now - p[2] for p in self.pending_inference.values()]
                        max_pending_age = max(pending_ages) if pending_ages else 0.0
                        hb_age = now - self.last_infer_heartbeat
                        if max_pending_age > inference_timeout:
                            self._restart_inference(
                                f"inference request stalled for {max_pending_age:.1f}s"
                            )
                        elif hb_age > inference_timeout:
                            self._restart_inference(
                                f"inference heartbeat stalled for {hb_age:.1f}s"
                            )
                        elif (now - self.infer_started) > 60.0:
                            self.infer_restart_backoff = self.infer_restart_initial

                if now - last_health >= health_interval:
                    last_health = now
                    self.track_ledger.expire(now)
                    statuses = {
                        n: {
                            "status": self.camera_status[n],
                            "pid": self.camera_processes[n].pid if n in self.camera_processes else None,
                            "alive": self.camera_processes[n].is_alive() if n in self.camera_processes else False,
                            "recording": self.recorders[n].writer is not None,
                            "rec_errors": self.recorders[n].error_count,
                            "last_frame_age": round(now - self.last_frame_seen_at[n], 1)
                            if self.last_frame_seen_at.get(n, 0.0) > 0
                            else None,
                            "last_inference_age": round(now - self.recorders[n].inference_at, 1)
                            if self.recorders[n].inference_at
                            else None,
                        }
                        for n in self.recorders
                    }
                    memory: Any = "unavailable"
                    try:
                        import psutil

                        parent = psutil.Process(os.getpid())
                        rss = parent.memory_info().rss
                        child_rss = sum(
                            child.memory_info().rss
                            for child in parent.children(recursive=True)
                            if child.is_running()
                        )
                        memory = {
                            "supervisor_mb": round(rss / 1048576, 1),
                            "children_mb": round(child_rss / 1048576, 1),
                            "total_mb": round((rss + child_rss) / 1048576, 1),
                        }
                    except ImportError:
                        pass
                    except Exception:
                        LOG.debug("Resource snapshot failed", exc_info=True)

                    acct = self.storage.disk_accounting()
                    LOG.info(
                        "Health snapshot: cameras=%s infer_ready=%s infer_pid=%s pending=%d "
                        "archive_bytes=%d partial_bytes=%d disk_free=%d memory=%s",
                        statuses,
                        self.inference_ready,
                        self.infer_process.pid if self.infer_process else None,
                        len(self.pending_inference),
                        acct["indexed_bytes"],
                        acct["partial_bytes"],
                        acct["disk_free_bytes"],
                        memory,
                    )

                if now - self.last_heartbeat >= 10.0:
                    sd_notify(f"WATCHDOG=1\nSTATUS=Bipod Live v{VERSION} operational")
                    self.last_heartbeat = now

                self.stop.wait(0.02)
        finally:
            self.thread_stop.set()
            self.stop.set()
            for name, proc in list(self.camera_processes.items()):
                terminate_process(proc, self.camera_stop.get(name), grace_sec=5.0)
            terminate_process(self.infer_process, grace_sec=5.0)
            for recorder in self.recorders.values():
                recorder.close()
            storage_thread.join(timeout=5.0)
            self.track_ledger.flush(reason="shutdown")
            if not storage_thread.is_alive():
                self.storage.cleanup_once()
                self.storage.close()
            else:
                LOG.warning("Storage manager thread did not exit within timeout; skipping final cleanup")
            for q in (
                list(self.frame_queues.values())
                + list(self.inference_inputs.values())
                + [self.status_queue, self.inference_output]
            ):
                close_mp_queue(q)
            sd_notify(f"STOPPING=1\nSTATUS=Bipod Live v{VERSION} stopped")


def run_self_test() -> int:
    """Run built-in self-tests for core reliability primitives."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="bipod-selftest-") as tmpdir:
        out = Path(tmpdir)
        valid_cfg = {
            "cameras": {"cam1": {"source": 0}},
            "detection": {"confidence": 0.4, "tile_size": 640, "tile_overlap": 128},
            "storage": {"cleanup_trigger_percent": 95, "cleanup_target_percent": 85},
        }
        validate_config(valid_cfg)

        blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
        tiles = list(make_tiles(blank, 640, 128))
        assert len(tiles) >= 6, f"Expected >=6 tiles for 1080p, got {len(tiles)}"

        # YOLO26 decode shape sanity (does not run NPU)
        fake_yolo26 = [
            np.zeros((1, 4, 80, 80), dtype=np.float32),
            np.zeros((1, 4, 40, 40), dtype=np.float32),
            np.zeros((1, 4, 20, 20), dtype=np.float32),
            np.full((1, 80, 80, 80), -20.0, dtype=np.float32),
            np.full((1, 80, 40, 40), -20.0, dtype=np.float32),
            np.full((1, 80, 20, 20), -20.0, dtype=np.float32),
        ]
        fake_yolo26[5][0, 0, 10, 10] = 5.0
        fake_yolo26[2][0, :, 10, 10] = [1.0, 2.0, 1.0, 2.0]
        xy, sc, cl = decode_rknn_outputs(fake_yolo26, 0.4, 640, 0.45)
        assert len(xy) >= 1, "YOLO26 decoder failed to emit a detection for a strong anchor"
        assert int(cl[0]) == 0, f"YOLO26 decoder returned class {cl[0]} instead of 0"

        good_partial = out / "cam1_20260101_000001_aaaaaaaaaaaa.partial.mp4"
        vw = cv2.VideoWriter(str(good_partial), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
        for _ in range(15):
            vw.write(np.zeros((64, 64, 3), dtype=np.uint8))
        vw.release()
        if not good_partial.exists() or good_partial.stat().st_size < 4096:
            good_partial.write_bytes(b"\x00" * 8192)

        corrupt_partial = out / "cam1_20260101_000002_bbbbbbbbbbbb.partial.mp4"
        corrupt_partial.write_bytes(b"corrupt-partial-evidence")

        sm = StorageManager({"enabled": True, "max_size_gb": 1, "minimum_free_disk_gb": 0}, out)
        assert corrupt_partial.exists(), "Corrupt/small partial should be preserved"
        acct = sm.disk_accounting()
        assert acct["partial_bytes"] >= len(b"corrupt-partial-evidence")
        sm.close()

        sm2 = StorageManager({"enabled": True, "max_size_gb": 1, "minimum_free_disk_gb": 0}, out)
        rec = CameraRecorder("cam1", valid_cfg, out, sm2)
        rec.note_inference(1, 1, ("cam1", 1, 1, time.monotonic(), ["person"], 1, [(7, "person")]))
        pkt = FramePacket(np.zeros((64, 64, 3), dtype=np.uint8), time.monotonic(), 1, 1)
        rec.consume(pkt)
        rec.close()
        sm2.close()

        csv_path = out / "tracks.csv"
        ledger = TrackLedger(TrackCsvWriter(csv_path), expiry_seconds=5.0)
        t0 = time.monotonic()
        ledger.update("cam1", 1, [(7, "person"), (8, "car")], t0)
        ledger.update("cam1", 1, [(7, "person")], t0 + 1.0)
        ledger.update("cam1", 1, [], t0 + 10.0)
        ledger.flush(reason="selftest")
        rows = csv_path.read_text(encoding="utf-8").splitlines()
        assert rows[0].split(",")[:4] == ["camera", "session", "track_id", "object_class"], rows[0]
        assert len(rows) == 3, rows
        person_row = next(r for r in rows[1:] if r.startswith("cam1,1,7,person"))
        assert person_row.split(",")[6] == "1.0", person_row
        assert any(r.startswith("cam1,1,8,car") for r in rows[1:]), rows

        sm3 = StorageManager(
            {
                "enabled": True,
                "max_size_gb": 0.00001,
                "minimum_free_disk_gb": 0,
                "cleanup_trigger_percent": 90,
                "cleanup_target_percent": 50,
                "retention_days": 30,
            },
            out,
        )
        old_ev = out / "cam1_20260101_000010_cccccccccccc.mp4"
        prot_ev = out / "cam1_20260101_000011_dddddddddddd.mp4"
        old_ev.write_bytes(b"\x00" * 16384)
        prot_ev.write_bytes(b"\x00" * 16384)
        prot_ev.with_suffix(".mp4.protect").write_text("keep", encoding="utf-8")
        sm3.register({"id": "cccccccccccc", "camera": "cam1", "path": str(old_ev), "started": "2026-01-01T00:00:10+00:00", "ended": "2026-01-01T00:00:20+00:00", "duration": 10.0})
        sm3.register({"id": "dddddddddddd", "camera": "cam1", "path": str(prot_ev), "started": "2026-01-01T00:00:11+00:00", "ended": "2026-01-01T00:00:21+00:00", "duration": 10.0})
        sm3.cleanup_once()
        assert not old_ev.exists(), "Old unprotected event above quota should be deleted"
        assert prot_ev.exists(), "Protected event must not be deleted"
        sm3.close()

    print(f"Bipod Live v{VERSION} built-in self-test PASSED")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Bipod Live v{VERSION} supervised event recorder")
    parser.add_argument("-c", "--config", default="bipod-rknn-live-config.yaml")
    parser.add_argument("--check-config", action="store_true", help="validate config and model path then exit")
    parser.add_argument("--self-test", action="store_true", help="run built-in reliability self-tests then exit")
    parser.add_argument("--version", action="version", version=f"Bipod Live {VERSION}")
    args = parser.parse_args()

    if args.self_test:
        logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
        return run_self_test()

    config_path = resolve_path(args.config)
    cfg = load_config(config_path)
    validate_config(cfg)
    model_path = resolve_path(cfg.get("detection", {}).get("model", "./yolo26s-rk3568.rknn"))
    output = resolve_path(cfg.get("recording", {}).get("output_dir", "Bipod_Events"))
    output.mkdir(parents=True, exist_ok=True)

    log_cfg = cfg.get("logging", {})
    level = getattr(logging, str(log_cfg.get("level", "INFO")).upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        from logging.handlers import RotatingFileHandler

        handlers.append(
            RotatingFileHandler(
                output / "bipod.log",
                maxBytes=int(log_cfg.get("max_bytes", 10_000_000)),
                backupCount=int(log_cfg.get("backup_count", 5)),
                encoding="utf-8",
            )
        )
    except OSError:
        print("Warning: file logging unavailable; using console only", file=sys.stderr)

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(processName)s %(threadName)s %(message)s",
        handlers=handlers,
    )

    if args.check_config:
        model_note = "present" if model_path.exists() else "NOT FOUND (install the configured model before starting)"
        print(
            f"Configuration OK (Bipod Live v{VERSION})\n"
            f"Config: {config_path}\n"
            f"Model: {model_path} [{model_note}]\n"
            f"Output: {output}\n"
            f"Cameras: {len(cfg['cameras'])}"
        )
        return 0

    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")

    mp.freeze_support()
    supervisor = Supervisor(cfg, model_path, output)

    shutdown_state = {"requested": False}

    def request_stop(signum, _frame):
        if not shutdown_state["requested"]:
            shutdown_state["requested"] = True
            LOG.info("Shutdown requested (signal %s) — press Ctrl+C again to force exit", signum)
            supervisor.stop.set()
            supervisor.thread_stop.set()
        else:
            LOG.warning("Forced exit requested on repeated signal %s", signum)
            for proc in list(supervisor.camera_processes.values()):
                force_kill_tree(proc)
            force_kill_tree(supervisor.infer_process)
            os._exit(1)

    signal.signal(signal.SIGINT, request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, request_stop)

    try:
        supervisor.run()
    except KeyboardInterrupt:
        LOG.info("Interrupted by keyboard; shutting down")
        supervisor.stop.set()
        supervisor.thread_stop.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
