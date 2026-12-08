"""Train, evaluate, and export the v3 multi-dataset (CEDAR + BHSig260 + ICDAR 2011)
rectangular (128x256) Siamese signature verification encoder.

Key upgrades over v1:
  1. Multi-dataset training: CEDAR (train) + BHSig260 (Bengali/Hindi) + ICDAR 2011 (Dutch),
     while keeping CEDAR's 11 val and 8 test writers strictly untouched.
  2. Rectangular 128x256 (H x W) letterbox preprocessing to preserve wide pen strokes.
  3. Pre-preprocessing camera/photo degradation (shadows, blur, noise, JPEG) cached in parallel.
  4. Online active batch-all triplet loss (65% skilled-forgery / 35% random-forgery) with
     balanced multi-dataset PK mini-batches.
  5. Proper backbone fine-tuning (last 60 weighted layers, BatchNorm frozen) + validation EER
     checkpointing across both clean scans and photo-simulated validation sets.
  6. Full metrics: EER, FAR, FRR, Accuracy, Balanced Accuracy, Precision, Recall, F1, AUC.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import auc, f1_score, precision_score, recall_score, roc_curve
from tensorflow import keras
from tensorflow.keras import layers


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = os.environ.get("RUN_NAME", "v3")
OUT = ROOT / "outputs" / "runs" / RUN_NAME
for _sub in ("checkpoints", "figures", "evaluation", "export", "cache"):
    (OUT / _sub).mkdir(parents=True, exist_ok=True)


@dataclass
class Config:
    img_height: int = 128
    img_width: int = 256
    backbone: str = "mobilenetv3small"
    embedding_dim: int = 128
    margin: float = 0.25
    n_refs: int = 3
    consistency_percentile: float = 95.0

    # Batch / sampling (P writers * (K_g genuine + K_f forgery))
    writers_per_batch: int = 8
    genuine_per_writer: int = 4
    forgery_per_writer: int = 4
    steps_per_epoch: int = 64
    photo_prob: float = 0.50

    # Optimization
    lr_head: float = 1e-3
    lr_finetune: float = 2e-4
    freeze_epochs: int = 5
    finetune_epochs: int = 20
    unfreeze_weighted_layers: int = 60
    dropout: float = 0.2

    eval_repeats: int = 50
    max_workers: int = 8


@dataclass(frozen=True)
class PreprocConfig:
    height: int = 128
    width: int = 256
    max_side: int = 1600
    min_side: int = 48
    crop_margin: float = 0.08
    min_component_area: int = 12
    min_ink_ratio: float = 0.0004


@dataclass(frozen=True)
class Sample:
    writer: str
    label: str  # "genuine" | "forgery"
    idx: int
    path: str
    source: str  # "cedar" | "bhsig260" | "icdar2011"


CFG = Config(
    freeze_epochs=int(os.environ.get("FREEZE_EPOCHS", "5")),
    finetune_epochs=int(os.environ.get("FINETUNE_EPOCHS", "20")),
    steps_per_epoch=int(os.environ.get("STEPS_PER_EPOCH", "64")),
    eval_repeats=int(os.environ.get("EVAL_REPEATS", "50")),
)
PP = PreprocConfig(height=CFG.img_height, width=CFG.img_width)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)


# ---------------------------------------------------------------------------
# Dataset parsers
# ---------------------------------------------------------------------------

def _list_images(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def parse_cedar(root: Path) -> list[Sample]:
    rx = re.compile(r"^(original|forgeries?)_(\d+)_(\d+)", re.I)
    out: list[Sample] = []
    for p in _list_images(root):
        m = rx.match(p.stem)
        if m:
            label = "genuine" if m.group(1).lower() == "original" else "forgery"
            writer = f"cedar_w{int(m.group(2)):03d}"
            out.append(Sample(writer, label, int(m.group(3)), str(p), "cedar"))
    return out


def parse_bhsig260(root: Path) -> list[Sample]:
    """Parse BHSig260-Bengali and BHSig260-Hindi only (never any bundled CEDAR)."""
    rx = re.compile(r"^([BH])-S-(\d+)-([GF])-(\d+)$", re.I)
    out: list[Sample] = []
    seen_keys: set[tuple[str, str, int]] = set()
    for sub_name in ("BHSig260-Bengali", "BHSig260-Hindi"):
        sub_dir = root / sub_name
        for p in _list_images(sub_dir):
            m = rx.match(p.stem)
            if not m:
                continue
            script = m.group(1).lower()
            w_num = int(m.group(2))
            label = "genuine" if m.group(3).upper() == "G" else "forgery"
            idx = int(m.group(4))
            writer = f"bhsig_{script}_{w_num:03d}"
            key = (writer, label, idx)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            out.append(Sample(writer, label, idx, str(p), "bhsig260"))
    return out


def parse_icdar2011(root: Path) -> list[Sample]:
    """Parse robinreni/signature-verification-dataset (ICDAR 2011 Dutch).

    Handles the duplicate sign_data/sign_data nesting by deduplicating per
    (writer, label, filename).
    """
    if not root.exists():
        return []
    # Prefer nested sign_data/sign_data if present, else sign_data, else root
    base = root
    for candidate in (root / "sign_data" / "sign_data", root / "sign_data"):
        if candidate.is_dir() and ((candidate / "train").is_dir() or (candidate / "test").is_dir()):
            base = candidate
            break

    out: list[Sample] = []
    seen_files: set[tuple[str, str, str]] = set()
    folder_rx = re.compile(r"^(\d+)(_forg)?$", re.I)

    for split_dir_name in ("train", "test"):
        split_dir = base / split_dir_name
        if not split_dir.is_dir():
            continue
        for w_dir in sorted(split_dir.iterdir()):
            if not w_dir.is_dir():
                continue
            m = folder_rx.match(w_dir.name)
            if not m:
                continue
            w_num = int(m.group(1))
            label = "forgery" if m.group(2) else "genuine"
            writer = f"icdar_{w_num:03d}"
            for idx, p in enumerate(_list_images(w_dir), start=1):
                key = (writer, label, p.name.lower())
                if key in seen_files:
                    continue
                seen_files.add(key)
                out.append(Sample(writer, label, idx, str(p), "icdar2011"))
    return out


# ---------------------------------------------------------------------------
# Preprocessing & photo degradation
# ---------------------------------------------------------------------------

class QualityError(ValueError):
    pass


def _odd(k: int) -> int:
    return int(k) if int(k) % 2 == 1 else int(k) + 1


def preprocess_gray(gray: np.ndarray, pp: PreprocConfig = PP) -> np.ndarray:
    h, w = gray.shape
    if max(h, w) > pp.max_side:
        s = pp.max_side / max(h, w)
        gray = cv2.resize(
            gray,
            (max(1, int(w * s)), max(1, int(h * s))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = gray.shape
    if min(h, w) < pp.min_side:
        raise QualityError("image resolution too low")

    k = _odd(max(21, max(h, w) // 40))
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((5, 5), np.uint8)), k)
    norm = cv2.divide(gray, bg, scale=255)

    t, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (norm <= t).astype(np.uint8)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n_cc > 1:
        keep = stats[:, cv2.CC_STAT_AREA] >= pp.min_component_area
        keep[0] = False
        ink = keep[cc].astype(np.uint8)
    if ink.sum() < pp.min_ink_ratio * ink.size:
        raise QualityError("signature appears empty")

    ys, xs = np.nonzero(ink)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    mx = max(2, int(round((x1 - x0 + 1) * pp.crop_margin)))
    my = max(2, int(round((y1 - y0 + 1) * pp.crop_margin)))
    x0, x1 = max(0, x0 - mx), min(w - 1, x1 + mx)
    y0, y1 = max(0, y0 - my), min(h - 1, y1 + my)

    mask = cv2.dilate(ink, np.ones((3, 3), np.uint8))[y0 : y1 + 1, x0 : x1 + 1]
    crop = norm[y0 : y1 + 1, x0 : x1 + 1]
    crop = np.where((mask > 0) & (crop <= t), crop, 255).astype(np.uint8)

    scale = min(pp.width / crop.shape[1], pp.height / crop.shape[0])
    nw = max(1, min(pp.width, int(round(crop.shape[1] * scale))))
    nh = max(1, min(pp.height, int(round(crop.shape[0] * scale))))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.full((pp.height, pp.width), 255, np.uint8)
    top = (pp.height - nh) // 2
    left = (pp.width - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def photo_degrade(g: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate a phone camera photo of a paper signature (grayscale uint8)."""
    h, w = g.shape
    f = g.astype(np.float32)

    # 1) Soft shadow / uneven lighting gradient
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    grad = np.cos(ang) * xx / max(w, 1) + np.sin(ang) * yy / max(h, 1)
    grad = (grad - grad.min()) / (np.ptp(grad) + 1e-6)
    f *= 1.0 - rng.uniform(0.05, 0.35) * grad

    # 2) Paper tone and contrast
    f = (f - 128.0) * rng.uniform(0.7, 1.1) + 128.0 + rng.uniform(-25, 10)
    g2 = np.clip(f, 0, 255).astype(np.uint8)

    # 3) Effective camera resolution + slight focus blur
    if rng.random() < 0.7:
        s = rng.uniform(0.40, 0.85)
        small = cv2.resize(g2, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        g2 = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        k = int(rng.choice([3, 5]))
        g2 = cv2.GaussianBlur(g2, (k, k), 0)

    # 4) Sensor noise + JPEG compression
    g2 = np.clip(
        g2.astype(np.float32) + rng.normal(0, rng.uniform(2, 8), g2.shape), 0, 255
    ).astype(np.uint8)
    q = int(rng.integers(45, 92))
    ok, enc_ = cv2.imencode(".jpg", g2, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc_, cv2.IMREAD_GRAYSCALE) if ok else g2


K3 = np.ones((3, 3), np.uint8)


def augment_canvas(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rng.uniform(-8, 8), rng.uniform(0.92, 1.08))
    M[0, 2] += rng.uniform(-0.05, 0.05) * w
    M[1, 2] += rng.uniform(-0.05, 0.05) * h
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    r = rng.random()
    if r < 0.25:
        out = cv2.erode(out, K3)
    elif r < 0.40:
        out = cv2.dilate(out, K3)
    if rng.random() < 0.30:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if rng.random() < 0.30:
        out = np.clip(out.astype(np.float32) + rng.normal(0, 4, out.shape), 0, 255).astype(np.uint8)
    return out


def to_model_input(canvases: list[np.ndarray] | np.ndarray) -> np.ndarray:
    return (np.asarray(canvases, np.float32)[..., None] / 127.5) - 1.0


# ---------------------------------------------------------------------------
# Preprocessing & photo cache builder
# ---------------------------------------------------------------------------

def _process_one(args: tuple[str, int, bool]) -> tuple[str, np.ndarray | None, np.ndarray | None, str | None]:
    path, seed_offset, make_photo = args
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return path, None, None, "decode failed"
    try:
        clean = preprocess_gray(gray, PP)
    except QualityError as exc:
        return path, None, None, str(exc)

    photo = None
    if make_photo:
        rng = np.random.default_rng(SEED + 10000 + seed_offset)
        try:
            photo = preprocess_gray(photo_degrade(gray, rng), PP)
        except QualityError:
            photo = clean.copy()
    return path, clean, photo, None


def build_image_caches(samples: list[Sample]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[tuple[str, str]]]:
    cache_file = OUT / "cache" / f"preprocessed_{PP.height}x{PP.width}.npz"
    if cache_file.exists():
        t0 = time.perf_counter()
        data = np.load(cache_file, allow_pickle=False)
        paths = [str(p) for p in data["paths"]]
        clean_arr = data["clean"]
        photo_arr = data["photo"]
        if len(paths) >= int(0.95 * len(samples)):
            clean_map = {p: clean_arr[i] for i, p in enumerate(paths)}
            photo_map = {p: photo_arr[i] for i, p in enumerate(paths)}
            print(f"Loaded cached {len(clean_map)} images from {cache_file.name} in {time.perf_counter() - t0:.1f}s")
            return clean_map, photo_map, []

    t0 = time.perf_counter()
    jobs = [(s.path, i, True) for i, s in enumerate(samples)]
    clean_map: dict[str, np.ndarray] = {}
    photo_map: dict[str, np.ndarray] = {}
    failed: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=CFG.max_workers) as pool:
        for path, clean, photo, err in pool.map(_process_one, jobs):
            if err is not None or clean is None:
                failed.append((path, err or "unknown"))
            else:
                clean_map[path] = clean
                photo_map[path] = photo if photo is not None else clean

    dt = time.perf_counter() - t0
    print(f"Preprocessed {len(clean_map)} images (+ photo-sim) in {dt:.1f}s | failed: {len(failed)}")
    ordered = list(clean_map.keys())
    np.savez(
        cache_file,
        paths=np.array(ordered, dtype=str),
        clean=np.stack([clean_map[p] for p in ordered]),
        photo=np.stack([photo_map[p] for p in ordered]),
    )
    print(f"Saved preprocessed cache to {cache_file}")
    return clean_map, photo_map, failed


# ---------------------------------------------------------------------------
# Balanced PK batch generator + Online Active Batch-All Triplet Loss
# ---------------------------------------------------------------------------

class BalancedPKSequence(keras.utils.Sequence):
    """Generates balanced multi-dataset PK mini-batches for online triplet mining."""

    def __init__(
        self,
        writers_by_source: dict[str, list[str]],
        source_weights: dict[str, float],
        by_writer: dict[str, dict[str, list[str]]],
        clean_map: dict[str, np.ndarray],
        photo_map: dict[str, np.ndarray],
        steps_per_epoch: int,
        seed: int = SEED,
    ):
        super().__init__()
        self.sources = [s for s in source_weights if writers_by_source.get(s)]
        raw_w = np.array([source_weights[s] for s in self.sources], dtype=np.float64)
        self.probs = raw_w / raw_w.sum()
        self.writers_by_source = writers_by_source
        self.by_writer = by_writer
        self.clean_map = clean_map
        self.photo_map = photo_map
        self.steps = steps_per_epoch
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.steps

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        chosen_writers: list[str] = []
        used: set[str] = set()
        while len(chosen_writers) < CFG.writers_per_batch:
            src = self.sources[int(self.rng.choice(len(self.sources), p=self.probs))]
            pool = self.writers_by_source[src]
            w = pool[int(self.rng.integers(len(pool)))]
            if w not in used:
                used.add(w)
                chosen_writers.append(w)

        canvases: list[np.ndarray] = []
        labels: list[tuple[int, int]] = []  # (writer_slot, is_genuine)

        for slot, w in enumerate(chosen_writers):
            gen = self.by_writer[w]["genuine"]
            forg = self.by_writer[w]["forgery"]
            g_idx = self.rng.choice(len(gen), CFG.genuine_per_writer, replace=len(gen) < CFG.genuine_per_writer)
            f_idx = self.rng.choice(len(forg), CFG.forgery_per_writer, replace=len(forg) < CFG.forgery_per_writer)

            for i in g_idx:
                p = gen[int(i)]
                base = self.photo_map[p] if self.rng.random() < CFG.photo_prob else self.clean_map[p]
                canvases.append(augment_canvas(base, self.rng))
                labels.append((slot, 1))
            for i in f_idx:
                p = forg[int(i)]
                base = self.photo_map[p] if self.rng.random() < CFG.photo_prob else self.clean_map[p]
                canvases.append(augment_canvas(base, self.rng))
                labels.append((slot, 0))

        x = to_model_input(canvases)
        y = np.asarray(labels, dtype=np.float32)
        return x, y


def _active_triplet_loss(dist_mat: tf.Tensor, pos_mask: tf.Tensor, neg_mask: tf.Tensor, margin: float) -> tf.Tensor:
    # (B, B, 1) - (B, 1, B) + margin -> (B, B, B)
    triplet = tf.expand_dims(dist_mat, 2) - tf.expand_dims(dist_mat, 1) + margin
    valid = tf.logical_and(tf.expand_dims(pos_mask, 2), tf.expand_dims(neg_mask, 1))
    triplet = tf.where(valid, tf.nn.relu(triplet), tf.zeros_like(triplet))
    active = tf.cast(triplet > 1e-6, tf.float32)
    return tf.reduce_sum(triplet) / (tf.reduce_sum(active) + 1e-6)


def online_signature_triplet_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    writer_ids = tf.cast(y_true[:, 0], tf.int32)
    is_gen = tf.cast(y_true[:, 1] > 0.5, tf.bool)
    b = tf.shape(y_pred)[0]

    # Cosine distance matrix for L2-normalized embeddings
    dist_mat = 1.0 - tf.matmul(y_pred, y_pred, transpose_b=True)
    same_writer = tf.equal(tf.expand_dims(writer_ids, 1), tf.expand_dims(writer_ids, 0))
    not_self = tf.logical_not(tf.eye(b, dtype=tf.bool))

    anchor_gen = tf.expand_dims(is_gen, 1)
    other_gen = tf.expand_dims(is_gen, 0)

    pos_mask = tf.logical_and(tf.logical_and(same_writer, not_self), tf.logical_and(anchor_gen, other_gen))
    skilled_neg_mask = tf.logical_and(same_writer, tf.logical_and(anchor_gen, tf.logical_not(other_gen)))
    random_neg_mask = tf.logical_and(tf.logical_not(same_writer), tf.logical_and(anchor_gen, other_gen))

    loss_skilled = _active_triplet_loss(dist_mat, pos_mask, skilled_neg_mask, CFG.margin)
    loss_random = _active_triplet_loss(dist_mat, pos_mask, random_neg_mask, CFG.margin)
    return 0.65 * loss_skilled + 0.35 * loss_random


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------

def build_encoder() -> tuple[keras.Model, keras.Model]:
    inp = keras.Input((CFG.img_height, CFG.img_width, 1), name="signature")
    x = layers.Concatenate(name="gray_to_rgb")([inp, inp, inp])
    ctor = {
        "mobilenetv3small": keras.applications.MobileNetV3Small,
        "mobilenetv3large": keras.applications.MobileNetV3Large,
    }[CFG.backbone]
    backbone = ctor(
        input_shape=(CFG.img_height, CFG.img_width, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
        include_preprocessing=False,
    )
    x = backbone(x)
    x = layers.Dropout(CFG.dropout, name="dropout")(x)
    x = layers.Dense(CFG.embedding_dim, name="embedding_dense")(x)
    out = layers.UnitNormalization(axis=-1, name="embedding")(x)
    return keras.Model(inp, out, name="signature_encoder"), backbone


def set_trainable_last(encoder: keras.Model, backbone: keras.Model, n_last_weighted: int) -> None:
    weighted = [l for l in backbone.layers if l.weights]
    keep = {id(l) for l in weighted[-n_last_weighted:]} if n_last_weighted else set()
    backbone.trainable = True
    for l in backbone.layers:
        l.trainable = (id(l) in keep) and not isinstance(l, layers.BatchNormalization)
    n_layers = sum(1 for l in backbone.layers if l.trainable and l.weights)
    n_params = int(sum(np.prod(w.shape) for w in encoder.trainable_weights))
    print(f"Unfrozen weighted backbone layers: {n_layers} | trainable params: {n_params:,}")


# ---------------------------------------------------------------------------
# Evaluation protocol (strict writer-independent, 3 references)
# ---------------------------------------------------------------------------

STRATEGIES = ("min", "mean", "median")


def aggregate(D: np.ndarray, how: str) -> np.ndarray:
    return {"mean": D.mean(1), "min": D.min(1), "median": np.median(D, axis=1)}[how]


def make_trials(
    writers: list[str],
    by_writer: dict[str, dict[str, list[str]]],
    seed: int,
    n_refs: int = CFG.n_refs,
    repeats: int = CFG.eval_repeats,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    trials = []
    for w in writers:
        gen, forg = by_writer[w]["genuine"], by_writer[w]["forgery"]
        if len(gen) < n_refs + 1 or not forg:
            continue
        for _ in range(repeats):
            ref_idx = set(rng.choice(len(gen), n_refs, replace=False).tolist())
            trials.append({
                "writer": w,
                "refs": [gen[i] for i in sorted(ref_idx)],
                "genuine": [g for i, g in enumerate(gen) if i not in ref_idx],
                "forgery": forg,
            })
    return trials


def score_trials(trials: list[dict], emb: dict[str, np.ndarray], how: str) -> tuple[np.ndarray, np.ndarray]:
    dists, labels = [], []
    for t in trials:
        R = np.stack([emb[p] for p in t["refs"]])
        queries = t["genuine"] + t["forgery"]
        Q = np.stack([emb[p] for p in queries])
        dists.append(aggregate(1.0 - Q @ R.T, how))
        labels.append(np.r_[np.ones(len(t["genuine"])), np.zeros(len(t["forgery"]))])
    return np.concatenate(dists), np.concatenate(labels).astype(int)


def eer_and_threshold(dist: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    fpr, tpr, thr = roc_curve(labels, -dist, drop_intermediate=False)
    fnr = 1.0 - tpr
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0), float(-thr[i])


def metrics_at(dist: np.ndarray, labels: np.ndarray, thr: float) -> dict[str, float]:
    accept = (dist <= thr).astype(int)
    far = float(np.mean(accept[labels == 0] == 1)) if (labels == 0).any() else float("nan")
    frr = float(np.mean(accept[labels == 1] == 0))
    fpr, tpr, _ = roc_curve(labels, -dist)
    return {
        "far": far,
        "frr": frr,
        "accuracy": float(np.mean(accept == labels)),
        "balanced_accuracy": float(1.0 - (far + frr) / 2.0),
        "precision": float(precision_score(labels, accept, zero_division=0)),
        "recall": float(recall_score(labels, accept, zero_division=0)),
        "f1": float(f1_score(labels, accept, zero_division=0)),
        "auc": float(auc(fpr, tpr)),
    }


def embed_paths(enc: keras.Model, paths: list[str], img_map: dict[str, np.ndarray], batch: int = 64) -> dict[str, np.ndarray]:
    arr = to_model_input([img_map[p] for p in paths])
    vecs = enc.predict(arr, batch_size=batch, verbose=0)
    return dict(zip(paths, vecs))


def numpy_hog(canvas: np.ndarray) -> np.ndarray:
    """Compact NumPy HOG for arbitrary HxW divisible by 16 (works on OpenCV 5.1)."""
    image = np.asarray(canvas, dtype=np.float32)
    h, w = image.shape
    cy_n, cx_n = h // 16, w // 16
    gy, gx = np.gradient(image)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    bin_pos = ang * (9.0 / np.pi)
    lo = np.floor(bin_pos).astype(np.int32)
    frac = bin_pos - lo
    hi = (lo + 1) % 9

    cell_hist = np.zeros((cy_n, cx_n, 9), dtype=np.float32)
    for cy in range(cy_n):
        for cx in range(cx_n):
            ys = slice(cy * 16, (cy + 1) * 16)
            xs = slice(cx * 16, (cx + 1) * 16)
            m = mag[ys, xs].ravel()
            l_ = lo[ys, xs].ravel()
            h_ = hi[ys, xs].ravel()
            f_ = frac[ys, xs].ravel()
            cell_hist[cy, cx] = (
                np.bincount(l_, weights=m * (1.0 - f_), minlength=9)
                + np.bincount(h_, weights=m * f_, minlength=9)
            )
    blocks = []
    for by in range(cy_n - 1):
        for bx in range(cx_n - 1):
            blk = cell_hist[by : by + 2, bx : bx + 2].ravel().copy()
            blk /= np.sqrt(np.dot(blk, blk) + 1e-6)
            np.minimum(blk, 0.2, out=blk)
            blk /= np.sqrt(np.dot(blk, blk) + 1e-6)
            blocks.append(blk)
    v = np.concatenate(blocks).astype(np.float32, copy=False)
    return v / (np.linalg.norm(v) + 1e-12)


# ---------------------------------------------------------------------------
# Validation EER callback (saves best weights by clean + photo-sim val EER)
# ---------------------------------------------------------------------------

class ValEERCallback(keras.callbacks.Callback):
    def __init__(
        self,
        val_trials: list[dict],
        val_paths: list[str],
        clean_map: dict[str, np.ndarray],
        photo_map: dict[str, np.ndarray],
        best_path: Path,
        patience: int = 6,
    ):
        super().__init__()
        self.val_trials = val_trials
        self.val_paths = val_paths
        self.clean_map = clean_map
        self.photo_map = photo_map
        self.best_path = best_path
        self.patience = patience
        self.best_score = float("inf")
        self.best_weights = None
        self.wait = 0
        self.history: list[dict] = []

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        emb_c = embed_paths(self.model, self.val_paths, self.clean_map)
        emb_p = embed_paths(self.model, self.val_paths, self.photo_map)
        d_c, l_c = score_trials(self.val_trials, emb_c, "min")
        d_p, l_p = score_trials(self.val_trials, emb_p, "min")
        eer_c, thr_c = eer_and_threshold(d_c, l_c)
        eer_p, thr_p = eer_and_threshold(d_p, l_p)
        combined = 0.5 * eer_c + 0.5 * eer_p

        row = {
            "epoch": epoch + 1,
            "loss": float((logs or {}).get("loss", np.nan)),
            "val_eer_clean": eer_c,
            "val_thr_clean": thr_c,
            "val_eer_photo": eer_p,
            "val_thr_photo": thr_p,
            "val_eer_combined": combined,
        }
        self.history.append(row)
        if logs is not None:
            logs["val_eer_combined"] = combined
            logs["val_eer_clean"] = eer_c
            logs["val_eer_photo"] = eer_p

        improved = combined < self.best_score - 1e-4
        if improved:
            self.best_score = combined
            self.best_weights = self.model.get_weights()
            self.model.save(self.best_path)
            self.wait = 0
            tag = " *BEST*"
        else:
            self.wait += 1
            tag = ""
        print(
            f"  [val] clean EER={eer_c:.4f} (thr={thr_c:.4f}) | "
            f"photo EER={eer_p:.4f} (thr={thr_p:.4f}) | combined={combined:.4f}{tag}"
        )
        if self.wait >= self.patience:
            print(f"Early stopping at epoch {epoch + 1} (no val_eer_combined improvement for {self.patience} epochs).")
            self.model.stop_training = True

    def on_train_end(self, logs: dict | None = None) -> None:
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


# ---------------------------------------------------------------------------
# Consistency check & TFLite export
# ---------------------------------------------------------------------------

def consistency_stats(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    D = 1.0 - R @ R.T
    k = len(R)
    iu = np.triu_indices(k, 1)
    avg = D.sum(1) / (k - 1)
    return D[iu], avg


def degrade_bad_photo(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rng.uniform(-30, 30), rng.uniform(0.7, 0.9))
    out = cv2.warpAffine(img, M, (w, h), borderValue=255)
    out = cv2.GaussianBlur(out, (9, 9), 0)
    out = np.clip(out.astype(np.float32) + rng.normal(0, 25, out.shape), 0, 255).astype(np.uint8)
    out[:, : w // 3] = 255
    return out


def run_consistency_eval(
    encoder: keras.Model,
    val_writers: list[str],
    test_writers: list[str],
    by_writer: dict[str, dict[str, list[str]]],
    emb: dict[str, np.ndarray],
    clean_map: dict[str, np.ndarray],
) -> tuple[float, list[dict]]:
    def clean_sets(writers: list[str], n_sets: int, rng: np.random.Generator):
        for w in writers:
            gen = by_writer[w]["genuine"]
            for _ in range(n_sets):
                yield w, [gen[int(i)] for i in rng.choice(len(gen), CFG.n_refs, replace=False)]

    rng_c = np.random.default_rng(SEED + 5)
    max_avgs = []
    for _, refs in clean_sets(val_writers, 100, rng_c):
        _, avg = consistency_stats(np.stack([emb[p] for p in refs]))
        max_avgs.append(float(avg.max()))
    cons_thr = float(np.percentile(max_avgs, CFG.consistency_percentile))

    rng_t = np.random.default_rng(SEED + 6)
    stats: dict[str, list[dict]] = {"clean": [], "other_writer": [], "bad_photo": []}
    for w, refs in clean_sets(test_writers, 100, rng_t):
        R = np.stack([emb[p] for p in refs])
        pair, avg = consistency_stats(R)
        stats["clean"].append({"warn": avg.max() > cons_thr, "mean_pair": float(pair.mean())})

        bad_pos = int(rng_t.integers(CFG.n_refs))
        other_w = str(rng_t.choice([x for x in test_writers if x != w]))
        R2 = R.copy()
        other_g = by_writer[other_w]["genuine"]
        R2[bad_pos] = emb[other_g[int(rng_t.integers(len(other_g)))]]
        pair, avg = consistency_stats(R2)
        stats["other_writer"].append({
            "warn": avg.max() > cons_thr,
            "found": int(np.argmax(avg)) == bad_pos,
            "mean_pair": float(pair.mean()),
        })

        R3 = R.copy()
        bad_img = degrade_bad_photo(clean_map[refs[bad_pos]], rng_t)
        R3[bad_pos] = encoder.predict(to_model_input([bad_img]), verbose=0)[0]
        pair, avg = consistency_stats(R3)
        stats["bad_photo"].append({
            "warn": avg.max() > cons_thr,
            "found": int(np.argmax(avg)) == bad_pos,
            "mean_pair": float(pair.mean()),
        })

    rows = []
    for k, v in stats.items():
        df = pd.DataFrame(v)
        rows.append({
            "reference set": k,
            "warning rate": float(df.warn.mean()),
            "outlier correctly identified": float(df.found.mean()) if "found" in df else float("nan"),
            "mean consistency score (mean pairwise dist)": float(df.mean_pair.mean()),
            "sets": len(df),
        })
    return cons_thr, rows


def export_tflite_variants(
    encoder: keras.Model,
    test_trials: list[dict],
    test_paths: list[str],
    clean_map: dict[str, np.ndarray],
    keras_emb: dict[str, np.ndarray],
    agg: str,
    thr: float,
) -> tuple[str, list[dict]]:
    saved_dir = OUT / "checkpoints" / "saved_model"

    def convert(mode: str) -> bytes:
        try:
            conv = tf.lite.TFLiteConverter.from_keras_model(encoder)
        except Exception:
            encoder.export(str(saved_dir))
            conv = tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))
        if mode == "float16":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.target_spec.supported_types = [tf.float16]
        elif mode == "dynamic_int8":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
        return conv.convert()

    def run_tfl(blob: bytes, canvases: list[np.ndarray]) -> np.ndarray:
        interp = tf.lite.Interpreter(model_content=blob)
        interp.allocate_tensors()
        i_in = interp.get_input_details()[0]["index"]
        i_out = interp.get_output_details()[0]["index"]
        out = []
        for c in canvases:
            interp.set_tensor(i_in, to_model_input([c]))
            interp.invoke()
            out.append(interp.get_tensor(i_out)[0].copy())
        return np.stack(out)

    def bench_ms(blob: bytes, sample_canvas: np.ndarray, runs: int = 50) -> float:
        interp = tf.lite.Interpreter(model_content=blob)
        interp.allocate_tensors()
        i_in = interp.get_input_details()[0]["index"]
        x = to_model_input([sample_canvas])
        for _ in range(5):
            interp.set_tensor(i_in, x)
            interp.invoke()
        t0 = time.perf_counter()
        for _ in range(runs):
            interp.set_tensor(i_in, x)
            interp.invoke()
        return (time.perf_counter() - t0) / runs * 1000.0

    canvases = [clean_map[p] for p in test_paths]
    keras_mat = np.stack([keras_emb[p] for p in test_paths])
    blobs: dict[str, bytes] = {}
    rows: list[dict] = []

    for mode in ("float32", "float16", "dynamic_int8"):
        blob = convert(mode)
        blobs[mode] = blob
        (OUT / "export" / f"signature_encoder_{mode}.tflite").write_bytes(blob)
        vecs = run_tfl(blob, canvases)
        tfl_emb = dict(zip(test_paths, vecs))
        d_, l_ = score_trials(test_trials, tfl_emb, agg)
        m_ = metrics_at(d_, l_, thr)
        oracle_eer, _ = eer_and_threshold(d_, l_)
        rows.append({
            "variant": mode,
            "size_KB": round(len(blob) / 1024.0, 1),
            "latency_ms (desktop CPU)": round(bench_ms(blob, canvases[0]), 2),
            "max |emb diff| vs Keras": float(np.abs(vecs - keras_mat).max()),
            "test EER (oracle)": oracle_eer,
            "FAR @ Keras thr": m_["far"],
            "FRR @ Keras thr": m_["frr"],
            "accuracy @ Keras thr": m_["accuracy"],
            "f1 @ Keras thr": m_["f1"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "evaluation" / "tflite_variants.csv", index=False)
    base_eer = df.loc[df.variant == "float32", "test EER (oracle)"].iloc[0]
    ok = df[(df["test EER (oracle)"] <= base_eer + 0.01) & (df["max |emb diff| vs Keras"] < 0.1)].sort_values("size_KB")
    chosen = str(ok.iloc[0].variant) if len(ok) else "float32"
    (OUT / "export" / "signature_encoder.tflite").write_bytes(blobs[chosen])
    return chosen, rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"=== Signature Verification {RUN_NAME} ({CFG.img_height}x{CFG.img_width}) ===")
    print("TensorFlow:", tf.__version__, "| Keras:", keras.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))

    cedar_samples = parse_cedar(ROOT / "datasets" / "raw" / "CEDAR")
    bhsig_samples = parse_bhsig260(ROOT / "datasets" / "raw" / "BHSig260")
    icdar_samples = parse_icdar2011(ROOT / "datasets" / "raw" / "ICDAR2011")
    print(f"Parsed samples -> CEDAR: {len(cedar_samples)} | BHSig260: {len(bhsig_samples)} | ICDAR2011: {len(icdar_samples)}")

    all_samples = cedar_samples + bhsig_samples + icdar_samples
    clean_map, photo_map, failed = build_image_caches(all_samples)

    by_writer: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"genuine": [], "forgery": []})
    writer_source: dict[str, str] = {}
    for s in sorted(all_samples, key=lambda x: (x.writer, x.label, x.idx)):
        if s.path in clean_map:
            by_writer[s.writer][s.label].append(s.path)
            writer_source[s.writer] = s.source

    # Load frozen CEDAR splits (exact same 36 / 11 / 8 writers as v1)
    cedar_split = json.loads((ROOT / "datasets" / "splits" / "cedar_writer_splits.json").read_text(encoding="utf-8"))
    cedar_train = [f"cedar_{w}" for w in cedar_split["train"]]
    cedar_val = [f"cedar_{w}" for w in cedar_split["val"]]
    cedar_test = [f"cedar_{w}" for w in cedar_split["test"]]
    assert set(cedar_train).isdisjoint(cedar_val)
    assert set(cedar_train).isdisjoint(cedar_test)
    assert set(cedar_val).isdisjoint(cedar_test)

    # Split BHSig260 and ICDAR2011 deterministically (mostly train, small held-out cross-dataset test)
    rng_sp = np.random.default_rng(SEED)
    bhsig_eligible = sorted(
        w for w, g in by_writer.items()
        if writer_source[w] == "bhsig260" and len(g["genuine"]) >= CFG.n_refs + 1 and len(g["forgery"]) >= 1
    )
    icdar_eligible = sorted(
        w for w, g in by_writer.items()
        if writer_source[w] == "icdar2011" and len(g["genuine"]) >= CFG.n_refs + 1 and len(g["forgery"]) >= 1
    )

    bhsig_perm = list(rng_sp.permutation(bhsig_eligible))
    bhsig_test = sorted(bhsig_perm[:20]) if len(bhsig_perm) > 30 else []
    bhsig_train = sorted(bhsig_perm[20:]) if len(bhsig_perm) > 30 else bhsig_eligible

    icdar_perm = list(rng_sp.permutation(icdar_eligible))
    icdar_test = sorted(icdar_perm[:10]) if len(icdar_perm) > 20 else []
    icdar_train = sorted(icdar_perm[10:]) if len(icdar_perm) > 20 else icdar_eligible

    writers_by_source = {
        "cedar": cedar_train,
        "bhsig260": bhsig_train,
        "icdar2011": icdar_train,
    }
    print(
        f"Training writers -> CEDAR: {len(cedar_train)} | BHSig260: {len(bhsig_train)} | "
        f"ICDAR2011: {len(icdar_train)} (total {len(cedar_train) + len(bhsig_train) + len(icdar_train)})"
    )
    print(
        f"Evaluation writers -> CEDAR val: {len(cedar_val)} | CEDAR test: {len(cedar_test)} | "
        f"BHSig260 test: {len(bhsig_test)} | ICDAR2011 test: {len(icdar_test)}"
    )

    # Save multi-dataset split manifest
    (OUT / "evaluation" / "multi_dataset_splits.json").write_text(
        json.dumps({
            "cedar_train": cedar_train,
            "cedar_val": cedar_val,
            "cedar_test": cedar_test,
            "bhsig260_train": bhsig_train,
            "bhsig260_test": bhsig_test,
            "icdar2011_train": icdar_train,
            "icdar2011_test": icdar_test,
        }, indent=2),
        encoding="utf-8",
    )

    # Build CEDAR val/test trials (same seed convention as v1/v2)
    cedar_val_trials = make_trials(cedar_val, by_writer, SEED + 11 + CFG.n_refs)
    cedar_test_trials = make_trials(cedar_test, by_writer, SEED + 22 + CFG.n_refs)
    cedar_val_paths = sorted({p for t in cedar_val_trials for p in t["refs"] + t["genuine"] + t["forgery"]})
    cedar_test_paths = sorted({p for t in cedar_test_trials for p in t["refs"] + t["genuine"] + t["forgery"]})

    # Baselines: HOG (NumPy) + Untrained encoder
    print("Evaluating baselines on CEDAR (128x256)...")
    hog_emb = {p: numpy_hog(clean_map[p]) for p in cedar_val_paths + cedar_test_paths}
    d_hv, l_hv = score_trials(cedar_val_trials, hog_emb, "min")
    hv_eer, hv_thr = eer_and_threshold(d_hv, l_hv)
    d_ht, l_ht = score_trials(cedar_test_trials, hog_emb, "min")
    ht_oracle, _ = eer_and_threshold(d_ht, l_ht)
    hog_row = {"system": "HOG baseline (128x256)", "aggregation": "min", "threshold": hv_thr,
               "val_eer": hv_eer, "test_eer_oracle": ht_oracle, **metrics_at(d_ht, l_ht, hv_thr)}
    print("  HOG:", {k: round(v, 4) if isinstance(v, float) else v for k, v in hog_row.items()})

    encoder, backbone = build_encoder()
    print(f"Encoder params: {encoder.count_params():,}")

    # Balanced PK training generator
    train_seq = BalancedPKSequence(
        writers_by_source=writers_by_source,
        source_weights={"cedar": 0.40, "bhsig260": 0.35, "icdar2011": 0.25},
        by_writer=by_writer,
        clean_map=clean_map,
        photo_map=photo_map,
        steps_per_epoch=CFG.steps_per_epoch,
        seed=SEED,
    )

    # Stage 1: train embedding head (backbone frozen)
    print(f"\n--- Stage 1: Head training ({CFG.freeze_epochs} epochs, lr={CFG.lr_head}) ---")
    backbone.trainable = False
    encoder.compile(optimizer=keras.optimizers.Adam(CFG.lr_head), loss=online_signature_triplet_loss)
    h1 = encoder.fit(train_seq, epochs=CFG.freeze_epochs, verbose=2)

    # Stage 2: fine-tune last 60 weighted layers (BatchNorm frozen)
    print(f"\n--- Stage 2: Backbone fine-tuning (up to {CFG.finetune_epochs} epochs, lr={CFG.lr_finetune}) ---")
    set_trainable_last(encoder, backbone, CFG.unfreeze_weighted_layers)
    encoder.compile(optimizer=keras.optimizers.Adam(CFG.lr_finetune), loss=online_signature_triplet_loss)
    best_ckpt = OUT / "checkpoints" / f"encoder_{RUN_NAME}.keras"
    val_cb = ValEERCallback(
        val_trials=cedar_val_trials,
        val_paths=cedar_val_paths,
        clean_map=clean_map,
        photo_map=photo_map,
        best_path=best_ckpt,
        patience=6,
    )
    lr_cb = keras.callbacks.ReduceLROnPlateau(
        monitor="val_eer_combined", mode="min", factor=0.5, patience=3, min_lr=1e-6, verbose=1
    )
    encoder.fit(train_seq, epochs=CFG.finetune_epochs, verbose=2, callbacks=[val_cb, lr_cb])

    # Save training history
    hist_df = pd.DataFrame(val_cb.history)
    hist_df.to_csv(OUT / "evaluation" / "training_history.csv", index=False)

    # Plot training curves
    if len(hist_df):
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        ax[0].plot(hist_df["epoch"], hist_df["loss"], label="train active triplet loss")
        ax[0].set_title("Stage 2 Training Loss")
        ax[0].legend()
        ax[1].plot(hist_df["epoch"], hist_df["val_eer_clean"], label="CEDAR val EER (clean)")
        ax[1].plot(hist_df["epoch"], hist_df["val_eer_photo"], label="CEDAR val EER (photo-sim)")
        ax[1].set_title("Validation EER (3-ref min)")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(OUT / "figures" / "training_curves.png", dpi=110)
        plt.close(fig)

    # Full evaluation on CEDAR clean + photo-sim (pick best aggregation on val)
    print("\n--- Final Evaluation ---")
    emb_val_clean = embed_paths(encoder, cedar_val_paths, clean_map)
    emb_test_clean = embed_paths(encoder, cedar_test_paths, clean_map)
    emb_val_photo = embed_paths(encoder, cedar_val_paths, photo_map)
    emb_test_photo = embed_paths(encoder, cedar_test_paths, photo_map)

    best_clean = None
    for how in STRATEGIES:
        dv, lv = score_trials(cedar_val_trials, emb_val_clean, how)
        eer_v, thr_v = eer_and_threshold(dv, lv)
        if best_clean is None or eer_v < best_clean["val_eer"]:
            best_clean = {"aggregation": how, "val_eer": eer_v, "threshold": thr_v}
    assert best_clean is not None

    agg = best_clean["aggregation"]
    thr_clean = best_clean["threshold"]
    dt_c, lt_c = score_trials(cedar_test_trials, emb_test_clean, agg)
    m_test_clean = metrics_at(dt_c, lt_c, thr_clean)
    oracle_clean, _ = eer_and_threshold(dt_c, lt_c)

    # Photo-sim @ clean threshold AND @ photo-sim val threshold
    dt_p, lt_p = score_trials(cedar_test_trials, emb_test_photo, agg)
    m_test_photo_at_clean = metrics_at(dt_p, lt_p, thr_clean)
    oracle_photo, _ = eer_and_threshold(dt_p, lt_p)

    dv_p, lv_p = score_trials(cedar_val_trials, emb_val_photo, agg)
    eer_vp, thr_photo = eer_and_threshold(dv_p, lv_p)
    m_test_photo_own = metrics_at(dt_p, lt_p, thr_photo)

    # Combined (clean + photo) val threshold (best for real phone app!)
    dv_all = np.concatenate([score_trials(cedar_val_trials, emb_val_clean, agg)[0], dv_p])
    lv_all = np.concatenate([score_trials(cedar_val_trials, emb_val_clean, agg)[1], lv_p])
    eer_val_mixed, thr_mixed = eer_and_threshold(dv_all, lv_all)
    m_test_clean_mixed_thr = metrics_at(dt_c, lt_c, thr_mixed)
    m_test_photo_mixed_thr = metrics_at(dt_p, lt_p, thr_mixed)

    comparison = [
        hog_row,
        {
            "system": f"{RUN_NAME} | CEDAR clean @ clean thr",
            "aggregation": agg,
            "threshold": thr_clean,
            "val_eer": best_clean["val_eer"],
            "test_eer_oracle": oracle_clean,
            **m_test_clean,
        },
        {
            "system": f"{RUN_NAME} | CEDAR photo-sim @ clean thr",
            "aggregation": agg,
            "threshold": thr_clean,
            "val_eer": float("nan"),
            "test_eer_oracle": oracle_photo,
            **m_test_photo_at_clean,
        },
        {
            "system": f"{RUN_NAME} | CEDAR photo-sim @ own thr",
            "aggregation": agg,
            "threshold": thr_photo,
            "val_eer": eer_vp,
            "test_eer_oracle": oracle_photo,
            **m_test_photo_own,
        },
        {
            "system": f"{RUN_NAME} | CEDAR clean @ mixed thr",
            "aggregation": agg,
            "threshold": thr_mixed,
            "val_eer": eer_val_mixed,
            "test_eer_oracle": oracle_clean,
            **m_test_clean_mixed_thr,
        },
        {
            "system": f"{RUN_NAME} | CEDAR photo-sim @ mixed thr",
            "aggregation": agg,
            "threshold": thr_mixed,
            "val_eer": eer_val_mixed,
            "test_eer_oracle": oracle_photo,
            **m_test_photo_mixed_thr,
        },
    ]

    # Cross-dataset held-out tests (BHSig260 + ICDAR2011)
    for name, test_w in (("BHSig260 held-out", bhsig_test), ("ICDAR2011 held-out", icdar_test)):
        if not test_w:
            continue
        tr = make_trials(test_w, by_writer, SEED + 77, repeats=20)
        ps = sorted({p for t in tr for p in t["refs"] + t["genuine"] + t["forgery"]})
        em = embed_paths(encoder, ps, clean_map)
        dx, lx = score_trials(tr, em, agg)
        ox, _ = eer_and_threshold(dx, lx)
        comparison.append({
            "system": f"{RUN_NAME} | {name} @ clean thr",
            "aggregation": agg,
            "threshold": thr_clean,
            "val_eer": float("nan"),
            "test_eer_oracle": ox,
            **metrics_at(dx, lx, thr_clean),
        })

    cmp_df = pd.DataFrame(comparison)
    print(cmp_df[["system", "val_eer", "test_eer_oracle", "far", "frr", "accuracy", "precision", "recall", "f1", "auc"]].round(4).to_string(index=False))
    cmp_df.to_csv(OUT / "evaluation" / "model_comparison.csv", index=False)

    # Consistency check on CEDAR
    all_cedar_emb = {**emb_val_clean, **emb_test_clean}
    cons_thr, cons_rows = run_consistency_eval(encoder, cedar_val, cedar_test, by_writer, all_cedar_emb, clean_map)
    pd.DataFrame(cons_rows).to_csv(OUT / "evaluation" / "consistency_check.csv", index=False)
    print(f"\nConsistency threshold (p95): {cons_thr:.4f}")
    print(pd.DataFrame(cons_rows).round(4).to_string(index=False))

    # TFLite export (using mixed threshold calibrated on clean + photo-sim val for best phone behavior)
    print("\n--- Exporting TFLite variants ---")
    chosen_variant, tfl_rows = export_tflite_variants(
        encoder, cedar_test_trials, cedar_test_paths, clean_map, emb_test_clean, agg, thr_clean
    )
    print(pd.DataFrame(tfl_rows).round(4).to_string(index=False))
    print("Selected TFLite variant:", chosen_variant)

    # Save verification_config.json
    config_json = {
        "version": 2,
        "model_file": "signature_encoder.tflite",
        "model_variant": chosen_variant,
        "input": {
            "height": CFG.img_height,
            "width": CFG.img_width,
            "size": CFG.img_height,
            "channels": 1,
            "layout": "NHWC",
            "dtype": "float32",
            "normalization": "x / 127.5 - 1",
        },
        "embedding_dim": CFG.embedding_dim,
        "distance": "1 - dot(u, v) with L2-normalised embeddings (cosine distance)",
        "n_references": CFG.n_refs,
        "aggregation": agg,
        "decision": {
            "accept_if_distance_leq": thr_mixed,
            "accept_if_distance_leq_clean_only": thr_clean,
            "similarity": "1 - distance",
            "calibrated_on": "CEDAR validation writers (clean + photo-sim)",
        },
        "consistency_check": {
            "warn_if_max_avg_distance_gt": cons_thr,
            "criterion": "for each reference: mean distance to the other references; outlier = the largest",
            "score": "mean pairwise distance",
        },
        "preprocessing": asdict(PP),
        "dataset": {
            "sources": [
                "shreelakshmigp/cedardataset",
                "ishanikathuria/handwritten-signature-datasets (BHSig260)",
                "robinreni/signature-verification-dataset (ICDAR2011)",
            ],
            "eval_split": "cedar_writer_splits.json (11 val, 8 test)",
        },
    }
    (OUT / "export" / "verification_config.json").write_text(json.dumps(config_json, indent=2) + "\n", encoding="utf-8")

    # Export 5 parity samples (using exact same 5 CEDAR filenames as v1 for continuity)
    parity_dir = OUT / "export" / "parity"
    parity_dir.mkdir(exist_ok=True)
    parity_entries = []
    chosen_parity = cedar_test_paths[:: max(1, len(cedar_test_paths) // 5)][:5]
    for p in chosen_parity:
        stem = Path(p).stem
        ext = Path(p).suffix
        shutil.copy2(p, parity_dir / f"{stem}_original{ext}")
        cv2.imwrite(str(parity_dir / f"{stem}_preprocessed.png"), clean_map[p])
        parity_entries.append({
            "file": f"{stem}_original{ext}",
            "preprocessed_png": f"{stem}_preprocessed.png",
            "expected_embedding": [float(x) for x in emb_test_clean[p]],
        })
    (parity_dir / "parity_test.json").write_text(json.dumps(parity_entries), encoding="utf-8")

    # Save final_results.json
    summary = {
        "run_name": RUN_NAME,
        "input_shape": [CFG.img_height, CFG.img_width, 1],
        "config": asdict(CFG),
        "writers": {
            "train": {"cedar": len(cedar_train), "bhsig260": len(bhsig_train), "icdar2011": len(icdar_train)},
            "val": {"cedar": len(cedar_val)},
            "test": {"cedar": len(cedar_test), "bhsig260": len(bhsig_test), "icdar2011": len(icdar_test)},
        },
        "selected": {
            "aggregation": agg,
            "threshold_clean": thr_clean,
            "threshold_mixed": thr_mixed,
            "consistency_threshold": cons_thr,
            "tflite_variant": chosen_variant,
        },
        "model_comparison": comparison,
        "consistency_check": cons_rows,
        "tflite": tfl_rows,
    }
    (OUT / "evaluation" / "final_results.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(f"\nSaved all v3 artifacts to {OUT}")


if __name__ == "__main__":
    main()
