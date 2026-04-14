#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Personal Color Preprocessing Pipeline (FaceMesh-only)
Author: ChatGPT (GPT-5 Thinking)
Description:
    - Batch preprocess celebrity face images for personal color research.
    - No YOLO. Uses MediaPipe Face Mesh to localize ROIs (left/right cheek, chin).
    - Generates skin mask (excludes eyes/eyebrows/lips), suppresses specular highlights,
      performs color constancy and mild contrast normalization on LAB L* (skin only).
    - Extracts L*, a*, b* stats per ROI and saves a CSV.
    - Saves debug overlays for visual QA.
Usage:
    python personal_color_preprocess.py --input ./images --output ./out --label spring_warm
Notes:
    - Requires: opencv-python, numpy, mediapipe
    - Install: pip install opencv-python numpy mediapipe
"""
import os
import sys
import glob
import math
import argparse
from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np

# Try to import mediapipe with a friendly message if missing.
try:
    import mediapipe as mp
except Exception as e:
    mp = None
    print("[WARN] mediapipe not available. Install with `pip install mediapipe`. "
          "This script will not run without it.", file=sys.stderr)


# ----------------------------- Utility Functions -----------------------------

def fix_orientation(img: np.ndarray) -> np.ndarray:
    """Assume sRGB, OpenCV loads BGR. If EXIF is needed, user should pre-fix.
    Here we only ensure dtype/3ch and clamp."""
    if img is None:
        return img
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def resize_long_edge(img: np.ndarray, long_edge: int = 1024) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= long_edge:
        return img
    if h >= w:
        new_h = long_edge
        new_w = int(w * (long_edge / h))
    else:
        new_w = long_edge
        new_h = int(h * (long_edge / w))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def laplacian_var(img: np.ndarray) -> float:
    return cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def draw_poly(img: np.ndarray, pts: np.ndarray, color=(0,255,0), alpha=0.35):
    overlay = img.copy()
    cv2.fillPoly(overlay, [pts.astype(np.int32)], color)
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)


def circle_mask(shape, center_xy, r):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.circle(mask, (int(center_xy[0]), int(center_xy[1])), int(r), 255, -1, lineType=cv2.LINE_AA)
    return mask


def polygon_mask(shape, pts):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 255, lineType=cv2.LINE_AA)
    return mask


def shades_of_gray_cc(img: np.ndarray, p: int = 6) -> np.ndarray:
    """Shades-of-Gray color constancy in BGR domain."""
    img_f = img.astype(np.float32) + 1e-6
    power = np.power(img_f, p)
    mean_power = np.mean(power, axis=(0, 1))
    norm = np.power(mean_power, 1.0 / p)
    scale = np.mean(norm) / norm
    img_cc = img_f * scale
    return np.clip(img_cc, 0, 255).astype(np.uint8)


# def clahe_on_L_skin_only(bgr: np.ndarray, skin_mask: np.ndarray,
#                          clip=2.0, tile=(8, 8)) -> np.ndarray:
#     lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
#     L, a, b = cv2.split(lab)
#     clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
#     L_eq = L.copy()
#     # Apply only on skin area
#     L_eq[skin_mask > 0] = clahe.apply(L[skin_mask > 0])
#     lab_eq = cv2.merge([L_eq, a, b])
#     return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

def clahe_on_L_skin_only(bgr: np.ndarray, skin_mask: np.ndarray,
                         clip=2.0, tile=(8, 8)) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
    
    # 전체 L 채널 CLAHE 적용
    L_clahe_full = clahe.apply(L)
    
    # skin_mask가 있는 부분만 CLAHE 값으로 교체
    L[skin_mask > 0] = L_clahe_full[skin_mask > 0]
    
    lab_eq = cv2.merge([L, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)



def suppress_specular(bgr: np.ndarray, skin_mask: np.ndarray) -> np.ndarray:
    """Reduce specular highlights within skin using HSV rule + median replace."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    S_f = S.astype(np.float32) / 255.0
    V_f = V.astype(np.float32) / 255.0

    spec = ((V_f > 0.85) & (S_f < 0.15) & (skin_mask > 0))
    spec = spec.astype(np.uint8) * 255

    # Replace specular pixels using median of 5x5 within skin.
    bgr_med = cv2.medianBlur(bgr, 5)
    out = bgr.copy()
    for c in range(3):
        ch = out[:, :, c]
        ch[spec > 0] = bgr_med[:, :, c][spec > 0]
        out[:, :, c] = ch
    return out


# ----------------------------- Face / ROI Helpers ----------------------------

@dataclass
class FaceROIs:
    left_cheek_center: Tuple[float, float]
    right_cheek_center: Tuple[float, float]
    chin_center: Tuple[float, float]
    radius: float


def landmark_xy(landmark, w, h):
    return np.array([landmark.x * w, landmark.y * h])


def get_face_masks(img: np.ndarray, face_landmarks) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build face oval mask and masks for eyes/lips using canonical landmark sets."""
    h, w = img.shape[:2]
    pts = np.array([(lm.x * w, lm.y * h) for lm in face_landmarks.landmark])

    # Indices from MediaPipe face geometry (commonly used subsets)
    # Face oval (approx):
    face_oval_idx = np.array([10,  338, 297, 332, 284, 251, 389, 356, 454, 323,
                              361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
                              176, 149, 150,   136, 172, 58,  132, 93,  234,
                              127, 162, 21,  54, 103, 67,  109, 10])
    # Lips outer:
    lips_outer_idx = np.array([61,146,91,181,84,17,314,405,321,375,291,
                               308,324,318,402,317,14,87,178,88,95])
    # Eyes (approx, outer contours):
    left_eye_idx = np.array([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246])
    right_eye_idx = np.array([263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466])

    face_oval = polygon_mask(img.shape, pts[face_oval_idx])
    lips = polygon_mask(img.shape, pts[lips_outer_idx])
    left_eye = polygon_mask(img.shape, pts[left_eye_idx])
    right_eye = polygon_mask(img.shape, pts[right_eye_idx])
    eyes = cv2.bitwise_or(left_eye, right_eye)

    return face_oval, eyes, lips


def compute_rois(img: np.ndarray, face_landmarks) -> FaceROIs:
    """Cheek/chin ROI centers using three anchor indices per area."""
    h, w = img.shape[:2]
    # Provided stable reference triplets
    left_ids = [205, 50, 187]
    right_ids = [425, 280, 411]
    chin_ids = [152, 199, 200]

    def center(ids):
        xs = [face_landmarks.landmark[i].x * w for i in ids]
        ys = [face_landmarks.landmark[i].y * h for i in ids]
        return (float(np.mean(xs)), float(np.mean(ys)))

    # Radius proportional to inter-ocular distance
    left_eye_center = np.array([face_landmarks.landmark[33].x * w,
                                face_landmarks.landmark[33].y * h])
    right_eye_center = np.array([face_landmarks.landmark[263].x * w,
                                 face_landmarks.landmark[263].y * h])
    iod = np.linalg.norm(left_eye_center - right_eye_center)
    r = max(8.0, iod * 0.11)  # 18~22px when long edge ~1024

    return FaceROIs(center(left_ids), center(right_ids), center(chin_ids), r)


def build_skin_mask(img: np.ndarray, face_mask: np.ndarray, eyes_mask: np.ndarray, lips_mask: np.ndarray) -> np.ndarray:
    """Skin candidate within face oval, excluding eyes/lips and high saturation cosmetics."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    S_f = S.astype(np.float32) / 255.0
    V_f = V.astype(np.float32) / 255.0

    # Base skin via broad YCbCr range
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = cv2.split(ycrcb)
    skin_ycrcb = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))

    skin = cv2.bitwise_and(skin_ycrcb, face_mask)

    # Remove high makeup areas using saturation thresholds
    high_lip = (S_f > 0.45).astype(np.uint8) * 255
    high_eye = (S_f > 0.35).astype(np.uint8) * 255

    # Subtract anatomical masks first
    skin = cv2.bitwise_and(skin, cv2.bitwise_not(eyes_mask))
    skin = cv2.bitwise_and(skin, cv2.bitwise_not(lips_mask))

    # Also wipe remaining strongly saturated pixels
    skin[high_lip > 0] = 0
    skin[high_eye > 0] = 0

    # Morphology to clean
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel, iterations=1)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel, iterations=1)
    return skin


def mean_std_Lab(lab_img: np.ndarray, mask: np.ndarray) -> Tuple[float, float, float, float, float, float, int]:
    L, a, b = cv2.split(lab_img)
    m = mask > 0
    n = int(np.count_nonzero(m))
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0
    return (float(np.mean(L[m])), float(np.mean(a[m])), float(np.mean(b[m])),
            float(np.std(L[m])), float(np.std(a[m])), float(np.std(b[m])), n)


# ----------------------------- Main Pipeline --------------------------------

def process_image(path: str, label: str, args) -> Dict:
    img0 = cv2.imread(path, cv2.IMREAD_COLOR)
    if img0 is None:
        return {"path": path, "status": "read_fail"}
    img0 = fix_orientation(img0)
    img = resize_long_edge(img0, args.long_edge)

    # quality filter
    if laplacian_var(img) < args.blurry_var:
        return {"path": path, "status": "too_blurry"}

    # Face Mesh
    mp_face_mesh = mp.solutions.face_mesh
    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                               refine_landmarks=True) as face_mesh:
        res = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return {"path": path, "status": "no_face"}

    fl = res.multi_face_landmarks[0]
    face_mask, eyes_mask, lips_mask = get_face_masks(img, fl)
    rois = compute_rois(img, fl)

    # Skin mask & specular suppression & color constancy
    skin_mask = build_skin_mask(img, face_mask, eyes_mask, lips_mask)
    img = suppress_specular(img, skin_mask)
    img = shades_of_gray_cc(img, p=6)
    img = clahe_on_L_skin_only(img, skin_mask, clip=args.clahe_clip, tile=(8,8))

    # ROI masks (and with skin mask)
    m_left  = cv2.bitwise_and(circle_mask(img.shape, rois.left_cheek_center, rois.radius), skin_mask)
    m_right = cv2.bitwise_and(circle_mask(img.shape, rois.right_cheek_center, rois.radius), skin_mask)
    m_chin  = cv2.bitwise_and(circle_mask(img.shape, rois.chin_center, rois.radius), skin_mask)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    Lm, am, bm, Ls, asd, bs, n_left  = mean_std_Lab(lab, m_left)
    Lm2, am2, bm2, Ls2, asd2, bs2, n_right = mean_std_Lab(lab, m_right)
    Lm3, am3, bm3, Ls3, asd3, bs3, n_chin  = mean_std_Lab(lab, m_chin)

    # Debug overlay
    debug = img0.copy()
    # scale roi centers back to original if resized
    scale_x = img0.shape[1] / img.shape[1]
    scale_y = img0.shape[0] / img.shape[0]

    def scale_pt(pt):
        return (int(pt[0]*scale_x), int(pt[1]*scale_y))

    cv2.circle(debug, scale_pt(rois.left_cheek_center), int(rois.radius*scale_x), (0,255,0), 2, cv2.LINE_AA)
    cv2.circle(debug, scale_pt(rois.right_cheek_center), int(rois.radius*scale_x), (0,255,0), 2, cv2.LINE_AA)
    cv2.circle(debug, scale_pt(rois.chin_center),  int(rois.radius*scale_x), (0,255,0), 2, cv2.LINE_AA)
    # Face oval preview
    face_mask_big = cv2.resize(face_mask, (img0.shape[1], img0.shape[0]), interpolation=cv2.INTER_NEAREST)
    overlay = debug.copy()
    overlay[face_mask_big>0] = (overlay[face_mask_big>0]*0.6 + np.array([0,80,0])).astype(np.uint8)
    debug = cv2.addWeighted(overlay, 0.4, debug, 0.6, 0)

    os.makedirs(args.debug_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    cv2.imwrite(os.path.join(args.debug_dir, f"{base}_debug.jpg"), debug)

    record = {
        "path": path, "label": label, "status": "ok",
        "L_left": Lm, "a_left": am, "b_left": bm, "n_left": n_left,
        "L_right": Lm2, "a_right": am2, "b_right": bm2, "n_right": n_right,
        "L_chin": Lm3, "a_chin": am3, "b_chin": bm3, "n_chin": n_chin
    }
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input folder containing images (recursively searched).")
    parser.add_argument("--output", required=True, help="Output folder for CSV and debug images.")
    parser.add_argument("--label", required=True, help="Label to assign to all images in this run (e.g., spring_warm).")
    parser.add_argument("--long_edge", type=int, default=1024, help="Resize long edge.")
    parser.add_argument("--blurry_var", type=float, default=120.0, help="Laplacian variance threshold for blur removal.")
    parser.add_argument("--clahe_clip", type=float, default=2.0, help="CLAHE clip limit for L* equalization on skin.")
    parser.add_argument("--n_clusters", type=int, default=4, help="Number of clusters for K-means.")
    args = parser.parse_args()

    if mp is None:
        print("[ERROR] mediapipe is not installed. Please `pip install mediapipe` and retry.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output, exist_ok=True)
    args.debug_dir = os.path.join(args.output, "debug")
    os.makedirs(args.debug_dir, exist_ok=True)

    # 이미지 경로 수집
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    paths = []
    for ext in exts:
        paths += glob.glob(os.path.join(args.input, "**", ext), recursive=True)
    paths = sorted(paths)
    if not paths:
        print("[WARN] No images found under", args.input)

    import csv
    records = []
    for p in paths:
        rec = process_image(p, args.label, args)
        records.append(rec)
        print(f"[{rec['status']}] {p}")

    # ===== K-means 적용 =====
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    import numpy as np

    # 'ok' 상태인 것만 대상으로 L,a,b 9개 값 추출
    features = []
    valid_idx = []
    for i, r in enumerate(records):
        if r["status"] != "ok":
            features.append([np.nan]*9)
        else:
            features.append([
                r["L_left"],  r["a_left"],  r["b_left"],
                r["L_right"], r["a_right"], r["b_right"],
                r["L_chin"],  r["a_chin"],  r["b_chin"]
            ])
            valid_idx.append(i)
    features = np.array(features, dtype=np.float32)

    # NaN → 컬럼별 평균 대치
    col_means = np.nanmean(features, axis=0)
    for j in range(features.shape[1]):
        mask = np.isnan(features[:, j])
        features[mask, j] = col_means[j]

    # 표준화
    scaler = StandardScaler()
    features_std = scaler.fit_transform(features)

    # 군집화
    kmeans = KMeans(n_clusters=args.n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(features_std)

    # cluster 결과를 record에 추가
    for i in range(len(records)):
        records[i]["cluster"] = int(clusters[i])

    # ===== CSV 저장 =====
    csv_path = os.path.join(args.output, "features_with_clusters.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path","label","status",
                         "L_left","a_left","b_left","n_left",
                         "L_right","a_right","b_right","n_right",
                         "L_chin","a_chin","b_chin","n_chin",
                         "cluster"])
        for r in records:
            writer.writerow([
                r.get("path",""), r.get("label",""), r.get("status",""),
                r.get("L_left",""), r.get("a_left",""), r.get("b_left",""), r.get("n_left",""),
                r.get("L_right",""), r.get("a_right",""), r.get("b_right",""), r.get("n_right",""),
                r.get("L_chin",""), r.get("a_chin",""), r.get("b_chin",""), r.get("n_chin",""),
                r.get("cluster","")
            ])

    print(f"✅ 전처리 및 K-means 완료! CSV 저장: {csv_path}")



if __name__ == "__main__":
    main()
