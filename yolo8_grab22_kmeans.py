# flower_split_palette.py
# YOLO → Dual GrabCut (Flower vs Wrapping) → LAB KMeans Palette (Flower=5, Wrap=3)

import argparse
from pathlib import Path
import json
import cv2
import numpy as np
from ultralytics import YOLO
from sklearn.cluster import MiniBatchKMeans
import matplotlib.pyplot as plt

# ------------------------------
# Utils
# ------------------------------
def rgb_to_hex(c):
    return f"#{int(c[0]):02x}{int(c[1]):02x}{int(c[2]):02x}"

def plot_palette(colors_rgb, fracs=None, save_path=None, title="Palette"):
    K = len(colors_rgb); W = 420
    swatch = np.zeros((60, W, 3), np.uint8)
    if K:
        if fracs is None: fracs = [1.0/K] * K
        x = 0
        for c, p in zip(colors_rgb, fracs):
            w = max(1, int(W * float(p)))
            swatch[:, x:x+w, :] = c
            x += w
    plt.figure(figsize=(5.2, 2))
    plt.imshow(swatch); plt.axis("off"); plt.title(title)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150); plt.close()
    else:
        plt.show()

# ------------------------------
# YOLO: pick largest box (or by class)
# ------------------------------
def detect_bouquet_box(model, image_rgb, target_cls=None, conf_thres=0.25):
    rs = model.predict(image_rgb, verbose=False, conf=conf_thres)
    if not rs or rs[0].boxes is None or len(rs[0].boxes) == 0:
        return None
    boxes = rs[0].boxes
    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    cls  = boxes.cls.cpu().numpy().astype(int)
    idxs = np.arange(len(xyxy)) if target_cls is None else np.where(cls == int(target_cls))[0]
    if len(idxs) == 0: return None
    areas = [(xyxy[i][2]-xyxy[i][0])*(xyxy[i][3]-xyxy[i][1]) for i in idxs]
    i = idxs[int(np.argmax(areas))]
    return tuple(int(v) for v in xyxy[i].tolist())

# ------------------------------
# GrabCut (loose): whole bouquet (flower + wrapping)
# ------------------------------
def grabcut_foreground_rect(roi_rgb, iters=4, rect_ratio=0.15):
    h, w = roi_rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    rect = (int(w*rect_ratio), int(h*rect_ratio),
            int(w*(1-2*rect_ratio)), int(h*(1-2*rect_ratio)))
    cv2.grabCut(roi_rgb, mask, rect, bgdModel, fgdModel, iters, cv2.GC_INIT_WITH_RECT)
    fg_mask = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
    return roi_rgb * fg_mask[:, :, None], fg_mask

# ------------------------------
# Seeds for strong GrabCut (flower only)
# ------------------------------
GC_BGD, GC_FGD, GC_PR_BGD, GC_PR_FGD = 0, 1, 2, 3

def make_flower_seeds(roi_rgb, loose_fg_mask, s_thr=60, v_thr=45, c_thr=30, erode_px=2):
    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
    S, V = hsv[:,:,1], hsv[:,:,2]
    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.int16)
    a = lab[:,:,1] - 128; b = lab[:,:,2] - 128
    C = np.sqrt(a*a + b*b)

    valid  = (loose_fg_mask == 1)
    flower = (S >= s_thr) & (V >= v_thr) & (C >= c_thr) & valid
    paper  = (S <= 30) & (V >= 170) & valid  # very light & low saturation

    if erode_px > 0:
        k = np.ones((erode_px, erode_px), np.uint8)
        flower = cv2.erode(flower.astype(np.uint8), k, iterations=1).astype(bool)

    seed = np.full(roi_rgb.shape[:2], GC_PR_BGD, np.uint8)  # default: probable background
    seed[valid]  = GC_PR_FGD
    seed[paper]  = GC_PR_BGD
    seed[flower] = GC_FGD
    seed[loose_fg_mask == 0] = GC_BGD
    return seed

def run_grabcut_with_mask(roi_rgb, seed_mask, iters=6):
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    work = seed_mask.copy()
    cv2.grabCut(roi_rgb, work, None, bgdModel, fgdModel, iters, cv2.GC_INIT_WITH_MASK)
    hard_fg = ((work == GC_FGD) | (work == GC_PR_FGD)).astype('uint8')
    return hard_fg

# ------------------------------
# ★ valid_preview와 동일한 필터(HSV+LAB Chroma)
# ------------------------------
def adaptive_flower_mask(roi_rgb, loose_fg_mask,
                         s_percentile=55, c_percentile=50,
                         v_min=45, morph=True, exclude_green=True):
    """
    고정 임계값 대신 꽃다발 내 색상 분포의 백분위수를 사용해 동적으로 마스크를 생성.
    채도가 미묘한 꽃(흰색, 크림색 등)에 더 강건함.
    """
    if np.sum(loose_fg_mask) == 0:
        return np.zeros_like(loose_fg_mask)

    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.int16)
    a = lab[:,:,1] - 128
    b = lab[:,:,2] - 128
    C = np.sqrt(a*a + b*b)

    # 꽃다발 영역(loose_fg_mask)에 해당하는 픽셀들의 S, C 값만 추출
    pixels_in_bouquet_s = S[loose_fg_mask == 1]
    pixels_in_bouquet_c = C[loose_fg_mask == 1]

    if len(pixels_in_bouquet_s) == 0:
        return np.zeros_like(loose_fg_mask)

    # S와 C 값의 분포를 보고 동적으로 임계값 결정
    s_threshold = np.percentile(pixels_in_bouquet_s, s_percentile)
    c_threshold = np.percentile(pixels_in_bouquet_c, c_percentile)
    
    # 기본 마스크: 동적 임계값과 최소 밝기 조건을 만족하는 영역
    base = (loose_fg_mask == 1) & (S >= s_threshold) & (C >= c_threshold) & (V >= v_min)

    # (옵션) 초록 잎 제외
    if exclude_green:
        not_green = ~((H >= 45) & (H <= 90))
        base = base & not_green

    mask = base.astype('uint8')
    
    # 형태학적 연산으로 노이즈 제거 및 영역 정리
    if morph:
        k = np.ones((3,3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
        mask = cv2.dilate(mask, k, iterations=1)
        
    return mask


def remove_small(mask, min_area=50):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1: return mask
    keep = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels==i] = 1
    return keep.astype('uint8')


# ------------------------------
# LAB KMeans Palette
# ------------------------------
def extract_palette_lab_ab(rgb_img, mask, k=5, sample_stride=2,
                           vivid_top_p=None,
                           L_percentile=0.80,
                           hue_balance=True,
                           reject_dark=True,    # ★ NEW
                           L_min_keep=40,       # ★ NEW: 대표 L이 이보다 낮으면 버림
                           V_min_keep=35,       # ★ NEW: 군집의 V 중앙값이 낮아도 버림
                           random_state=42):
    if mask.sum() == 0: return [], []

    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)

    ys, xs = np.where(mask == 1)
    idx = np.arange(len(ys))[::max(1, sample_stride)]
    ys, xs = ys[idx], xs[idx]

    H = hsv[ys, xs, 0].astype(np.int32)
    S = hsv[ys, xs, 1].astype(np.float32)

    if vivid_top_p is not None:
        cutoff = np.quantile(S, vivid_top_p)
        keep = S >= cutoff
        if keep.sum() >= max(k*30, 300):
            ys, xs, H, S = ys[keep], xs[keep], H[keep], S[keep]

    if hue_balance:
        bins = [(0,15),(15,45),(45,90),(90,135),(135,160),(160,179)]
        take, per_bin = [], max(150, len(ys)//len(bins)//2)
        rng = np.random.RandomState(random_state)
        for lo,hi in bins:
            idxs = np.where((H>=lo)&(H<=hi))[0]
            if len(idxs):
                take.append(rng.choice(idxs, size=min(per_bin, len(idxs)), replace=False))
        if take:
            take = np.concatenate(take)
            ys, xs = ys[take], xs[take]

    ab = lab[ys, xs, 1:3].reshape(-1, 2).astype(np.float32)
    if len(ab) < k: k = max(1, len(ab))
    km = MiniBatchKMeans(n_clusters=k+2, random_state=random_state)  # ← 여유군집
    labels = km.fit_predict(ab)
    centers_ab = km.cluster_centers_.astype(np.float32)

    L_vals = lab[ys, xs, 0].astype(np.float32)
    V_vals = hsv[ys, xs, 2].astype(np.float32)

    candidates = []
    for c in range(km.n_clusters):
        sel = labels == c
        if not np.any(sel): continue
        L_c = np.quantile(L_vals[sel], L_percentile)
        V_med = float(np.median(V_vals[sel]))
        a_c, b_c = centers_ab[c]
        if reject_dark and (L_c < L_min_keep or V_med < V_min_keep):
            continue  # ★ 어두운 군집 거절
        lab_center = np.array([[[L_c, a_c, b_c]]], dtype=np.float32)
        rgb_center = cv2.cvtColor(lab_center.astype(np.uint8), cv2.COLOR_LAB2RGB)[0,0]
        candidates.append((rgb_center.astype(np.uint8), sel.sum()))

    if not candidates:
        return [], []
    # 빈도순 정렬 후 상위 k개
    candidates.sort(key=lambda x: -x[1])
    colors_rgb = [c for c,_ in candidates[:k]]
    counts = np.array([n for _,n in candidates[:k]], dtype=np.float32)
    fracs = (counts / counts.sum()).tolist()
    return colors_rgb, fracs

# def build_wrap_mask(roi, fg_mask_loose, mask_flower,
#                     v_min=22, s_max=80, min_area=120):
#     """전경-꽃에서 어두운 픽셀/작은 조각을 제거해 포장지만 남김"""
#     hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
#     S, V = hsv[:,:,1], hsv[:,:,2]

#     wrap = ((fg_mask_loose == 1) & (mask_flower == 0)).astype('uint8')

#     # 너무 어두운 배경/그림자 컷 + 너무 채도 높은(꽃 같은) 영역 컷
#     wrap = (wrap == 1) & (V >= v_min) & (S <= s_max)
#     wrap = wrap.astype('uint8')

#     # 작은 조각 제거
#     num, labels, stats, _ = cv2.connectedComponentsWithStats(wrap, connectivity=8)
#     if num > 1:
#         clean = np.zeros_like(wrap)
#         for i in range(1, num):
#             if stats[i, cv2.CC_STAT_AREA] >= min_area:
#                 clean[labels == i] = 1
#         wrap = clean
#     return wrap

def build_wrap_mask(roi, fg_mask_loose, mask_flower, min_area=80):
    """전경-꽃에서 포장지만 남기기"""
    # Simply subtract the flower mask from the loose foreground
    wrap = ((fg_mask_loose == 1) & (mask_flower == 0)).astype('uint8')

    # Remove very dark areas (shadows/internal basket) using a less strict V/L filter
    wrap = remove_dark_from_mask(roi, wrap, v_min=25, l_min=30)
    
    # Apply morphological closing to fill small gaps
    k = np.ones((3,3), np.uint8)
    wrap = cv2.morphologyEx(wrap, cv2.MORPH_CLOSE, k, iterations=1)
    
    # Remove very small, isolated noise particles
    wrap = remove_small(wrap, min_area=min_area)

    return wrap

def remove_dark_from_mask(rgb_img, mask, v_min=30, l_min=28):
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    V = hsv[:,:,2]
    L = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)[:,:,0]
    keep = (mask==1) & (V >= v_min) & (L >= l_min)
    return keep.astype('uint8')

# ------------------------------
# Process one image
# ------------------------------
def process_image(img_path, model, save_dir,
                  target_cls=None, conf=0.25,
                  k_flower=5, k_wrap=3,
                  loose_iters=5, loose_rect_ratio=0.08,
                  seed_s=60, seed_v=45, seed_c=30, seed_erode=2,
                  strong_iters=6):
    save_dir = Path(save_dir); save_dir.mkdir(parents=True, exist_ok=True)
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        print(f"[WARN] load fail: {img_path}"); return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # 1) YOLO
    box = detect_bouquet_box(model, rgb, target_cls=target_cls, conf_thres=conf)
    if box is None:
        print(f"[INFO] no detection: {img_path}"); return None
    x1, y1, x2, y2 = box
    H, W = rgb.shape[:2]
    x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(W, x2), min(H, y2)
    if x2 <= x1 or y2 <= y1:
        print(f"[WARN] invalid box: {box}"); return None
    roi = rgb[y1:y2, x1:x2]

    # 2) Loose GrabCut (flower + wrapping)
    fg_rgb_loose, fg_mask_loose = grabcut_foreground_rect(
        roi, iters=loose_iters, rect_ratio=loose_rect_ratio
    )

    # 3) Strong GrabCut (flower only) via seeds
    seed = make_flower_seeds(
        roi, fg_mask_loose, s_thr=seed_s, v_thr=seed_v, c_thr=seed_c, erode_px=seed_erode
    )
    mask_flower_gc = run_grabcut_with_mask(roi, seed, iters=strong_iters)  # 강한 GC 결과

    # 3.5) ★ valid 기반 꽃 마스크 (valid_preview와 동일)
    mask_flower_valid = adaptive_flower_mask(
        roi, fg_mask_loose,
        s_percentile=50,  # 꽃다발 내에서 상위 50% 채도
        c_percentile=45,  # 꽃다발 내에서 상위 55% 색차
        v_min=42,
        exclude_green=True
    )

    mask_flower_valid = remove_small(mask_flower_valid, min_area=40)


    # 4) ★ 최종 꽃/포장지 마스크 결합
    mask_flower = ((mask_flower_gc == 1) | (mask_flower_valid == 1)).astype('uint8')
    mask_flower = remove_dark_from_mask(roi, mask_flower, v_min=30, l_min=28)
    mask_wrap = build_wrap_mask(roi, fg_mask_loose, mask_flower, min_area=120)
    # mask_wrap = build_wrap_mask(roi, fg_mask_loose, mask_flower,
    #                          v_min=22, s_max=80, min_area=120)

    flower_rgb = roi * mask_flower[:, :, None]
    wrap_rgb   = roi * mask_wrap[:, :, None]

    # 5) Palettes
# 꽃: 핑크 보호를 위해 hue_balance=True, vivid_top_p=0.6
    pal_flower, frac_flower = extract_palette_lab_ab(
        roi, mask_flower, k=k_flower, sample_stride=2,
        vivid_top_p=0.6, L_percentile=0.85, hue_balance=True,
        reject_dark=True, L_min_keep=42, V_min_keep=38
    )

    pal_wrap, frac_wrap = extract_palette_lab_ab(
        roi, mask_wrap, k=k_wrap, sample_stride=1,
        vivid_top_p=None, L_percentile=0.88, hue_balance=False,
        reject_dark=True, L_min_keep=55, V_min_keep=55   # 포장지는 더 밝게 유지
    )


    # 6) Save visualizations
    stem = Path(img_path).stem
    cv2.imwrite(str(save_dir/f"{stem}_roi.jpg"), cv2.cvtColor(roi, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(save_dir/f"{stem}_fg_loose.jpg"), cv2.cvtColor(fg_rgb_loose, cv2.COLOR_RGB2BGR))

    split_vis = roi.copy()
    split_vis[mask_wrap==1]   = (split_vis[mask_wrap==1]*0.5 + np.array([230,230,230])*0.5).astype(np.uint8)
    split_vis[mask_flower==1] = (split_vis[mask_flower==1]*0.7 + np.array([255, 80,120])*0.3).astype(np.uint8)
    cv2.imwrite(str(save_dir/f"{stem}_split_dualGC_valid.jpg"), cv2.cvtColor(split_vis, cv2.COLOR_RGB2BGR))

    # valid 미리보기(디버그)
    vis_valid = fg_rgb_loose.copy()
    vis_valid[mask_flower_valid==0] = 0
    cv2.imwrite(str(save_dir/f"{stem}_valid_preview.jpg"), cv2.cvtColor(vis_valid, cv2.COLOR_RGB2BGR))

    plot_palette(pal_flower, frac_flower, save_path=str(save_dir/f"{stem}_palette_flower.jpg"),
                 title="Flower Palette (Top-5)")
    plot_palette(pal_wrap, frac_wrap, save_path=str(save_dir/f"{stem}_palette_wrap.jpg"),
                 title="Wrapping Palette (Top-3)")

    # 7) JSON meta
    meta = {
        "image": str(img_path),
        "box_xyxy": [x1, y1, x2, y2],
        "palette": {
            "flower_rgb": np.array(pal_flower).tolist(),
            "flower_hex": [rgb_to_hex(c) for c in pal_flower],
            "flower_fracs": frac_flower,
            "wrap_rgb": np.array(pal_wrap).tolist(),
            "wrap_hex": [rgb_to_hex(c) for c in pal_wrap],
            "wrap_fracs": frac_wrap
        }
    }
    with open(save_dir/f"{stem}_palette.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[OK] {img_path} → flower:{meta['palette']['flower_hex']} / wrap:{meta['palette']['wrap_hex']}")
    return meta

# ------------------------------
# CLI
# ------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="YOLO weights (.pt)")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="single image path")
    group.add_argument("--images_dir", type=str, help="folder of images")
    ap.add_argument("--save_dir", type=str, default="outputs", help="output folder")
    ap.add_argument("--target_cls", type=int, default=None, help="use only this class id (None→largest box)")
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO confidence")

    # Palette sizes
    ap.add_argument("--k_flower", type=int, default=5)
    ap.add_argument("--k_wrap", type=int, default=3)

    # Loose GC
    ap.add_argument("--loose_iters", type=int, default=5)
    ap.add_argument("--loose_rect_ratio", type=float, default=0.08)

    # Seed thresholds for strong GC
    ap.add_argument("--seed_s", type=int, default=60)
    ap.add_argument("--seed_v", type=int, default=45)
    ap.add_argument("--seed_c", type=int, default=30)
    ap.add_argument("--seed_erode", type=int, default=2)
    ap.add_argument("--strong_iters", type=int, default=6)

    args = ap.parse_args()
    model = YOLO(args.weights)

    if args.image:
        process_image(
            args.image, model, args.save_dir,
            target_cls=args.target_cls, conf=args.conf,
            k_flower=args.k_flower, k_wrap=args.k_wrap,
            loose_iters=args.loose_iters, loose_rect_ratio=args.loose_rect_ratio,
            seed_s=args.seed_s, seed_v=args.seed_v, seed_c=args.seed_c, seed_erode=args.seed_erode,
            strong_iters=args.strong_iters
        )
    else:
        paths = []
        for ext in ("*.jpg","*.jpeg","*.png","*.webp"):
            paths += list(Path(args.images_dir).glob(ext))
        paths = sorted(paths)
        metas = []
        for p in paths:
            m = process_image(
                p, model, args.save_dir,
                target_cls=args.target_cls, conf=args.conf,
                k_flower=args.k_flower, k_wrap=args.k_wrap,
                loose_iters=args.loose_iters, loose_rect_ratio=args.loose_rect_ratio,
                seed_s=args.seed_s, seed_v=args.seed_v, seed_c=args.seed_c, seed_erode=args.seed_erode,
                strong_iters=args.strong_iters
            )
            if m: metas.append(m)
        with open(Path(args.save_dir)/"summary.json", "w", encoding="utf-8") as f:
            json.dump(metas, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
