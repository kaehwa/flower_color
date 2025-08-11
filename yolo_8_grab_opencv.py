import argparse
import os
from pathlib import Path
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MiniBatchKMeans  # 속도↑, 메모리↓
from ultralytics import YOLO


# ------------------------------
# 유틸: 시각화용 팔레트 이미지 그리기
# ------------------------------
def plot_palette(colors_rgb, fracs=None, save_path=None, title="Dominant Colors"):
    # colors_rgb: (K,3) int, 0~255
    K = len(colors_rgb)
    W = 400
    swatch = np.zeros((60, W, 3), dtype=np.uint8)
    if fracs is None:
        step = W // K
        for i, c in enumerate(colors_rgb):
            swatch[:, i*step:(i+1)*step, :] = c
    else:
        # 비율 기반 가변 폭
        x0 = 0
        for c, p in zip(colors_rgb, fracs):
            w = int(W * float(p))
            swatch[:, x0:x0+w, :] = c
            x0 += w
        swatch[:, x0:, :] = colors_rgb[-1]  # rounding 보정

    plt.figure(figsize=(5, 2))
    plt.imshow(swatch)
    plt.axis("off")
    plt.title(title)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
    else:
        plt.show()


def rgb_to_hex(c):
    return f"#{int(c[0]):02x}{int(c[1]):02x}{int(c[2]):02x}"

def clean_mask(fg_mask, ksize=5, iters=1):
    kernel = np.ones((ksize, ksize), np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=iters)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=iters)
    return fg_mask

# ------------------------------
# GrabCut: ROI에서 전경(꽃다발)만 분리
# ------------------------------
def keep_largest_component(mask):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1: 
        return mask
    biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == biggest).astype("uint8")

def grabcut_foreground(roi_rgb, iters=5, rect_ratio=0.08):
    h, w = roi_rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    rect = (int(w*rect_ratio), int(h*rect_ratio),
            int(w*(1-2*rect_ratio)), int(h*(1-2*rect_ratio)))
    cv2.grabCut(roi_rgb, mask, rect, bgdModel, fgdModel, iters, cv2.GC_INIT_WITH_RECT)
    fg_mask = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
    # 과도한 모폴로지는 생략/최소화
    return roi_rgb * fg_mask[:, :, None], fg_mask

# def filter_pixels_by_hsv(fg_rgb, fg_mask, s_min=45, v_min=50, v_percentile=10):
#     hsv = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2HSV)
#     S, V = hsv[:, :, 1], hsv[:, :, 2]
#     v_cut = np.percentile(V[fg_mask == 1], v_percentile) if np.any(fg_mask == 1) else 0
#     valid = (fg_mask == 1) & (S >= s_min) & (V >= max(v_min, v_cut))
#     return valid

# def apply_lab_chroma_gate(fg_rgb, valid_mask, c_min=22):
#     lab = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2LAB).astype(np.int16)
#     a = lab[:, :, 1] - 128
#     b = lab[:, :, 2] - 128
#     C = np.sqrt(a*a + b*b)         # chroma
#     return valid_mask & (C >= c_min)

# ------------------------------
# opencv 팔레트 추출 (RGB)
# ------------------------------
import cv2, numpy as np

def build_hs_hist(fg_rgb, fg_mask, h_bins=180, s_bins=64, v_black=18):
    """검은 배경만 컷(V<v_black). 저채도/화이트는 포함(포장지 고려)."""
    hsv = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]

    valid = (fg_mask == 1) & (V >= v_black)   # 딱 '아주 어두운' 픽셀만 제외
    if not np.any(valid):
        return None, None, None, None

    # 히스토그램
    hist = cv2.calcHist(
        images=[H[valid], S[valid]],
        channels=[0, 0],  # 트릭: H와 S를 따로 넣으면 안 됨 → 아래 방식 추천
        mask=None, histSize=[h_bins, s_bins],
        ranges=[0, 180, 0, 256]
    )
    # 위 방식이 헷갈린다면 명시적으로 2D로:
    hs = np.stack([H[valid], S[valid]], axis=1).astype(np.int32)
    hist = np.zeros((h_bins, s_bins), np.float32)
    for h, s in hs:
        h_idx = np.clip(h, 0, h_bins-1)
        s_idx = np.clip(int(s * s_bins / 256), 0, s_bins-1)
        hist[h_idx, s_idx] += 1.0

    # 살짝 스무딩
    hist = cv2.GaussianBlur(hist, (0,0), 1.2)
    return hist, H, S, valid

def nms_peaks_2d(hist, topk=5, nms_ksize=9, min_count_ratio=0.01):
    """히스토그램에서 상위 K 피크를 NMS로 추출."""
    H, W = hist.shape
    thr = hist.max() * float(min_count_ratio)
    peaks = []
    used = np.zeros_like(hist, dtype=np.uint8)

    for _ in range(topk * 3):  # 여유롭게 찾아 보고 중복은 NMS로 제거
        idx = np.unravel_index(np.argmax(hist), hist.shape)
        val = hist[idx]
        if val < thr: break
        peaks.append((idx[0], idx[1], float(val)))
        # NMS: 주변 제거
        y, x = idx
        y0, y1 = max(0, y - nms_ksize//2), min(H, y + nms_ksize//2 + 1)
        x0, x1 = max(0, x - nms_ksize//2), min(W, x + nms_ksize//2 + 1)
        hist[y0:y1, x0:x1] = 0

        if len(peaks) >= topk: break

    return peaks

def peaks_to_palette(fg_rgb, fg_mask, H, S, valid_mask, peaks,
                     h_bins=180, s_bins=64, h_win=3, s_win=2):
    """
    각 피크 주변(윈도우) 실제 픽셀의 평균 HSV→RGB로 대표색 계산.
    비율은 픽셀 수로 계산.
    """
    hsv = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2HSV)
    V = hsv[:,:,2]
    Hmap, Smap = H, S

    H_total = 0
    colors, fracs = [], []
    counts_all = 0

    for (h_idx, s_idx, _) in peaks:
        # 피크 주변의 bin 범위
        h_lo, h_hi = max(0, h_idx - h_win), min(h_bins-1, h_idx + h_win)
        s_lo, s_hi = max(0, s_idx - s_win), min(s_bins-1, s_idx + s_win)

        # 해당 범위에 해당하는 실제 픽셀 마스크 만들기
        s_lo_val = int(s_lo * 256 / s_bins); s_hi_val = int((s_hi+1) * 256 / s_bins) - 1
        # hue는 원형(0~179)이라 wrap 고려. 여기선 근사로 범위 체크.
        cond_h = (Hmap >= h_lo) & (Hmap <= h_hi)
        cond_s = (Smap >= s_lo_val) & (Smap <= s_hi_val)

        pick = valid_mask & cond_h & cond_s
        if not np.any(pick): 
            continue

        # 평균 HSV → RGB
        h_mean = np.mean(Hmap[pick])
        s_mean = np.mean(Smap[pick])
        v_mean = np.mean(V[pick])
        hsv_mean = np.uint8([[[int(h_mean), int(s_mean), int(v_mean)]]])
        rgb = cv2.cvtColor(hsv_mean, cv2.COLOR_HSV2RGB)[0,0]

        colors.append(rgb)
        cnt = int(np.count_nonzero(pick))
        fracs.append(cnt)
        counts_all += cnt

    if counts_all == 0:
        return [], []

    fracs = [c / counts_all for c in fracs]

    # 빈도순으로 정렬
    order = np.argsort(fracs)[::-1]
    colors = [colors[i] for i in order]
    fracs  = [fracs[i]  for i in order]
    return np.array(colors, dtype=np.uint8), fracs

def extract_palette_hs2d(fg_rgb, fg_mask, k=5, h_bins=180, s_bins=64,
                         v_black=18, nms_ksize=9, min_count_ratio=0.01,
                         h_win=3, s_win=2):
    hist, H, S, valid = build_hs_hist(fg_rgb, fg_mask, h_bins, s_bins, v_black)
    if hist is None: 
        return np.empty((0,3), np.uint8), []

    peaks = nms_peaks_2d(hist.copy(), topk=k, nms_ksize=nms_ksize,
                         min_count_ratio=min_count_ratio)
    colors, fracs = peaks_to_palette(fg_rgb, fg_mask, H, S, valid, peaks,
                                     h_bins=h_bins, s_bins=s_bins,
                                     h_win=h_win, s_win=s_win)
    return colors, fracs

# ------------------------------
# Hue 히스토그램 (선택)
# ------------------------------
# def hue_histogram(fg_rgb, fg_mask):
#     if fg_rgb.sum() == 0:
#         return None
#     hsv = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2HSV)
#     hue = hsv[:, :, 0]
#     hist = cv2.calcHist([hue], [0], fg_mask, [180], [0, 180])
#     return hist


# ------------------------------
# YOLO 감지 → 가장 큰 박스 선택(또는 특정 클래스)
# ------------------------------
def detect_bouquet_box(model, image_rgb, target_cls=None, conf_thres=0.25):
    """
    target_cls: int or None. None이면 가장 큰 박스 사용.
    반환: (x1,y1,x2,y2) int or None
    """
    results = model.predict(image_rgb, verbose=False, conf=conf_thres)
    if len(results) == 0 or results[0].boxes is None or len(results[0].boxes) == 0:
        return None

    boxes = results[0].boxes
    xyxy = boxes.xyxy.cpu().numpy().astype(int)   # (N,4)
    cls = boxes.cls.cpu().numpy().astype(int)     # (N,)
    conf = boxes.conf.cpu().numpy()               # (N,)

    inds = np.arange(len(xyxy))
    if target_cls is not None:
        inds = inds[cls == int(target_cls)]
        if len(inds) == 0:
            return None

    # 가장 큰 영역 (w*h) 선택
    areas = []
    for i in inds:
        x1, y1, x2, y2 = xyxy[i]
        areas.append((x2-x1) * (y2-y1))
    best_i = inds[int(np.argmax(areas))]
    return tuple(xyxy[best_i].tolist())


# ------------------------------
# 단일 이미지 처리
# ------------------------------
def process_image(img_path, model, save_dir, target_cls=None, k=5, conf=0.25):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    bgr = cv2.imread(str(img_path))
    if bgr is None:
        print(f"[WARN] 이미지 로드 실패: {img_path}")
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # 1) YOLO 감지 → 박스
    box = detect_bouquet_box(model, rgb, target_cls=target_cls, conf_thres=conf)
    if box is None:
        print(f"[INFO] 바운딩 박스 없음: {img_path}")
        return None
    x1, y1, x2, y2 = box
    roi = rgb[max(y1,0):max(y2,0), max(x1,0):max(x2,0)]

    # 2) GrabCut
    fg_rgb, fg_mask = grabcut_foreground(roi)

    # 3) 팔레트(KMeans)
    centers, fracs = extract_palette_hs2d(
        fg_rgb, fg_mask, k=k,
        h_bins=180, s_bins=64,
        v_black=18,          # 검은 배경만 컷
        nms_ksize=9,         # 피크 간격
        min_count_ratio=0.01 # 너무 작은 피크 무시
    )

    centers = np.array(centers, dtype=np.uint8)
    hex_colors = [rgb_to_hex(c) for c in centers]

    # 4) (선택) Hue 히스토그램
    # hist = hue_histogram(fg_rgb, fg_mask)

    # 5) 저장물
    stem = Path(img_path).stem
    # 시각화 저장
    roi_out = save_dir / f"{stem}_roi.jpg"
    fg_out = save_dir / f"{stem}_grabcut.jpg"
    pal_out = save_dir / f"{stem}_palette.jpg"
    det_out = save_dir / f"{stem}_det.jpg"

    # 감지 박스 그려 저장
    det_vis = rgb.copy()
    cv2.rectangle(det_vis, (x1, y1), (x2, y2), (0,255,0), 2)
    cv2.imwrite(str(det_out), cv2.cvtColor(det_vis, cv2.COLOR_RGB2BGR))

    cv2.imwrite(str(roi_out), cv2.cvtColor(roi, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(fg_out), cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2BGR))
    plot_palette(centers, fracs, save_path=str(pal_out), title="Dominant Colors (proportions)")

    # 히스토그램 이미지 저장(옵션)
    # if hist is not None:
    #     plt.figure(figsize=(5,3))
    #     plt.plot(hist, color='purple')
    #     plt.title("Hue Spectrum")
    #     plt.xlim([0,180])
    #     plt.tight_layout()
    #     plt.savefig(save_dir / f"{stem}_hue_hist.jpg", dpi=150)
    #     plt.close()

    # 6) 메타 저장(JSON)
    meta = {
        "image": str(img_path),
        "box_xyxy": [x1, y1, x2, y2],
        "palette_rgb": centers.tolist(),
        "palette_hex": hex_colors,
        "proportions": fracs,
    }
    with open(save_dir / f"{stem}_palette.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[OK] {img_path} → 팔레트: {hex_colors}")

    # 1) valid 픽셀 가시화
    # valid = filter_pixels_by_hsv(fg_rgb, fg_mask, 60, 55, 10)
    # valid = apply_lab_chroma_gate(fg_rgb, valid, 25)
    # vis = fg_rgb.copy()
    # vis[~valid] = 0
    # cv2.imwrite(str(save_dir / f"{stem}_valid_preview.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    # # 2) valid 비율 출력
    # print("valid ratio:", float(valid.sum()) / float(fg_mask.sum()+1e-6))

    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="YOLO 가중치(.pt)")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="단일 이미지 경로")
    group.add_argument("--images_dir", type=str, help="이미지 폴더")
    ap.add_argument("--save_dir", type=str, default="outputs", help="결과 저장 폴더")
    ap.add_argument("--target_cls", type=int, default=None, help="특정 클래스 ID만 사용 (None이면 가장 큰 박스)")
    ap.add_argument("--k", type=int, default=5, help="대표 색상 개수")
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    args = ap.parse_args()

    model = YOLO(args.weights)

    if args.image:
        process_image(args.image, model, args.save_dir, target_cls=args.target_cls, k=args.k, conf=args.conf)
    else:
        img_paths = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            img_paths += list(Path(args.images_dir).glob(ext))
        img_paths = sorted(img_paths)
        all_meta = []
        for p in img_paths:
            meta = process_image(p, model, args.save_dir, target_cls=args.target_cls, k=args.k, conf=args.conf)
            if meta:
                all_meta.append(meta)
        # 전체 요약 저장
        with open(Path(args.save_dir) / "summary.json", "w", encoding="utf-8") as f:
            json.dump(all_meta, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()