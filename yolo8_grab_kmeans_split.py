import argparse
from pathlib import Path
import json
import cv2
import numpy as np
from ultralytics import YOLO
from sklearn.cluster import MiniBatchKMeans
import matplotlib.pyplot as plt

# =========================
# 공용 유틸
# =========================
def rgb_to_hex(c): return f"#{int(c[0]):02x}{int(c[1]):02x}{int(c[2]):02x}"

def plot_palette(colors_rgb, fracs=None, save_path=None, title="Palette"):
    K = len(colors_rgb); W = 420
    swatch = np.zeros((60, W, 3), np.uint8)
    if not K: 
        plt.figure(); plt.title(title); plt.imshow(swatch); plt.axis("off")
        if save_path: plt.savefig(save_path, bbox_inches="tight", dpi=150); plt.close(); return
        plt.show(); return
    if fracs is None: fracs = [1.0/K]*K
    x = 0
    for c, p in zip(colors_rgb, fracs):
        w = max(1, int(W * p))
        swatch[:, x:x+w, :] = c; x += w
    plt.figure(figsize=(5.2, 2)); plt.imshow(swatch); plt.axis("off"); plt.title(title)
    if save_path: plt.savefig(save_path, bbox_inches="tight", dpi=150); plt.close()
    else: plt.show()

# =========================
# 1) YOLO 감지
# =========================
def detect_bouquet_box(model, image_rgb, target_cls=None, conf_thres=0.25):
    rs = model.predict(image_rgb, verbose=False, conf=conf_thres)
    if not rs or rs[0].boxes is None or len(rs[0].boxes)==0: return None
    boxes = rs[0].boxes
    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    cls  = boxes.cls.cpu().numpy().astype(int)
    idxs = np.arange(len(xyxy)) if target_cls is None else np.where(cls==int(target_cls))[0]
    if len(idxs)==0: return None
    # 가장 큰 박스
    areas = [(xyxy[i][2]-xyxy[i][0])*(xyxy[i][3]-xyxy[i][1]) for i in idxs]
    i = idxs[int(np.argmax(areas))]
    return tuple(xyxy[i].tolist())

# =========================
# 2) GrabCut (완화형)
# =========================
def grabcut_foreground(roi_rgb, iters=5, rect_ratio=0.08):
    h,w = roi_rgb.shape[:2]
    mask = np.zeros((h,w), np.uint8)
    bgd, fgd = np.zeros((1,65), np.float64), np.zeros((1,65), np.float64)
    rect = (int(w*rect_ratio), int(h*rect_ratio), int(w*(1-2*rect_ratio)), int(h*(1-2*rect_ratio)))
    cv2.grabCut(roi_rgb, mask, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    fg_mask = np.where((mask==2)|(mask==0), 0, 1).astype('uint8')
    return roi_rgb*fg_mask[:,:,None], fg_mask

# =========================
# 3) 전경 내부를 (꽃/포장지)로 분리
#    - LAB Chroma(C*) 기준
# =========================

def largest_component(mask):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:  # nothing
        return mask, np.zeros_like(mask)
    # 0은 배경, 1..num-1은 성분
    areas = stats[1:, cv2.CC_STAT_AREA]
    biggest = 1 + np.argmax(areas)
    wrap = (labels == biggest).astype("uint8")
    others = ((labels != 0) & (labels != biggest)).astype("uint8")
    return wrap, others

def texture_rescue(rgb, candidate_mask, v_mask, ksize=3, tau=8.0):
    """텍스처(라플라시안 분산)로 꽃 구제. v_mask는 고명도 보정(검은 배경 제외)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=ksize)
    # 지역 분산 근사: |Lap|의 로컬 평균
    mag = cv2.GaussianBlur(np.abs(lap), (0,0), 1.0)
    # 임계 이상 + 밝은 픽셀만 구제
    rescued = ((mag >= tau) & (candidate_mask==1) & (v_mask==1)).astype("uint8")
    return rescued

def split_flower_vs_wrap(fg_rgb, fg_mask, c_split=26, v_black=18, tex_tau=6.0):
    hsv = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2HSV)
    V = hsv[:,:,2]
    lab = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2LAB).astype(np.int16)
    a = lab[:,:,1]-128; b = lab[:,:,2]-128
    C = np.sqrt(a*a + b*b)

    valid = ((fg_mask==1) & (V>=v_black)).astype("uint8")
    lowC  = ((C < c_split) & (valid==1)).astype("uint8")   # 저크로마(하양/베이지/회색)
    highC = ((C >= c_split) & (valid==1)).astype("uint8")  # 고크로마(꽃색, 잎 등)

    # 1) 저크로마에서 '가장 큰' 연결성분만 포장지로
    wrap_largest, wrap_others = largest_component(lowC)

    # 2) 나머지 저크로마 중 텍스처가 있는 픽셀은 꽃으로 구제
    v_mask = (V >= max(v_black, 40)).astype("uint8")       # 너무 어두운 건 제외
    rescued = texture_rescue(fg_rgb, wrap_others, v_mask, tau=tex_tau)

    mask_wrap   = wrap_largest                                 # 종이
    mask_flower = ((highC==1) | (rescued==1)).astype("uint8")  # 꽃(고채도 + 구제된 저채도)

    return mask_flower, mask_wrap


# =========================
# 4) LAB K-Means 팔레트 추출
# =========================
def extract_palette_lab_kmeans(rgb_img, mask, k=5, sample_stride=2, random_state=42):
    if mask.sum()==0: return [], []
    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)
    ys, xs = np.where(mask==1)
    # 다운샘플
    idx = np.arange(len(ys))[::max(1, sample_stride)]
    ys, xs = ys[idx], xs[idx]
    samples = lab[ys, xs].reshape(-1,3).astype(np.float32)
    if len(samples) < k: k = max(1, min(k, len(samples)))
    km = MiniBatchKMeans(n_clusters=k, random_state=random_state)
    labels = km.fit_predict(samples)
    centers_lab = km.cluster_centers_.astype(np.uint8)
    counts = np.bincount(labels, minlength=k).astype(float)
    order = np.argsort(-counts)
    centers_lab = centers_lab[order]; fracs = (counts[order]/counts.sum())
    centers_rgb = cv2.cvtColor(centers_lab[np.newaxis,:,:], cv2.COLOR_LAB2RGB)[0]
    return centers_rgb.astype(np.uint8), fracs.tolist()

# =========================
# 5) 메인 파이프라인
# =========================
def process_image(img_path, model, save_dir, target_cls=None, conf=0.25,
                  k_flower=5, k_wrap=3, c_split=28, v_black=18):
    save_dir = Path(save_dir); save_dir.mkdir(parents=True, exist_ok=True)
    bgr = cv2.imread(str(img_path))
    if bgr is None: print(f"[WARN] load fail: {img_path}"); return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # YOLO
    box = detect_bouquet_box(model, rgb, target_cls=target_cls, conf_thres=conf)
    if box is None: print(f"[INFO] no box: {img_path}"); return None
    x1,y1,x2,y2 = box
    H,W = rgb.shape[:2]
    x1,y1 = max(0,x1), max(0,y1); x2,y2 = min(W,x2), min(H,y2)
    roi = rgb[y1:y2, x1:x2]

    # GrabCut
    fg_rgb, fg_mask = grabcut_foreground(roi)

    # split: flower vs wrap
    mask_flower, mask_wrap = split_flower_vs_wrap(fg_rgb, fg_mask, c_split=c_split, v_black=v_black)

    # palettes
    pal_flower, frac_flower = extract_palette_lab_kmeans(fg_rgb, mask_flower, k=k_flower, sample_stride=2)
    pal_wrap,   frac_wrap   = extract_palette_lab_kmeans(fg_rgb, mask_wrap,   k=k_wrap,   sample_stride=1)

    # save images
    stem = Path(img_path).stem
    cv2.imwrite(str(save_dir/f"{stem}_roi.jpg"), cv2.cvtColor(roi, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(save_dir/f"{stem}_fg.jpg"), cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2BGR))
    # 시각적 확인용 마스크 오버레이
    vis = fg_rgb.copy()
    vis[mask_wrap==1]  = (vis[mask_wrap==1]  * 0.4 + np.array([230,230,230])*0.6).astype(np.uint8)
    vis[mask_flower==1]= (vis[mask_flower==1]* 0.7 + np.array([255, 80,120])*0.3).astype(np.uint8)
    cv2.imwrite(str(save_dir/f"{stem}_split_vis.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    # palette plots
    plot_palette(pal_flower, frac_flower, save_path=str(save_dir/f"{stem}_palette_flower.jpg"),
                 title="Flower Palette (Top-5)")
    plot_palette(pal_wrap, frac_wrap, save_path=str(save_dir/f"{stem}_palette_wrap.jpg"),
                 title="Wrapping Palette (Top-3)")

    meta = {
        "image": str(img_path),
        "box_xyxy": [int(x1),int(y1),int(x2),int(y2)],
        "palette": {
            "flower_rgb": np.array(pal_flower).tolist(),
            "flower_hex": [rgb_to_hex(c) for c in pal_flower],
            "flower_fracs": frac_flower,
            "wrap_rgb":   np.array(pal_wrap).tolist(),
            "wrap_hex":   [rgb_to_hex(c) for c in pal_wrap],
            "wrap_fracs": frac_wrap
        }
    }
    with open(save_dir/f"{stem}_palette.json","w",encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[OK] {img_path} → flower:{meta['palette']['flower_hex']} / wrap:{meta['palette']['wrap_hex']}")
    return meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="YOLO weights(.pt)")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str)
    group.add_argument("--images_dir", type=str)
    ap.add_argument("--save_dir", type=str, default="outputs")
    ap.add_argument("--target_cls", type=int, default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--k_flower", type=int, default=5)
    ap.add_argument("--k_wrap", type=int, default=3)
    ap.add_argument("--c_split", type=int, default=28, help="LAB Chroma split (꽃/포장지 경계)")
    ap.add_argument("--v_black", type=int, default=18, help="검정 배경 컷 V 기준(HSV)")
    args = ap.parse_args()

    model = YOLO(args.weights)

    if args.image:
        process_image(args.image, model, args.save_dir,
                      target_cls=args.target_cls, conf=args.conf,
                      k_flower=args.k_flower, k_wrap=args.k_wrap,
                      c_split=args.c_split, v_black=args.v_black)
    else:
        paths = []
        for ext in ("*.jpg","*.jpeg","*.png","*.webp"):
            paths += list(Path(args.images_dir).glob(ext))
        paths = sorted(paths)
        out = []
        for p in paths:
            m = process_image(p, model, args.save_dir,
                              target_cls=args.target_cls, conf=args.conf,
                              k_flower=args.k_flower, k_wrap=args.k_wrap,
                              c_split=args.c_split, v_black=args.v_black)
            if m: out.append(m)
        with open(Path(args.save_dir)/"summary.json","w",encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
