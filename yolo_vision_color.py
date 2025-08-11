
import argparse
import os
from pathlib import Path
import json
import cv2
import numpy as np
from ultralytics import YOLO
from google.cloud import vision
import io

# ------------------------------
# Google Vision API 설정
# ------------------------------
# 경고: API 키를 코드에 직접 하드코딩하는 것은 보안상 매우 위험합니다.
# 실제 프로덕션 환경에서는 환경 변수나 다른 안전한 방법을 사용하세요.
# os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = 'path/to/your/credentials.json'
API_KEY = "AIzaSyAHeQ6ISktG4TsxGyO_knZfL_biArIQWWA"

# Vision API 클라이언트 초기화 (API 키 사용)
# 참고: 실제로는 서비스 계정 키 파일을 사용하는 것이 더 일반적이고 안전합니다.
# 이 예제에서는 제공된 키를 직접 사용하기 위해 client_options를 구성합니다.
client_options = {"api_key": API_KEY}
vision_client = vision.ImageAnnotatorClient(client_options=client_options)


def rgb_to_hex(c):
    return f"#{int(c[0]):02x}{int(c[1]):02x}{int(c[2]):02x}"

def plot_palette(colors_rgb, fracs=None, save_path=None, title="Dominant Colors"):
    K = len(colors_rgb)
    if K == 0:
        return
    W = 400
    swatch = np.zeros((60, W, 3), dtype=np.uint8)
    if fracs is None or len(fracs) != K:
        step = W // K
        for i, c in enumerate(colors_rgb):
            swatch[:, i*step:(i+1)*step, :] = c
    else:
        x0 = 0
        for c, p in zip(colors_rgb, fracs):
            w = int(W * float(p))
            swatch[:, x0:x0+w, :] = c
            x0 += w
        swatch[:, x0:, :] = colors_rgb[-1]

    import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 2))
    plt.imshow(swatch)
    plt.axis("off")
    plt.title(title)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
    else:
        plt.show()


def analyze_bouquet_with_vision_api(roi_rgb):
    """
    Google Vision API를 사용하여 ROI에서 꽃과 포장지의 색상을 추출합니다.
    1. Object Localization으로 꽃과 다른 객체(포장지)를 찾습니다.
    2. 각 객체 영역을 잘라내어 Image Properties로 주요 색상을 추출합니다.
    """
    h, w = roi_rgb.shape[:2]

    # OpenCV 이미지를 Vision API가 요구하는 형식(bytes)으로 변환
    success, encoded_image = cv2.imencode('.jpg', cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR))
    if not success:
        return None
    content = encoded_image.tobytes()
    image = vision.Image(content=content)

    # 1. 객체 감지 (꽃, 포장지 등)
    try:
        response = vision_client.object_localization(image=image)
        objects = response.localized_object_annotations
    except Exception as e:
        print(f"[ERROR] Vision API (object_localization) 호출 실패: {e}")
        return None

    if response.error.message:
        print(f"[ERROR] Vision API Error: {response.error.message}")
        return None

    flower_polys = []
    packaging_polys = []

    for obj in objects:
        # 점수를 기준으로 필터링 (예: 0.5 이상)
        if obj.score < 0.5:
            continue
            
        poly = [(v.x * w, v.y * h) for v in obj.bounding_poly.normalized_vertices]
        if 'flower' in obj.name.lower():
            flower_polys.append(np.array(poly, dtype=np.int32))
        else:
            packaging_polys.append(np.array(poly, dtype=np.int32))

    # 2. 각 영역의 주요 색상 추출
    flower_colors = get_dominant_colors_for_polys(roi_rgb, flower_polys)
    packaging_colors = get_dominant_colors_for_polys(roi_rgb, packaging_polys)
    
    return {
        "flower_colors": flower_colors,
        "packaging_colors": packaging_colors,
        "flower_polys": [p.tolist() for p in flower_polys],
        "packaging_polys": [p.tolist() for p in packaging_polys]
    }

def get_dominant_colors_for_polys(image_rgb, polys):
    """
    주어진 폴리곤 영역들에서 주요 색상을 추출합니다.
    """
    if not polys:
        return {"rgb": [], "hex": [], "proportions": []}

    # 모든 폴리곤을 포함하는 마스크 생성
    mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, polys, 255)

    # 마스크를 적용하여 해당 영역만 있는 이미지 생성
    masked_image_rgb = cv2.bitwise_and(image_rgb, image_rgb, mask=mask)
    
    # 흰색/검은색 배경을 투명하게 처리 (선택 사항, 결과 개선에 도움)
    # masked_image_rgba = cv2.cvtColor(masked_image_rgb, cv2.COLOR_RGB2RGBA)
    # masked_image_rgba[mask == 0] = [0, 0, 0, 0]

    # Vision API로 색상 추출
    success, encoded_image = cv2.imencode('.png', cv2.cvtColor(masked_image_rgb, cv2.COLOR_RGB2BGR))
    if not success:
        return {"rgb": [], "hex": [], "proportions": []}
    
    content = encoded_image.tobytes()
    image = vision.Image(content=content)

    try:
        response = vision_client.image_properties(image=image)
        props = response.image_properties_annotation
    except Exception as e:
        print(f"[ERROR] Vision API (image_properties) 호출 실패: {e}")
        return {"rgb": [], "hex": [], "proportions": []}

    if response.error.message:
        print(f"[ERROR] Vision API Error: {response.error.message}")
        return {"rgb": [], "hex": [], "proportions": []}

    colors = sorted(props.dominant_colors.colors, key=lambda c: c.pixel_fraction, reverse=True)
    
    rgbs = [[int(c.color.red), int(c.color.green), int(c.color.blue)] for c in colors]
    hexs = [rgb_to_hex(rgb) for rgb in rgbs]
    fracs = [c.pixel_fraction for c in colors]

    return {"rgb": rgbs, "hex": hexs, "proportions": fracs}


def detect_bouquet_box(model, image_rgb, target_cls=None, conf_thres=0.25):
    results = model.predict(image_rgb, verbose=False, conf=conf_thres)
    if len(results) == 0 or results[0].boxes is None or len(results[0].boxes) == 0:
        return None

    boxes = results[0].boxes
    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    cls = boxes.cls.cpu().numpy().astype(int)

    inds = np.arange(len(xyxy))
    if target_cls is not None:
        inds = inds[cls == int(target_cls)]
        if len(inds) == 0: return None

    areas = [(x2-x1) * (y2-y1) for x1, y1, x2, y2 in xyxy[inds]]
    best_i = inds[int(np.argmax(areas))]
    return tuple(xyxy[best_i].tolist())


def process_image(img_path, model, save_dir, target_cls=None, k=5, conf=0.25):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    bgr = cv2.imread(str(img_path))
    if bgr is None:
        print(f"[WARN] 이미지 로드 실패: {img_path}")
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # 1) YOLO로 꽃다발 박스 감지
    box = detect_bouquet_box(model, rgb, target_cls=target_cls, conf_thres=conf)
    if box is None:
        print(f"[INFO] 바운딩 박스 없음: {img_path}")
        return None
    x1, y1, x2, y2 = box
    roi = rgb[max(y1,0):max(y2,0), max(x1,0):max(x2,0)]
    
    if roi.size == 0:
        print(f"[WARN] ROI가 비어있음: {img_path}")
        return None

    # 2) Vision API로 색상 분석
    vision_results = analyze_bouquet_with_vision_api(roi)
    if vision_results is None:
        print(f"[WARN] Vision API 분석 실패: {img_path}")
        return None

    # 3) 결과 저장 및 시각화
    stem = Path(img_path).stem
    
    # 감지 박스 및 객체 폴리곤 시각화
    vis_img = roi.copy()
    cv2.polylines(vis_img, vision_results['flower_polys'], isClosed=True, color=(255, 0, 0), thickness=2) # 파란색: 꽃
    cv2.polylines(vis_img, vision_results['packaging_polys'], isClosed=True, color=(0, 255, 0), thickness=2) # 초록색: 포장
    
    cv2.imwrite(str(save_dir / f"{stem}_roi_vision.jpg"), cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))

    # 색상 팔레트 시각화
    plot_palette(
        vision_results["flower_colors"]["rgb"],
        vision_results["flower_colors"]["proportions"],
        save_path=str(save_dir / f"{stem}_palette_flowers.jpg"),
        title="Flower Colors"
    )
    plot_palette(
        vision_results["packaging_colors"]["rgb"],
        vision_results["packaging_colors"]["proportions"],
        save_path=str(save_dir / f"{stem}_palette_packaging.jpg"),
        title="Packaging Colors"
    )

    # 4) 메타데이터 JSON으로 저장
    meta = {
        "image": str(img_path),
        "yolo_box_xyxy": [x1, y1, x2, y2],
        "flower_colors": vision_results["flower_colors"],
        "packaging_colors": vision_results["packaging_colors"],
    }
    with open(save_dir / f"{stem}_vision_colors.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[OK] {img_path} → 꽃 색상: {vision_results['flower_colors']['hex']}")
    print(f"                 → 포장 색상: {vision_results['packaging_colors']['hex']}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="YOLO 가중치(.pt)")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="단일 이미지 경로")
    group.add_argument("--images_dir", type=str, help="이미지 폴더")
    ap.add_argument("--save_dir", type=str, default="outputs_vision", help="결과 저장 폴더")
    ap.add_argument("--target_cls", type=int, default=None, help="특정 클래스 ID만 사용 (None이면 가장 큰 박스)")
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    args = ap.parse_args()

    model = YOLO(args.weights)

    if args.image:
        process_image(args.image, model, args.save_dir, target_cls=args.target_cls, conf=args.conf)
    else:
        img_paths = sorted(list(Path(args.images_dir).glob("*.[jp][pn]g")) + list(Path(args.images_dir).glob("*.webp")))
        all_meta = []
        for p in img_paths:
            meta = process_image(p, model, args.save_dir, target_cls=args.target_cls, conf=args.conf)
            if meta:
                all_meta.append(meta)
        
        with open(Path(args.save_dir) / "summary_vision.json", "w", encoding="utf-8") as f:
            json.dump(all_meta, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
