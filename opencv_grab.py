import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1. 이미지 및 ROI 설정 (YOLO 박스 기준)
image = cv2.imread("images/3318989432187242850_64510565662_1_jpg.rf.46aca6a5d869428638974b4f4d130b5b.jpg")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
h, w, _ = image.shape

# YOLO 형식: class cx cy bw bh (모두 정규화된 비율)
with open("labels/3318989432187242850_64510565662_1_jpg.rf.46aca6a5d869428638974b4f4d130b5b.txt", 'r') as f:
    cls, cx, cy, bw, bh = map(float, f.readline().split())
    x1 = int((cx - bw/2) * w)
    y1 = int((cy - bh/2) * h)
    x2 = int((cx + bw/2) * w)
    y2 = int((cy + bh/2) * h)

roi = image[y1:y2, x1:x2]

# 2. GrabCut으로 꽃다발 추출
mask = np.zeros(roi.shape[:2], np.uint8)
bgdModel = np.zeros((1, 65), np.float64)
fgdModel = np.zeros((1, 65), np.float64)

# 중심 영역을 foreground로 추정
h_roi, w_roi = roi.shape[:2]
rect = (int(w_roi*0.1), int(h_roi*0.1), int(w_roi*0.8), int(h_roi*0.8))

cv2.grabCut(roi, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
grab_mask = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
grabcut_result = roi * grab_mask[:, :, np.newaxis]

# 3. HSV 변환 및 Hue 채널 추출
hsv = cv2.cvtColor(grabcut_result, cv2.COLOR_RGB2HSV)
hue = hsv[:, :, 0]

# 4. 히스토그램 추출 (Hue 기준)
hist = cv2.calcHist([hue], [0], grab_mask, [180], [0, 180])

# # 2. 상위 n개 Hue 인덱스 추출
# n_colors = 3
# top_hues = np.argsort(hist.ravel())[-n_colors:]  # 빈도 높은 순으로 추출

# # 3. HSV → RGB 변환
# def hsv_to_rgb(hue_val):
#     hsv = np.uint8([[[hue_val, 200, 200]]])  # 채도/명도 고정
#     rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0][0]
#     return rgb

# top_colors_rgb = [hsv_to_rgb(h) for h in top_hues[::-1]]  # 빈도 높은 순
pixels = grabcut_result[grab_mask == 1].reshape(-1, 3)
kmeans = KMeans(n_clusters=5, random_state=42).fit(pixels)
colors = np.round(kmeans.cluster_centers_).astype(int)
# 6. 결과 시각화
def plot_colors(colors):
    swatch = np.zeros((50, 300, 3), dtype='uint8')
    step = 300 // len(colors)
    for i, color in enumerate(colors):
        swatch[:, i*step:(i+1)*step, :] = color
    plt.imshow(swatch)
    plt.axis('off')
    plt.title("Dominant Colors")
    plt.show()

plot_colors(colors)
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.imshow(roi)
plt.title("YOLO ROI")

plt.subplot(1, 3, 2)
plt.imshow(grabcut_result)
plt.title("GrabCut Result")

plt.subplot(1, 3, 3)
plt.plot(hist, color='purple')
plt.title("Hue Spectrum")
plt.xlabel("Hue")
plt.ylabel("Frequency")
plt.xlim([0, 180])
plt.tight_layout()
plt.show()  
