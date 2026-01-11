import cv2
import numpy as np
import pywt
import os

original_video = "video4.mp4"
watermarked_video = "watermarked_video.mp4"
logo_dir = "data/dataset"

alpha = 0.05
threshold = 0.9

cap_org = cv2.VideoCapture(original_video)
cap_wm  = cv2.VideoCapture(watermarked_video)

fps = cap_org.get(cv2.CAP_PROP_FPS)
interval = int(fps * 5)

frame_count = 0

logos = {}
for file in os.listdir(logo_dir):
    path = os.path.join(logo_dir, file)
    logo = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if logo is not None:
        logos[file] = np.float32(logo)

def extract_watermark(original_gray, watermarked_gray, alpha):
    LL0, (LH0, HL0, HH0) = pywt.dwt2(original_gray, 'haar')
    LLw, (LHw, HLw, HHw) = pywt.dwt2(watermarked_gray, 'haar')

    wm_LH = (LHw - LH0) / alpha
    wm_HL = (HLw - HL0) / alpha

    wm = (wm_LH + wm_HL) / 2
    return np.clip(wm, 0, 255)

def normalized_correlation(wm1, wm2):
    wm1 = wm1.flatten()
    wm2 = wm2.flatten()
    return np.sum(wm1 * wm2) / np.sqrt(np.sum(wm1**2) * np.sum(wm2**2))

correlation_scores = {name: [] for name in logos.keys()}

while cap_org.isOpened() and cap_wm.isOpened():
    ret1, frame_org = cap_org.read()
    ret2, frame_wm  = cap_wm.read()

    if not ret1 or not ret2:
        break

    if frame_count % interval == 0:
        gray_org = np.float32(cv2.cvtColor(frame_org, cv2.COLOR_BGR2GRAY))
        gray_wm  = np.float32(cv2.cvtColor(frame_wm,  cv2.COLOR_BGR2GRAY))

        extracted = extract_watermark(gray_org, gray_wm, alpha)

        for name, logo in logos.items():
            resized = cv2.resize(extracted, (logo.shape[1], logo.shape[0]))
            nc = normalized_correlation(resized, logo)
            correlation_scores[name].append(nc)

    frame_count += 1

cap_org.release()
cap_wm.release()

avg_scores = {
    name: sum(scores) / len(scores)
    for name, scores in correlation_scores.items()
}

detected_channel = max(avg_scores, key=avg_scores.get)
best_score = avg_scores[detected_channel]

print("Correlation scores:")
for ch, score in avg_scores.items():
    print(f"{ch}: {score:.4f}")

if best_score > threshold:
    print("\nDetected Channel:", detected_channel)
else:
    print("\nNo channel confidently detected")
