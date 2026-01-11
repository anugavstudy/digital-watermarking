import cv2
import numpy as np
import pywt
import os

video_path = "video4.mp4"
logo_path = "data/dataset/star-plus-in.png"
output_video = "watermarked_video.mp4"

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
interval = int(fps * 5)  # watermark every 5 seconds

width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video, fourcc, fps, (width, height), False)

watermark = cv2.imread(logo_path, cv2.IMREAD_GRAYSCALE)

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Default: unchanged frame
    output_frame = gray

    if frame_count % interval == 0:
        gray_f = np.float32(gray)

        LL, (LH, HL, HH) = pywt.dwt2(gray_f, 'haar')

        wm_resized = cv2.resize(watermark, (LH.shape[1], LH.shape[0]))
        wm_resized = np.float32(wm_resized)

        alpha = 0.05
        LH = LH + alpha * wm_resized
        HL = HL + alpha * wm_resized

        watermarked = pywt.idwt2((LL, (LH, HL, HH)), 'haar')
        output_frame = np.uint8(np.clip(watermarked, 0, 255))

    out.write(output_frame)
    frame_count += 1

cap.release()
out.release()

print("Watermarked video saved with original FPS.")
