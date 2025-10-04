import cv2
import numpy as np

CATEGORIES = ["can", "bottle", "pet", "burnable_plastic", "unknown"]

def classify_frame(frame_bgr):
    # 1) リサイズ＆中央領域を使う（背景の影響を少なく）
    h, w = frame_bgr.shape[:2]
    cx1, cy1, cx2, cy2 = int(w*0.3), int(h*0.3), int(w*0.7), int(h*0.7)
    roi = frame_bgr[cy1:cy2, cx1:cx2]

    # 2) 簡易特徴: 縦横比と輪郭の長細さで「ボトルぽさ」
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bottle_score = 0
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        x,y,wc,hc = cv2.boundingRect(c)
        aspect = hc / (wc+1e-6)
        bottle_score = aspect  # 縦長ほど大

    # 3) 色ヒストグラムで金属感（低彩度＆明るめ）を雑に判定→「缶」
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hch, sch, vch = cv2.split(hsv)
    sat_mean = np.mean(sch)
    val_mean = np.mean(vch)

    # 判定初期化
    category = "unknown"
    confidence = "low"

    # PET: ボトルぽさ＋透明
    if (bottle_score > 1.8) and (sat_mean < 80) and (val_mean > 120):
        category = "pet"
        confidence = "high" if bottle_score > 2.0 else "medium"

    # CAN: 彩度が低く、金属っぽい
    elif (sat_mean < 40) and (val_mean > 120) and (bottle_score < 1.4):
        category = "can"
        confidence = "high" if val_mean > 150 else "medium"

    # BOTTLE: 縦長
    elif bottle_score > 1.6:
        category = "bottle"
        confidence = "high" if bottle_score > 2.0 else "medium"

    # プラスチック（彩度が高い）
    elif sat_mean > 90:
        category = "burnable_plastic"
        confidence = "high" if sat_mean > 130 else "medium"

    return category, confidence
