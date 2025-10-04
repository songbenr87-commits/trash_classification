import json
import time
import subprocess
import threading
from pathlib import Path

import cv2
from picamera2 import Picamera2
from classifiers.simple_rules import classify_frame

CONFIG_PATH = Path(__file__).with_name("config.json")
ASSET_WAV = Path(__file__).with_name("boo_power.wav")  # 迫力ブー音ファイル

# グローバルフラグ
alert_active = False

def play_alert():
    """ブー音→メッセージを再生し、その間フラグON"""
    global alert_active
    alert_active = True
    try:
        # 1) WAVファイルを再生
        subprocess.run(
            ["aplay", str(ASSET_WAV)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        # 2) 続けて英語メッセージ
        subprocess.run(
            ["espeak-ng", "-s", "170", "This is the wrong bin"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
    except Exception:
        pass
    finally:
        alert_active = False  # 再生が終わったらフラグOFF

def main():
    global alert_active

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    accepted = set(config.get("accepted_categories", []))
    bin_name = config.get("bin_name", "bin")

    picam2 = Picamera2()
    cam_config = picam2.create_preview_configuration(main={"size": (1280, 720)})
    picam2.configure(cam_config)
    picam2.start()
    time.sleep(0.5)

    last_alert_t = 0

    while True:
        frame = picam2.capture_array()
        cat, conf = classify_frame(frame)

        allowed = (cat in accepted) and (cat != "unknown")

        overlay = frame.copy()
        h, w = frame.shape[:2]
        label = f"Pred: {cat} | Accepts: {','.join(accepted)} | {bin_name}"

        # 枠線の色決定
        if alert_active:
            color = (0, 0, 255)   # 警告中は常に赤固定
        elif cat == "unknown":
            color = (0, 255, 255) # 黄
        elif allowed:
            color = (0, 200, 0)   # 緑
        elif conf == "low":
            color = (0, 0, 255)   # 赤
        else:
            color = (0, 165, 255) # オレンジ

        cv2.rectangle(overlay, (20, 20), (w-20, h-20), color, 4)
        cv2.putText(overlay, label, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
        cv2.putText(overlay, f"Possibility: {conf}", (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)

        # 🚨 NGかつ low で5秒経過したらアラート開始
        if (not allowed) and (conf == "low"):
            now = time.time()
            if now - last_alert_t > 5 and not alert_active:
                threading.Thread(target=play_alert, daemon=True).start()
                last_alert_t = now

        # フラグがONの間は警告UIを常に表示
        if alert_active:
            # 警告文
            cv2.putText(overlay, "WRONG BIN! (Low confidence)",
                        (30, h-40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3, cv2.LINE_AA)
            # バッテン
            cx, cy = w // 2, h // 2
            size = 200
            thick = 25
            cv2.line(overlay, (cx - size, cy - size), (cx + size, cy + size), (0,0,255), thick)
            cv2.line(overlay, (cx - size, cy + size), (cx + size, cy - size), (0,0,255), thick)

        elif allowed:
            cv2.putText(overlay, "OK", (w-120, h-40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,200,0), 3, cv2.LINE_AA)

        cv2.imshow("Trash Sort MVP", overlay)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break

    cv2.destroyAllWindows()
    picam2.stop()

if __name__ == "__main__":
    main()
