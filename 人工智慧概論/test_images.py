"""不用鏡頭也能測：把 test_images 資料夾裡的每張照片丟給模型，
印出辨識結果，並把畫好骨架的圖存到 results 資料夾。

執行：python test_images.py
"""

import glob
import os

os.environ.setdefault("GLOG_minloglevel", "2")

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
from mediapipe.tasks import python as mp_tasks  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402

import gesture_app as g  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def main():
    os.makedirs(OUT, exist_ok=True)
    options = vision.GestureRecognizerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=g.ensure_model()),
        running_mode=vision.RunningMode.IMAGE,   # 單張照片模式
        num_hands=2,
    )
    recognizer = vision.GestureRecognizer.create_from_options(options)

    print(f"{'照片':<18}{'手':<6}{'模型手勢':<12}{'信心':<8}{'手指數':<8}猜拳")
    for path in sorted(glob.glob(os.path.join(HERE, "test_images", "*.jpg"))):
        frame = cv2.imread(path)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = recognizer.recognize(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        hands = g.parse_result(result, frame.shape, mirrored=False)
        name = os.path.basename(path)
        if not hands:
            print(f"{name:<18}（沒有偵測到手）")
        text = g.TextLayer()
        for hand in hands:
            g.draw_hand(frame, hand)
            zh = g.GESTURE_ZH.get(hand.gesture, hand.gesture)
            rps = g.rps_from_hand(hand) or "-"
            print(f"{name:<18}{hand.side:<6}{zh:<12}{hand.score:<8.0%}"
                  f"{hand.finger_count:<8}{rps}")
            x1, y1, _, _ = g.hand_box(frame, hand)
            text.add(f"{zh} / {hand.finger_count} 根", (x1, max(y1 - 40, 5)), 26)
        cv2.imwrite(os.path.join(OUT, name), text.render(frame))
    recognizer.close()
    print(f"\n畫好的圖存在：{OUT}")


if __name__ == "__main__":
    main()
