"""手勢辨識 + 數手指 + 猜拳遊戲（人工智慧概論 期末實作）

改寫自 Google 官方範例 google-ai-edge/mediapipe-samples
examples/gesture_recognizer/raspberry_pi/recognize.py（Apache License 2.0）

執行方式（在 code 資料夾裡）：
    python main.py                      # 預設：手勢辨識模式，用電腦鏡頭 0
    python main.py --mode count         # 數手指模式（兩隻手最多 10）
    python main.py --mode rps           # 猜拳遊戲：按空白鍵開始一局
    python main.py --source 1           # 換鏡頭（手機當鏡頭通常是 1 或 2）
    python main.py --source 我的影片.mp4 # 讀影片檔（沒有鏡頭時用）
    python main.py --save demo.mp4      # 同時把畫面存成影片

畫面上的按鍵：
    1 / 2 / 3  切換模式（手勢 / 數手指 / 猜拳）
    空白鍵      猜拳模式開始一局
    R          猜拳比分歸零
    ESC 或 Q   結束
"""

from __future__ import annotations

import argparse
import os
import random
import time
from collections import Counter

import cv2

os.environ.setdefault("GLOG_minloglevel", "2")  # 少印一點 MediaPipe 的訊息
import gesture_app as g  # noqa: E402

MODES = {"gesture": "手勢辨識", "count": "數手指", "rps": "猜拳遊戲"}


class RPSGame:
    """猜拳遊戲狀態：倒數 3、2、1 → 出拳收集 → 顯示結果。"""

    COUNTDOWN = 3.0   # 秒
    CAPTURE = 0.6     # 出拳後收集幾秒的判斷，取最多次的結果（避免單一格誤判）
    SHOW = 2.5        # 結果顯示幾秒

    def __init__(self):
        self.state = "idle"
        self.t0 = 0.0
        self.votes = Counter()
        self.player = self.computer = self.outcome = None
        self.score = {"你贏了": 0, "電腦贏了": 0, "平手": 0}

    def start(self, now):
        if self.state in ("idle", "result"):
            self.state, self.t0 = "countdown", now
            self.votes.clear()

    def reset(self):
        self.__init__()

    def update(self, now, hands):
        if self.state == "countdown" and now - self.t0 >= self.COUNTDOWN:
            self.state, self.t0 = "capture", now
        if self.state == "capture":
            for hand in hands[:1]:
                move = g.rps_from_hand(hand)
                if move:
                    self.votes[move] += 1
            if now - self.t0 >= self.CAPTURE:
                self.computer = random.choice(g.RPS_ALL)
                if self.votes:
                    self.player = self.votes.most_common(1)[0][0]
                    self.outcome = g.judge(self.player, self.computer)
                    self.score[self.outcome] += 1
                else:
                    self.player, self.outcome = None, "沒看到你出拳，再來一次"
                self.state, self.t0 = "result", now
        if self.state == "result" and now - self.t0 >= self.SHOW:
            self.state = "idle"

    def draw(self, text: g.TextLayer, w: int, h: int, now: float):
        s = self.score
        text.add(f"你 {s['你贏了']} : {s['電腦贏了']} 電腦   平手 {s['平手']}",
                 (20, h - 60), 30, (255, 255, 0))
        if self.state == "idle":
            text.add("按空白鍵開始猜拳", (w // 2 - 130, 70), 32)
        elif self.state == "countdown":
            n = 3 - int(now - self.t0)
            text.add(str(max(n, 1)), (w // 2 - 30, h // 2 - 80), 140,
                     (255, 255, 255), None)
        elif self.state == "capture":
            text.add("出拳！", (w // 2 - 90, h // 2 - 70), 90, (255, 80, 80), None)
        elif self.state == "result":
            you = self.player or "？"
            text.add(f"你出 {you}   電腦出 {self.computer}",
                     (w // 2 - 200, h // 2 - 110), 40)
            color = {"你贏了": (80, 255, 80), "電腦贏了": (255, 80, 80)}.get(
                self.outcome, (255, 255, 255))
            text.add(self.outcome, (w // 2 - 110, h // 2 - 40), 60, color)


def open_source(source: str):
    """鏡頭編號（0、1、2）或影片檔路徑、手機 App 的網址都可以。"""
    is_camera = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_camera else source)
    if is_camera:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit(f"打不開影像來源：{source}\n"
                         "鏡頭請試試 --source 1 或 --source 2；影片請確認路徑。")
    return cap, is_camera


def main():
    ap = argparse.ArgumentParser(description="手勢辨識 + 數手指 + 猜拳")
    ap.add_argument("--mode", choices=MODES, default="gesture")
    ap.add_argument("--source", default="0", help="鏡頭編號、影片檔或網址")
    ap.add_argument("--hands", type=int, default=2, help="最多偵測幾隻手")
    ap.add_argument("--save", help="把結果畫面存成 mp4")
    ap.add_argument("--no-window", action="store_true",
                    help="不開視窗（測試用，搭配 --save）")
    ap.add_argument("--auto-rps", type=float, default=0,
                    help="猜拳模式每隔幾秒自動開一局（讀影片檔時方便）")
    args = ap.parse_args()

    cap, is_camera = open_source(args.source)
    mirror = is_camera                       # 鏡頭畫面左右翻轉，像照鏡子
    recognizer = g.create_recognizer(num_hands=args.hands)
    game = RPSGame()
    mode = args.mode
    writer = None
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_no, fps, last = 0, 0.0, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            if is_camera:
                print("讀不到鏡頭畫面")
            break
        if mirror:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # 時間：鏡頭用真實時間，影片檔用「第幾格 / 每秒格數」
        now = time.time() if is_camera else frame_no / fps_video
        timestamp_ms = int(now * 1000) if not is_camera else int(
            time.monotonic() * 1000)
        frame_no += 1

        result = g.recognize(recognizer, frame, timestamp_ms)
        hands = g.parse_result(result, frame.shape, mirrored=mirror)

        text = g.TextLayer()
        for hand in hands:
            g.draw_hand(frame, hand)
            x1, y1, x2, y2 = g.hand_box(frame, hand)
            label_y = max(y1 - 45, 5)
            if mode == "gesture":
                zh = g.GESTURE_ZH.get(hand.gesture, hand.gesture)
                text.add(f"{hand.side}：{zh} {hand.score:.0%}", (x1, label_y), 28)
            elif mode == "count":
                up = "、".join(n for n, f in zip(g.FINGER_NAMES, hand.fingers) if f)
                text.add(f"{hand.side} {hand.finger_count} 根", (x1, label_y), 30)
                if up:
                    text.add(up, (x1, y2 + 10), 20, (200, 255, 200))
            elif mode == "rps":
                move = g.rps_from_hand(hand) or "？"
                text.add(f"{move}", (x1, label_y), 30)

        if mode == "count" and hands:
            total = sum(hd.finger_count for hd in hands)
            text.add(f"總共 {total} 根手指", (w - 300, 20), 36, (255, 255, 0))
        if mode == "rps":
            if args.auto_rps and game.state == "idle" and now - game.t0 > args.auto_rps:
                game.start(now)
            game.update(now, hands)
            game.draw(text, w, h, now)

        # 狀態列：模式、FPS
        t = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(t - last, 1e-6))
        last = t
        text.add(f"模式：{MODES[mode]}   FPS {fps:.0f}   [1]手勢 [2]數手指 [3]猜拳 [ESC]離開",
                 (10, 10), 20, (255, 255, 255), (40, 40, 40))
        frame = text.render(frame)

        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps_video if not is_camera else 20, (w, h))
            writer.write(frame)

        if not args.no_window:
            cv2.imshow("Gesture AI - final project", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("1"):
                mode = "gesture"
            elif key == ord("2"):
                mode = "count"
            elif key == ord("3"):
                mode = "rps"
            elif key == ord(" "):
                game.start(now)
            elif key == ord("r"):
                game.reset()

    recognizer.close()
    cap.release()
    if writer:
        writer.release()
        print(f"已存檔：{args.save}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
