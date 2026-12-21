"""手勢辨識核心模組（人工智慧概論 期末實作）

改寫自 Google 官方範例 google-ai-edge/mediapipe-samples
  examples/gesture_recognizer/raspberry_pi/recognize.py（Apache License 2.0，原檔放在 original_github/）

這個檔案放「不管哪個模式都會用到」的功能：
  1. 建立 MediaPipe 手勢辨識模型（GestureRecognizer）
  2. 用 21 個手部關鍵點判斷每根手指有沒有伸直 → 數手指
  3. 判斷猜拳的石頭、剪刀、布
  4. 在畫面上畫手部骨架、寫中文字
"""

from __future__ import annotations

import math
import os
import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "models", "gesture_recognizer.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
             "gesture_recognizer/float16/latest/gesture_recognizer.task")

# 模型內建 7 種手勢 → 中文名稱
GESTURE_ZH = {
    "None": "沒有手勢",
    "Closed_Fist": "握拳",
    "Open_Palm": "張開手掌",
    "Pointing_Up": "食指向上",
    "Thumb_Down": "倒讚",
    "Thumb_Up": "比讚",
    "Victory": "比 YA",
    "ILoveYou": "我愛你",
}

FINGER_NAMES = ["拇指", "食指", "中指", "無名指", "小指"]

# 21 個關鍵點的編號（MediaPipe 規格）
WRIST = 0
# 每根手指：(根部 MCP, 第二關節 PIP, 第三關節 DIP, 指尖 TIP)
FINGER_JOINTS = [
    (1, 2, 3, 4),      # 拇指 (CMC, MCP, IP, TIP)
    (5, 6, 7, 8),      # 食指
    (9, 10, 11, 12),   # 中指
    (13, 14, 15, 16),  # 無名指
    (17, 18, 19, 20),  # 小指
]

HAND_CONNECTIONS = [(c.start, c.end)
                    for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]


# ---------------------------------------------------------------- 模型

def ensure_model(path: str = MODEL_PATH) -> str:
    """模型檔不存在就自動下載（原範例要自己手動下載）。"""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("第一次執行，下載手勢模型中...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def create_recognizer(num_hands: int = 2, min_conf: float = 0.5):
    """建立手勢辨識器。

    原範例用 LIVE_STREAM（非同步、callback），結果會晚一格、
    而且讀影片檔時會亂掉；這裡改成 VIDEO 模式：一張一張同步辨識，
    鏡頭和影片檔都能用。
    """
    options = vision.GestureRecognizerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=ensure_model()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=min_conf,
        min_hand_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    return vision.GestureRecognizer.create_from_options(options)


def recognize(recognizer, frame_bgr: np.ndarray, timestamp_ms: int):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return recognizer.recognize_for_video(mp_image, timestamp_ms)


# ---------------------------------------------------------------- 手部資料

@dataclass
class HandInfo:
    side: str               # "左手" / "右手"
    points: np.ndarray       # 21 x 3，正規化座標 (x, y, z)
    gesture: str             # 模型辨識的手勢（英文類別）
    score: float             # 模型信心分數
    fingers: list[bool]      # 5 根手指是否伸直（我們自己的規則）

    @property
    def finger_count(self) -> int:
        return sum(self.fingers)


def parse_result(result, frame_shape, mirrored: bool = True) -> list[HandInfo]:
    """把模型輸出整理成 HandInfo。frame_shape 用來把座標換回像素，
    因為正規化座標在長方形畫面裡會把角度算歪。"""
    fh, fw = frame_shape[:2]
    hands = []
    for i, lms in enumerate(result.hand_landmarks):
        pts = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
        gesture, score = "None", 0.0
        if result.gestures and i < len(result.gestures) and result.gestures[i]:
            gesture = result.gestures[i][0].category_name or "None"
            score = float(result.gestures[i][0].score)
        side = "右手"
        if result.handedness and i < len(result.handedness):
            label = result.handedness[i][0].category_name  # "Left"/"Right"
            # 模型假設畫面是鏡像（自拍）；沒鏡像時左右要對調
            if not mirrored:
                label = "Left" if label == "Right" else "Right"
            side = "左手" if label == "Left" else "右手"
        pixel = pts[:, :2] * np.array([fw, fh], dtype=np.float32)
        hands.append(HandInfo(side, pts, gesture, score, finger_states(pixel)))
    return hands


# ---------------------------------------------------------------- 數手指（自己加的）

def _angle(a, b, c) -> float:
    """b 點的夾角（度）。手指越直，角度越接近 180。"""
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return math.degrees(math.acos(float(np.clip(cos, -1.0, 1.0))))


def finger_states(p: np.ndarray) -> list[bool]:
    """用關節角度判斷 5 根手指是否伸直。p 是 21 個點的像素座標 (x, y)。

    用「角度」而不是「指尖比關節高」：手斜著、倒著也能判斷。
    只用 x、y（z 深度比較不準）。
    """
    states = []
    for idx, (mcp, pip, dip, tip) in enumerate(FINGER_JOINTS):
        if idx == 0:
            # 拇指：要夠直，而且指尖要離開手掌（離小指根部夠遠）
            straight = _angle(p[pip], p[dip], p[tip]) > 150
            away = (np.linalg.norm(p[tip] - p[17]) >
                    np.linalg.norm(p[dip] - p[17]) * 1.05)
            states.append(bool(straight and away))
        else:
            # 其他四指：第二、第三關節都要夠直，指尖也要比第二關節離手腕遠
            straight = (_angle(p[mcp], p[pip], p[dip]) > 160 and
                        _angle(p[pip], p[dip], p[tip]) > 150)
            far = (np.linalg.norm(p[tip] - p[WRIST]) >
                   np.linalg.norm(p[pip] - p[WRIST]))
            states.append(bool(straight and far))
    return states


# ---------------------------------------------------------------- 猜拳（自己加的）

ROCK, PAPER, SCISSORS = "石頭", "布", "剪刀"
RPS_ALL = [ROCK, PAPER, SCISSORS]
BEATS = {ROCK: SCISSORS, SCISSORS: PAPER, PAPER: ROCK}  # key 贏 value


def rps_from_hand(hand: HandInfo) -> str | None:
    """先看模型的手勢；模型沒把握時，改用我們數手指的規則。"""
    by_model = {"Closed_Fist": ROCK, "Open_Palm": PAPER, "Victory": SCISSORS}
    if hand.score >= 0.6:
        if hand.gesture in by_model:
            return by_model[hand.gesture]
        if hand.gesture in ("Thumb_Up", "Thumb_Down", "Pointing_Up", "ILoveYou"):
            return None  # 比讚、比 1 這些不算出拳
    # 模型沒把握：改用自己數手指的規則
    _, index, middle, ring, pinky = hand.fingers
    four = [index, middle, ring, pinky]
    if not any(four):
        return ROCK
    if index and middle and not ring and not pinky:
        return SCISSORS
    if sum(four) >= 4:
        return PAPER
    return None


def judge(player: str, computer: str) -> str:
    if player == computer:
        return "平手"
    return "你贏了" if BEATS[player] == computer else "電腦贏了"


# ---------------------------------------------------------------- 畫圖

def draw_hand(frame: np.ndarray, hand: HandInfo) -> None:
    """畫手部骨架（原範例用的 mp.solutions.drawing_utils 在新版已經移除）。"""
    h, w = frame.shape[:2]
    xy = [(int(x * w), int(y * h)) for x, y, _ in hand.points]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, xy[a], xy[b], (255, 255, 255), 2, cv2.LINE_AA)
    for i, pt in enumerate(xy):
        finger = next((f for f, j in enumerate(FINGER_JOINTS) if i in j), None)
        up = finger is not None and hand.fingers[finger]
        color = (0, 200, 0) if up else (0, 0, 230)  # 伸直=綠、彎曲=紅
        cv2.circle(frame, pt, 5, color, -1, cv2.LINE_AA)


def hand_box(frame: np.ndarray, hand: HandInfo) -> tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    xs, ys = hand.points[:, 0] * w, hand.points[:, 1] * h
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msjh.ttc",      # Windows 微軟正黑體
    r"C:\Windows\Fonts\msjhbd.ttc",
    r"C:\Windows\Fonts\mingliu.ttc",
    "/System/Library/Fonts/PingFang.ttc",                      # macOS
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",            # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]
_font_cache: dict[int, ImageFont.FreeTypeFont] = {}


def _font(size: int):
    if size not in _font_cache:
        for path in _FONT_CANDIDATES:
            if os.path.exists(path):
                _font_cache[size] = ImageFont.truetype(path, size)
                break
        else:
            _font_cache[size] = ImageFont.load_default()
    return _font_cache[size]


class TextLayer:
    """OpenCV 的 putText 不能寫中文，所以先收集要寫的字，最後用 PIL 一次畫上去。"""

    def __init__(self):
        self.items = []

    def add(self, text, xy, size=28, color=(255, 255, 255), bg=(0, 0, 0)):
        self.items.append((text, xy, size, color, bg))

    def render(self, frame: np.ndarray) -> np.ndarray:
        if not self.items:
            return frame
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        for text, (x, y), size, color, bg in self.items:
            font = _font(size)
            box = draw.textbbox((x, y), text, font=font)
            if bg is not None:
                draw.rectangle((box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4),
                               fill=bg)
            draw.text((x, y), text, font=font, fill=color)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
