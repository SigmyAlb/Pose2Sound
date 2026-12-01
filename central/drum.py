import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from mqtt import Publisher

MODEL = "models/gesture_recognizer.task"
AREAS = {
    "drum": (0.30, 0.55, 0.70, 1.00),
    "cymbal_left": (0.00, 0.00, 0.30, 0.50),
    "cymbal_right": (0.70, 0.00, 1.00, 0.50),
}
STRIKE_SPEED = 0.7
LOST_STRIKE_SPEED = 0.4
LOST_WINDOW = 0.12
REARM_SPEED = 0.3
COOLDOWN = 0.20
HISTORY_LEN = 3
HAND_TIMEOUT = 0.35
PALM_POINTS = [0, 5, 9, 13, 17]
DISPLAY_NAMES = {"drum": "drum", "cymbal_left": "cymbal_right", "cymbal_right": "cymbal_left"}
BROKER = "127.0.0.1"
DEVICE_ID = "edge2"
CAMERA = 0

def palm_center(hand):
    x = sum(hand[i].x for i in PALM_POINTS) / len(PALM_POINTS)
    y = sum(hand[i].y for i in PALM_POINTS) / len(PALM_POINTS)
    return x, y

def find_zone(x, y):
    for name, (x0, y0, x1, y1) in AREAS.items():
        if x0 <= x <= x1 and y0 <= y <= y1:
            col = min(1, int((x - x0) / (x1 - x0) * 2))
            row = min(1, int((y - y0) / (y1 - y0) * 2))
            return name, row * 2 + col
    return None, None

def draw_areas(frame, width, height):
    for name, (x0, y0, x1, y1) in AREAS.items():
        left, top = int(x0 * width), int(y0 * height)
        right, bottom = int(x1 * width), int(y1 * height)
        cv2.rectangle(frame, (left, top), (right, bottom), (255, 200, 0), 1)
        cv2.putText(frame, DISPLAY_NAMES[name], (left + 5, bottom - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
        cv2.line(frame, ((left + right) // 2, top), ((left + right) // 2, bottom), (150, 110, 0), 1)
        cv2.line(frame, (left, (top + bottom) // 2), (right, (top + bottom) // 2), (150, 110, 0), 1)
        for cell in range(4):
            x = left + (cell % 2 * 2 + 1) * (right - left) // 4
            y = top + (cell // 2 * 2 + 1) * (bottom - top) // 4
            cv2.putText(frame, str(cell), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 110, 0), 1)

def main():
    options = vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)

    publisher = Publisher(BROKER, device_id=DEVICE_ID)
    publisher.start()
    camera = cv2.VideoCapture(CAMERA)
    if not camera.isOpened():
        raise RuntimeError("Cannot open webcam")

    model = vision.GestureRecognizer.create_from_options(options)
    history = {"Left": [], "Right": []}
    armed = {"Left": True, "Right": True}
    last_hit = {"Left": 0, "Right": 0}
    fist_state = {"Left": False, "Right": False}
    last_speed = {"Left": 0, "Right": 0}
    last_hit_label = "NONE"
    start = time.monotonic()
    last_stamp = -1
    last_frame = None
    last_status = start - 1
    fps = None

    while camera.isOpened():
        ok, frame = camera.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        now = time.monotonic()
        stamp = max(last_stamp + 1, int((now - start) * 1000))
        last_stamp = stamp
        if last_frame is not None and now > last_frame:
            measured = 1 / (now - last_frame)
            fps = measured if fps is None else 0.8 * fps + 0.2 * measured
        last_frame = now

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        detection_start = time.monotonic()
        result = model.recognize_for_video(image, stamp)
        processing_ms = (time.monotonic() - detection_start) * 1000
        if now - last_status >= 1:
            publisher.heartbeat(bool(result.hand_landmarks), fps, processing_ms)
            last_status = now

        height, width = frame.shape[:2]
        draw_areas(frame, width, height)
        seen = set()
        for i, hand in enumerate(result.hand_landmarks):
            if not result.handedness[i]:
                continue
            side = result.handedness[i][0].category_name
            if side not in history:
                continue
            seen.add(side)
            gesture = result.gestures[i][0] if result.gestures[i] else None
            if gesture and gesture.score >= 0.55:
                if gesture.category_name == "Closed_Fist":
                    fist_state[side] = True
                elif gesture.category_name == "Open_Palm":
                    fist_state[side] = False
            fist = fist_state[side]
            x, y = palm_center(hand)

            history[side].append((now, x, y))
            if len(history[side]) > HISTORY_LEN:
                history[side].pop(0)
            speed = 0
            if len(history[side]) >= 2:
                old_time, old_x, old_y = history[side][0]
                if now > old_time:
                    speed = (y - old_y) / (now - old_time)

            last_speed[side] = speed

            if speed < REARM_SPEED:
                armed[side] = True
            if fist and armed[side] and speed > STRIKE_SPEED and now - last_hit[side] > COOLDOWN:
                zone, cell = find_zone(x, y)
                if zone is not None:
                    volume = round(min(1.0, 0.4 + speed / 6.0), 2)
                    publisher.event(zone, cell=cell, volume=volume)
                    last_hit_label = f"{DISPLAY_NAMES[zone]} [{cell}]"
                    armed[side] = False
                    last_hit[side] = now

            point = (int(x * width), int(y * height))
            if fist:
                color = (0, 255, 0)
            else:
                color = (0, 0, 255)
            cv2.circle(frame, point, 10, color, -1)

        for side in history:
            if not history[side]:
                continue
            last_time, x, y = history[side][-1]
            missing = now - last_time
            if (side not in seen and missing <= LOST_WINDOW and fist_state[side]
                    and armed[side] and last_speed[side] > LOST_STRIKE_SPEED
                    and now - last_hit[side] > COOLDOWN):
                y += last_speed[side] * missing
                zone, cell = find_zone(x, y)
                if zone is not None:
                    volume = round(min(1.0, 0.4 + last_speed[side] / 6.0), 2)
                    publisher.event(zone, cell=cell, volume=volume)
                    last_hit_label = f"{DISPLAY_NAMES[zone]} [{cell}]"
                    armed[side] = False
                    last_hit[side] = now
            if side not in seen and missing > HAND_TIMEOUT:
                history[side].clear()
                armed[side] = True
                fist_state[side] = False
                last_speed[side] = 0
        cv2.putText(frame, f"LAST HIT: {last_hit_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Pose2Sound Drums", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    model.close()
    camera.release()
    cv2.destroyAllWindows()
    publisher.close()

if __name__ == "__main__":
    main()
