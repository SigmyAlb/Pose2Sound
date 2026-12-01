import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from mqtt import Publisher

POSE_MODEL = "models/pose_landmarker_lite.task"
HAND_MODEL = "models/gesture_recognizer.task"
NOTES = [60, 62, 64, 67, 69, 72, 74, 76]
NAMES = ["C4", "D4", "E4", "G4", "A4", "C5", "D5", "E5"]
TOP, BOTTOM = 0.17, 0.83
BROKER = "127.0.0.1"
DEVICE_ID = "edge1"
CAMERA = 0

def clamp(value):
    return max(0, min(1, value))

def visible(point):
    return getattr(point, "visibility", 1) >= 0.4

def left_gesture(result):
    for i, hand in enumerate(result.handedness):
        if hand and hand[0].category_name == "Left" and result.gestures[i]:
            gesture = result.gestures[i][0]
            if gesture.score >= 0.55 and gesture.category_name in ("Open_Palm", "Closed_Fist"):
                return gesture.category_name
    return None

def main():
    pose_options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.7, min_tracking_confidence=0.7)
    hand_options = vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)

    publisher = Publisher(BROKER, device_id=DEVICE_ID)
    publisher.start()
    camera = cv2.VideoCapture(CAMERA)
    if not camera.isOpened():
        raise RuntimeError("Cannot open webcam")

    last_note = last_band = last_gesture = None
    gesture_frames = 0
    last_gesture_time = -1
    playing = left_foot = right_foot = False
    start = time.monotonic()
    last_frame, last_stamp, fps, last_status = None, -1, None, start - 1

    pose_model = vision.PoseLandmarker.create_from_options(pose_options)
    hand_model = vision.GestureRecognizer.create_from_options(hand_options)

    while camera.isOpened():
        ok, frame = camera.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        now = time.monotonic()
        stamp = max(last_stamp + 1, int((now - start) * 1000))
        last_stamp = stamp
        if last_frame is not None and now > last_frame:
            measured = 1 / (now - last_frame)
            fps = measured if fps is None else 0.8 * fps + 0.2 * measured
        last_frame = now

        detection_start = time.monotonic()
        pose = pose_model.detect_for_video(image, stamp)
        hands = hand_model.recognize_for_video(image, stamp)
        processing_ms = (time.monotonic() - detection_start) * 1000
        if now - last_status >= 1:
            publisher.heartbeat(bool(pose.pose_landmarks), fps, processing_ms)
            last_status = now

        gesture = wrist_y = None
        volume = mix = 0.0
        if pose.pose_landmarks:
            points = pose.pose_landmarks[0]
            nose, left, right, left_ankle, right_ankle = [points[i] for i in (0, 15, 16, 27, 28)]
            if visible(left):
                wrist_y = left.y
                gesture = left_gesture(hands)
            if visible(right):
                volume = round(clamp((0.8 - right.y) / 0.6), 2)
            if visible(nose):
                mix = round(clamp((0.28 - nose.y) / 0.08), 2)

            if visible(right_ankle):
                if right_ankle.y < 0.70 and not right_foot:
                    publisher.event("change_instr")
                    right_foot = True
                elif right_ankle.y > 0.82:
                    right_foot = False
            if visible(left_ankle):
                if left_ankle.y < 0.70 and not left_foot:
                    publisher.event("change_fx")
                    left_foot = True
                elif left_ankle.y > 0.82:
                    left_foot = False

            h, w = frame.shape[:2]
            for point, color, radius in (
                (left, (255, 0, 255), 10),
                (right, (0, 255, 0), int(10 + volume * 15)),
                (nose, (255, 255, 0), 10),
                (right_ankle, (0, 0, 255) if right_foot else (0, 255, 0), 12),
                (left_ankle, (0, 0, 255) if left_foot else (255, 0, 0), 12),
            ):
                if visible(point):
                    cv2.circle(frame, (int(point.x * w), int(point.y * h)), radius, color, -1)
        else:
            left_foot = right_foot = False

        if wrist_y is None:
            playing = False
            last_note = last_band = last_gesture = None
            gesture_frames = 0
        else:
            if gesture in ("Open_Palm", "Closed_Fist"):
                gesture_frames = gesture_frames + 1 if gesture == last_gesture else 1
                last_gesture = gesture
                last_gesture_time = now
                if gesture == "Open_Palm" and gesture_frames >= 3:
                    playing = True
                elif gesture == "Closed_Fist" and gesture_frames >= 2:
                    playing = False
            else:
                last_gesture = None
                gesture_frames = 0
                if now - last_gesture_time > 0.25:
                    playing = False

            if not playing or volume <= 0.05 or not TOP <= wrist_y <= BOTTOM:
                last_note = last_band = None
            else:
                height = (BOTTOM - TOP) / len(NOTES)
                band = min(7, int((BOTTOM - wrist_y) / height))
                if last_band is not None and band > last_band:
                    border = BOTTOM - (last_band + 1) * height
                    if wrist_y > border - 0.006:
                        band = last_band
                elif last_band is not None and band < last_band:
                    border = BOTTOM - last_band * height
                    if wrist_y < border + 0.006:
                        band = last_band
                last_band = band
                note = NOTES[band]
                if note != last_note:
                    publisher.event("theremin", note=note, volume=volume, fx_mix=mix)
                    last_note = note

        label = NAMES[last_band] if playing and last_band is not None else "MUTE"
        cv2.putText(frame, f"NOTE: {label} | VOL: {int(volume * 100)}% | FX: {int(mix * 100)}%",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.imshow("Pose2Sound", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    hand_model.close()
    pose_model.close()
    camera.release()
    cv2.destroyAllWindows()
    publisher.close()

if __name__ == "__main__":
    main()
