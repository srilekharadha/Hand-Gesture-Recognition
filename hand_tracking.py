
import cv2
import mediapipe as mp
import threading
import os
import time
from flask import Flask, jsonify
from flask_cors import CORS

# ---------------- FLASK SERVER ----------------

app = Flask(__name__)
CORS(app)

control = {
    "steer": 0,
    "accelerate": False
}

@app.route("/control")
def get_control():
    return jsonify(control)


def start_server():
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )


# ---------------- MEDIAPIPE MODEL ----------------

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "hand_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "hand_landmarker.task file project folder-la illai!"
    )

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# ---------------- START SERVER ----------------

threading.Thread(
    target=start_server,
    daemon=True
).start()

# ---------------- OPEN CAMERA ----------------

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise RuntimeError(
        "Camera open aagala. Camera connection check pannu."
    )

cv2.namedWindow(
    "Hand Gesture Car Game",
    cv2.WINDOW_NORMAL
)

cv2.setWindowProperty(
    "Hand Gesture Car Game",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

print("Two-hand control started!")
print("Physical LEFT hand = Steering")
print("Physical RIGHT hand = Accelerator")
print("Stop panna Q press pannu.")

# ---------------- HAND TRACKING ----------------

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        success, frame = cap.read()

        if not success:
            print("Camera frame kidaikkala!")
            break

        # Mirror camera view
        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(time.monotonic() * 1000)

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        left_hand_found = False
        right_hand_found = False

        control["steer"] = 0
        control["accelerate"] = False

        if result.hand_landmarks:

            for hand_index, hand in enumerate(
                result.hand_landmarks
            ):

                # Get hand label
                hand_label = "Unknown"

                if (
                    result.handedness
                    and len(result.handedness) > hand_index
                ):
                    hand_label = (
                        result.handedness[hand_index][0].category_name
                    )

                # Correct labels for mirrored camera
                if hand_label == "Left":
                    hand_label = "Right"
                elif hand_label == "Right":
                    hand_label = "Left"

                # Draw hand connections
                for start_point, end_point in connections:

                    x1 = int(
                        hand[start_point].x * frame.shape[1]
                    )
                    y1 = int(
                        hand[start_point].y * frame.shape[0]
                    )

                    x2 = int(
                        hand[end_point].x * frame.shape[1]
                    )
                    y2 = int(
                        hand[end_point].y * frame.shape[0]
                    )

                    cv2.line(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        3
                    )

                # Draw landmark dots
                for point in hand:

                    x = int(point.x * frame.shape[1])
                    y = int(point.y * frame.shape[0])

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 0, 255),
                        -1
                    )

                # LEFT HAND = STEERING
                if hand_label == "Left":

                    left_hand_found = True

                    wrist_x = hand[0].x

                    # Correct steering direction
                    steer_value = (wrist_x - 0.5) * 2

                    control["steer"] = max(
                        -1,
                        min(1, steer_value)
                    )

                    cv2.putText(
                        frame,
                        "LEFT HAND: STEERING",
                        (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

                # RIGHT HAND = ACCELERATOR
                elif hand_label == "Right":

                    right_hand_found = True

                    finger_tips = [8, 12, 16, 20]
                    finger_pips = [6, 10, 14, 18]

                    extended_fingers = 0

                    for tip, pip in zip(
                        finger_tips,
                        finger_pips
                    ):

                        if hand[tip].y < hand[pip].y:
                            extended_fingers += 1

                    # Open palm = ON
                    # Fist = OFF
                    control["accelerate"] = (
                        extended_fingers >= 3
                    )

                    status = (
                        "ACCELERATOR ON"
                        if control["accelerate"]
                        else "ACCELERATOR OFF"
                    )

                    cv2.putText(
                        frame,
                        "RIGHT HAND: " + status,
                        (30, 110),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 255),
                        2
                    )

        # Detection messages
        if not left_hand_found:

            cv2.putText(
                frame,
                "LEFT HAND NOT DETECTED",
                (30, 170),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        if not right_hand_found:

            cv2.putText(
                frame,
                "RIGHT HAND NOT DETECTED",
                (30, 210),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        cv2.imshow(
            "Hand Gesture Car Game",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# ---------------- CLOSE ----------------

cap.release()
cv2.destroyAllWindows()

print("Hand gesture control stopped!")
