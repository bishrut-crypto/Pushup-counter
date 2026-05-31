
import cv2
import numpy as np
import time
import argparse
import urllib.request
import os

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW,    R_ELBOW    = 13, 14
L_WRIST,    R_WRIST    = 15, 16
L_HIP,      R_HIP      = 23, 24
L_KNEE,     R_KNEE     = 25, 26



def calculate_angle(a, b, c):
    """Angle at point b formed by a-b-c."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = (np.arctan2(c[1] - b[1], c[0] - b[0]) -
               np.arctan2(a[1] - b[1], a[0] - b[0]))
    angle = abs(radians * 180.0 / np.pi)
    return 360.0 - angle if angle > 180.0 else angle



def draw_glass_panel(img, x, y, w, h,
                     bg_color=(15, 15, 15), alpha=0.6,
                     border_color=(200, 200, 200), border_thickness=1,
                     accent_color=None):
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), bg_color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x, y), (x + w, y + h), border_color,
                  border_thickness, cv2.LINE_AA)
    if accent_color:
        cv2.rectangle(img, (x, y), (x + w, y + 4), accent_color, -1)



MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)


def ensure_model(model_path: str) -> str:
    if os.path.exists(model_path):
        return model_path
    print(f"Model not found at '{model_path}'. Downloading lite model…")
    try:
        urllib.request.urlretrieve(MODEL_URL, model_path,
            reporthook=lambda b, bs, t: print(
                f"  {min(b*bs, t)}/{t} bytes\r", end="", flush=True))
        print(f"\nDownloaded to '{model_path}'")
    except Exception as e:
        print(f"\nDownload failed: {e}")
        print("Please download manually:\n  " + MODEL_URL)
        raise SystemExit(1)
    return model_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pose_landmarker_lite.task",
                        help="Path to .task model file")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    model_path = ensure_model(args.model)

    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


    count = 0
    stage = "up"
    feedback = "Position Yourself"
    feedback_color = (255, 255, 255)
    prev_time = 0
    fps = 0

    print("\n--- Push-up Counter ---")
    print("Side profile view recommended. Press 'q' to quit.\n")

    # Accent colours (BGR)
    accent_blue   = (235, 206, 135)
    accent_green  = (100, 230, 100)
    accent_red    = (100, 100, 255)
    accent_orange = ( 50, 160, 255)

    cv2.namedWindow("Aesthetic Push-up Analyzer & Counter", cv2.WINDOW_NORMAL)
    with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened() and cv2.getWindowProperty("Aesthetic Push-up Analyzer & Counter", cv2.WND_PROP_VISIBLE) >= 1:
            ok, frame = cap.read()
            if not ok:
                continue

            current_time = time.time()
            fps = 1 / (current_time - prev_time) if prev_time > 0 else 0
            prev_time = current_time

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(current_time * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            per       = 0
            hip_angle = 180
            elbow_angle = 180
            side_used = "N/A"

            if result and result.pose_landmarks:
                lm = result.pose_landmarks[0]   # first (only) pose

                def px(idx):
                    return [int(lm[idx].x * w), int(lm[idx].y * h)]

                def vis(idx):
                    return lm[idx].visibility

                # Pick more-visible side
                l_vis = vis(L_SHOULDER) + vis(L_ELBOW) + vis(L_WRIST)
                r_vis = vis(R_SHOULDER) + vis(R_ELBOW) + vis(R_WRIST)

                if l_vis >= r_vis:
                    side_used = "Left Side"
                    shoulder_px, elbow_px, wrist_px = px(L_SHOULDER), px(L_ELBOW), px(L_WRIST)
                    hip_px, knee_px = px(L_HIP), px(L_KNEE)
                else:
                    side_used = "Right Side"
                    shoulder_px, elbow_px, wrist_px = px(R_SHOULDER), px(R_ELBOW), px(R_WRIST)
                    hip_px, knee_px = px(R_HIP), px(R_KNEE)

                elbow_angle = calculate_angle(shoulder_px, elbow_px, wrist_px)
                hip_angle   = calculate_angle(shoulder_px, hip_px, knee_px)

                per = float(np.clip(np.interp(elbow_angle, (90, 160), (100, 0)), 0, 100))

                is_back_straight = hip_angle > 145

                if not is_back_straight:
                    feedback = "KEEP BACK STRAIGHT!"
                    feedback_color = accent_red
                else:
                    if elbow_angle > 155:
                        if stage == "down":
                            count += 1
                            stage = "up"
                            feedback = "GOOD REP!"
                            feedback_color = accent_green
                        else:
                            stage = "up"
                            feedback = "GO DOWN"
                            feedback_color = accent_blue
                    elif elbow_angle < 95:
                        stage = "down"
                        feedback = "PUSH UP!"
                        feedback_color = accent_orange
                    else:
                        if stage == "up":
                            feedback = f"GO LOWER ({int(100 - per)}% to go)"
                            feedback_color = accent_blue
                        elif stage == "down":
                            feedback = "PUSH ALL THE WAY"
                            feedback_color = accent_orange

                # Draw skeleton
                for a, b in [(shoulder_px, elbow_px), (elbow_px, wrist_px),
                             (shoulder_px, hip_px),   (hip_px, knee_px)]:
                    cv2.line(frame, tuple(a), tuple(b), (255, 255, 255), 2, cv2.LINE_AA)

                for j in [shoulder_px, elbow_px, wrist_px, hip_px, knee_px]:
                    cv2.circle(frame, tuple(j), 12, (235, 206, 135), 2, cv2.LINE_AA)
                    cv2.circle(frame, tuple(j),  5, (255, 255, 255), -1, cv2.LINE_AA)

                cv2.putText(frame, f"{int(elbow_angle)}*",
                            (elbow_px[0] + 15, elbow_px[1] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f"{int(hip_angle)}*",
                            (hip_px[0] + 15, hip_px[1] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2, cv2.LINE_AA)

            # ── UI panels ────────────────────────────────────────────────────
            draw_glass_panel(frame, 30, 30, 280, 150, accent_color=accent_blue)
            cv2.putText(frame, "PUSH-UP COUNTER", (45, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
            cv2.putText(frame, f"{count:02d}", (45, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 3, cv2.LINE_AA)
            state_str = "UP" if stage == "up" else "DOWN" if stage == "down" else "READY"
            cv2.putText(frame, f"STAGE: {state_str}", (160, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(frame, f"TRACK: {side_used}", (160, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

            panel_w, panel_h = 480, 70
            panel_x = (w - panel_w) // 2
            panel_y = h - 110
            draw_glass_panel(frame, panel_x, panel_y, panel_w, panel_h,
                             accent_color=feedback_color)
            text_size = cv2.getTextSize(feedback, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            tx = panel_x + (panel_w - text_size[0]) // 2
            ty = panel_y + (panel_h + text_size[1]) // 2
            cv2.putText(frame, feedback, (tx + 1, ty + 1),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, feedback, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, feedback_color, 2, cv2.LINE_AA)

            bar_x = w - 80
            bar_y_start, bar_y_end = 180, h - 200
            bar_height = bar_y_end - bar_y_start
            cv2.rectangle(frame, (bar_x, bar_y_start), (bar_x + 30, bar_y_end), (30, 30, 30), -1)
            cv2.rectangle(frame, (bar_x, bar_y_start), (bar_x + 30, bar_y_end), (100, 100, 100), 1, cv2.LINE_AA)
            filled_h = int((per / 100.0) * bar_height)
            bar_color = (0, int(per * 2.55), int((100 - per) * 2.55))
            cv2.rectangle(frame,
                          (bar_x + 1, bar_y_end - filled_h),
                          (bar_x + 29, bar_y_end - 1), bar_color, -1)
            cv2.putText(frame, f"{int(per)}%", (bar_x - 5, bar_y_start - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, "DEPTH", (bar_x - 12, bar_y_end + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

            draw_glass_panel(frame, w - 150, 30, 120, 50, alpha=0.4)
            fps_color = (100, 255, 100) if fps > 25 else (100, 200, 255)
            cv2.putText(frame, f"FPS: {int(fps)}", (w - 135, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, fps_color, 2, cv2.LINE_AA)

            cv2.imshow("Aesthetic Push-up Analyzer & Counter", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("--- Push-up Counter Closed Cleanly ---")


if __name__ == "__main__":
    main()