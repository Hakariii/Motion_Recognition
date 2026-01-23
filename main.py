import cv2 as cv
import torch
import mediapipe as mp
import time

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(device)

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='pose_landmarker_lite.task'),
    running_mode=VisionRunningMode.VIDEO
)

detector = PoseLandmarker.create_from_options(options)
cam = cv.VideoCapture(0)

frame_timestamp = 0

# Соединения скелета (линии между точками)
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),  # Левая сторона лица
    (0, 4), (4, 5), (5, 6), (6, 8),  # Правая сторона лица
    (9, 10),  # Рот
    (11, 12),  # Плечи
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),  # Левая рука
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),  # Правая рука
    (11, 23), (12, 24), (23, 24),  # Торс
    (23, 25), (25, 27), (27, 29), (27, 31),  # Левая нога
    (24, 26), (26, 28), (28, 30), (28, 32),  # Правая нога
]

while True:
    ret, frame = cam.read()
    if not ret:
        break
    
    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector.detect_for_video(mp_image, frame_timestamp)
    frame_timestamp += 33
    
    if detection_result.pose_landmarks:
        for pose_landmarks in detection_result.pose_landmarks:
            # Нарисовать линии (скелет)
            for connection in POSE_CONNECTIONS:
                start_idx = connection[0]
                end_idx = connection[1]
                
                if start_idx < len(pose_landmarks) and end_idx < len(pose_landmarks):
                    start = pose_landmarks[start_idx]
                    end = pose_landmarks[end_idx]
                    
                    start_x = int(start.x * frame.shape[1])
                    start_y = int(start.y * frame.shape[0])
                    end_x = int(end.x * frame.shape[1])
                    end_y = int(end.y * frame.shape[0])
                    
                    cv.line(frame, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
            
            # Нарисовать точки
            for landmark in pose_landmarks:
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                cv.circle(frame, (x, y), 5, (0, 0, 255), -1)
    
    cv.imshow("Pose", frame)
    
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv.destroyAllWindows()