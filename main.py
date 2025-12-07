import cv2
from ultralytics import YOLO


def main():
    model = YOLO("yolov8n-pose.pt")

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)

        annotated = results[0].plot()

        cv2.imshow("YOLOv8 Pose", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
