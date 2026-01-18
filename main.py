import cv2
import mediapipe as mp
import numpy as np
import time


PIXEL_BLOCKS = 12
FACE_MARGIN = 0.15
BLUR_KERNEL = 51


def irreversible_anonymize(face, blocks=12):
    """Privacy-grade irreversible anonymization"""
    face = cv2.GaussianBlur(face, (BLUR_KERNEL, BLUR_KERNEL), 0)
    face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    face = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)

    h, w = face.shape[:2]
    small = cv2.resize(
        face,
        (max(1, w // blocks), max(1, h // blocks)),
        interpolation=cv2.INTER_LINEAR
    )

    noise = np.random.randint(-30, 30, small.shape, dtype=np.int16)
    small = np.clip(small.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def create_tracker():
    return cv2.TrackerCSRT_create()


def main():
    mp_face = mp.solutions.face_detection
    detector = mp_face.FaceDetection(
        model_selection=0,
        min_detection_confidence=0.6
    )

    cap = cv2.VideoCapture(0)

    tracker = None
    tracking = False
    prev_time = time.time()



    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.process(rgb)

    
        if results.detections:
            det = results.detections[0] 
            box = det.location_data.relative_bounding_box

            x = int(box.xmin * w)
            y = int(box.ymin * h)
            bw = int(box.width * w)
            bh = int(box.height * h)

            mx = int(bw * FACE_MARGIN)
            my = int(bh * FACE_MARGIN)

            x = max(0, x - mx)
            y = max(0, y - my)
            bw = min(w - x, bw + 2 * mx)
            bh = min(h - y, bh + 2 * my)

            tracker = create_tracker()
            tracker.init(frame, (x, y, bw, bh))
            tracking = True

            face = frame[y:y + bh, x:x + bw]
            if face.size > 0:
                frame[y:y + bh, x:x + bw] = irreversible_anonymize(
                    face, PIXEL_BLOCKS
                )

        elif tracking and tracker is not None:
            success, box = tracker.update(frame)

            if success:
                x, y, bw, bh = map(int, box)

                x = max(0, x)
                y = max(0, y)
                bw = min(w - x, bw)
                bh = min(h - y, bh)

                face = frame[y:y + bh, x:x + bw]
                if face.size > 0:
                    frame[y:y + bh, x:x + bw] = irreversible_anonymize(
                        face, PIXEL_BLOCKS
                    )
            else:
                tracking = False
                tracker = None

        now = time.time()
        fps = 1.0 / (now - prev_time)
        prev_time = now

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
            cv2.LINE_AA
        )

        cv2.imshow("Face Anonymizer", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
