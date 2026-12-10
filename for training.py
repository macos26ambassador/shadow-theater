import cv2
import mediapipe as mp
import numpy as np
import math
import time

handsDetector = mp.solutions.hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

connections = list(mp.solutions.hands.HAND_CONNECTIONS)
connections.extend([(5, 1), (9, 0), (13, 0), (5, 17), (5, 2), (5, 1), (13, 2), (17, 2), (9, 2)])

time = time.time()

while cap.isOpened():
    ret, frame = cap.read()

    if cv2.waitKey(1) & 0xFF == ord('q') or not ret:
        break
    elif cv2.waitKey(1) & 0xFF == ord('z'):
        cv2.imwrite("hands.jpg", result)
        print("saved")

    flipped = cv2.flip(frame, 1)
    h, w = flipped.shape[:2]

    flippedRGB = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)
    results = handsDetector.process(flippedRGB)

    result = np.ones((h, w), dtype=np.uint8)*255

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            points = []
            for lm in hand_landmarks.landmark:
                points.append([int(lm.x * w), int(lm.y * h)])
            dist = math.hypot(points[5][0] - points[0][0], points[5][1] - points[0][1])
            thikness = max(10, int((dist/h)*115))
            print(dist, thikness)
            for start, end in connections:
                cv2.line(result,tuple(points[start]),tuple(points[end]),0, thickness=thikness)

            for point in points:
                cv2.circle(result, tuple(point),thikness//2,0, -1)

    cv2.imshow("Hand Mask", result)

handsDetector.close()
cap.release()
cv2.destroyAllWindows()