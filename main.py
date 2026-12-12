import cv2
import mediapipe as mp
import numpy as np
import math
import time
import random
from tf_keras.models import load_model

handsDetector = mp.solutions.hands.Hands(max_num_hands=2, model_complexity=1, min_detection_confidence=0.3, min_tracking_confidence=0.3)

model = load_model("keras_Model.h5", compile=False)
class_names = ['Bird', 'Crab', 'Dog', 'Elk', 'Rabit', 'Goat', 'Snail', 'Crocodile', 'Cat', 'Goose']

play_class = random.sample(class_names, 5)
print(play_class)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

connections = list(mp.solutions.hands.HAND_CONNECTIONS)
connections.extend([(9, 0), (13, 0), (5, 17), (5, 2), (5, 1), (13, 2), (17, 2), (9, 2)])
pts = [0, 1, 2, 5, 9, 13, 17]

time_start = int(time.time())
while cap.isOpened():
    ret, frame = cap.read()

    if cv2.waitKey(1) & 0xFF == ord('q') or not ret:
        break

    flipped = cv2.flip(frame, 1)
    h, w = flipped.shape[:2]

    flippedRGB = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)
    results = handsDetector.process(flippedRGB)

    result = np.ones((h, w), dtype=np.uint8)*255

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            points = []
            for lm in hand_landmarks.landmark:
                points.append([int(lm.x * w), int(lm.y * h), int(lm.z * w)])

            dx = (points[5][0] - points[0][0])
            dy = (points[5][1] - points[0][1])
            dz = (points[5][2] - points[0][2])
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)

            thikness = max(10, int((dist / h) * 130))

            for start, end in connections:
                cv2.line(result,(points[start][0], points[start][1]),(points[end][0], points[end][1]),0, thickness=thikness)

            polygon_points = []
            for i in pts:
                polygon_points.append([points[i][0], points[i][1]])
            polygon_points = np.array(polygon_points, dtype=np.int32)
            cv2.fillPoly(result, [polygon_points], 0)


            for point in points:
                cv2.circle(result, (point[0], point[1]),thikness//2,0, -1)

    cv2.imshow("Shadow theatre", result)

handsDetector.close()
cap.release()
cv2.destroyAllWindows()