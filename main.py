import cv2
import mediapipe as mp
import numpy as np
import math
import time
import random
from tf_keras.models import load_model

TIME_LIMIT = 15
MIN_CONF = 0.8
X_SCREEN = 1280
Y_SCREEN = 720
NEW_CONNECTIONS = [(9, 0), (13, 0), (5, 17), (5, 2), (5, 1), (13, 2), (17, 2), (9, 2)]
PTS = [0, 1, 2, 5, 9, 13, 17]
TEXT1 = (20, 40)
TEXT2 = (20, 80)


handsDetector = mp.solutions.hands.Hands(max_num_hands=2, model_complexity=1, min_detection_confidence=0.3, min_tracking_confidence=0.3)

model = load_model("keras_Model.h5", compile=False)
class_names = ['Bird', 'Crab', 'Dog', 'Elk', 'Rabit', 'Goat', 'Snail', 'Cat', 'Goose']
play_class = random.sample(class_names, 5)
current_class = 0
current_state = 0

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, X_SCREEN)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Y_SCREEN)

connections = list(mp.solutions.hands.HAND_CONNECTIONS)
connections.extend(NEW_CONNECTIONS)


def preprocess(mask):
    h, w = mask.shape
    s = min(h, w)
    x0 = (w - s) // 2
    crop = mask[:, x0:x0 + s]
    img = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = img.astype(np.float32) / 127.5 - 1.0
    return img[np.newaxis]


time_start = time.time()
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    flipped = cv2.flip(frame, 1)
    h, w = flipped.shape[:2]

    rgb = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)
    results = handsDetector.process(rgb)

    result = np.full((h, w), 255, dtype=np.uint8)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            points = [[int(lm.x * w), int(lm.y * h), int(lm.z * w)] for lm in hand_landmarks.landmark]

            dx = points[5][0] - points[0][0]
            dy = points[5][1] - points[0][1]
            dz = points[5][2] - points[0][2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            thikness = max(10, int((dist / h) * 130))

            for start, end in connections:
                cv2.line(result, (points[start][0], points[start][1]),(points[end][0], points[end][1]), 0, thickness=thikness)

            polygon_points = []
            for i in PTS:
                polygon_points.append([points[i][0], points[i][1]])
            polygon_points = np.array(polygon_points, dtype=np.int32)
            cv2.fillPoly(result, [polygon_points], 0)

            for p in points:
                cv2.circle(result, (p[0], p[1]), thikness // 2, 0, -1)

        if current_state == 0:
            prediction = model(preprocess(result), training=False).numpy()[0]
            index = int(np.argmax(prediction))
            if class_names[index] == play_class[current_class] and prediction[index] >= MIN_CONF:
                current_class += 1
                time_start = time.time()
                if current_class == len(play_class):
                    current_state = 1

    if current_state == 0:
        left = TIME_LIMIT - int(time.time() - time_start)
        if left <= 0:
            current_state = 2
        else:
            cv2.putText(result, f"Show a {play_class[current_class]} with your hands",TEXT1, cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
            cv2.putText(result, f"Time left: {left}",TEXT2, cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    if current_state == 1:
        cv2.putText(result, "You win!", TEXT1, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3)
    elif current_state == 2:
        cv2.putText(result, "You lose!", TEXT1, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3)

    cv2.imshow("Shadow theatre", result)

handsDetector.close()
cap.release()
cv2.destroyAllWindows()