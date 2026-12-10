import cv2
import mediapipe as mp
import numpy as np

handsDetector = mp.solutions.hands.Hands()
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while cap.isOpened():
    ret, frame = cap.read()
    if cv2.waitKey(1) & 0xFF == ord('q') or not ret:
        break

    flipped = np.fliplr(frame)
    flippedRGB = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)
    flippedHSV = cv2.cvtColor(flipped, cv2.COLOR_BGR2HSV)
    results = handsDetector.process(flippedRGB)

    h, w, _ = flippedRGB.shape

    if results.multi_hand_landmarks is not None:
        colors = []
        for point in range(21):
            lm = results.multi_hand_landmarks[0].landmark[point]
            x_coord = int(np.clip(lm.x * w, 0, w - 1))
            y_coord = int(np.clip(lm.y * h, 0, h - 1))
            colors.append(flippedHSV[y_coord, x_coord])

        colors = sorted(colors, key=lambda x: x[0])
        color_min = colors[2]
        color_max = colors[-3]

        lowerb = np.array([color_min[0], 40, 60])
        upperb = np.array([color_max[0], 255, 255])
        res = cv2.inRange(flippedHSV, lowerb, upperb)
    else:
        res = np.zeros((h, w), dtype="uint8")

    cv2.imshow("Hands", res)

handsDetector.close()

