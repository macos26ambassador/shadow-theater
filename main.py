import cv2
import mediapipe as mp
import numpy as np

handsDetector = mp.solutions.hands.Hands()
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while(cap.isOpened()):
    ret, frame = cap.read()
    if cv2.waitKey(1) & 0xFF == ord('q') or not ret:
        break
    flipped = np.fliplr(frame)
    flippedRGB = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)
    flippedHSV = cv2.cvtColor(flipped, cv2.COLOR_BGR2HSV)
    results = handsDetector.process(flippedRGB)

    if results.multi_hand_landmarks is not None:
        colors = []
        for point in range(21):
            x_coord = int(results.multi_hand_landmarks[0].landmark[point].x *
                        flippedRGB.shape[1])
            y_coord = int(results.multi_hand_landmarks[0].landmark[point].y *
                        flippedRGB.shape[0])
            colors.append(flippedHSV[y_coord, x_coord])
        colors = sorted(colors, key = lambda x: x[0])
        color_max = colors[-1]
        color_min = colors[0]

        lowerb = np.array([color_min[0], 0, 0])
        upperb = np.array([color_max[0], 255, 255])
        res = cv2.inRange(flippedHSV, lowerb, upperb)
    else:
        res = np.ones((flippedRGB.shape[0], flippedRGB.shape[1]), dtype="uint8") * 255
    cv2.imshow("Hands", 1-res)

# освобождаем ресурсы
handsDetector.close()



