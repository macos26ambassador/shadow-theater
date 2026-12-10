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

    flipped = cv2.flip(frame, 1)

    gray = cv2.cvtColor(flipped, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh = cv2.threshold(gray, 195, 255, cv2.THRESH_BINARY)[1]
    #thresh = cv2.erode(thresh, None, iterations=2)
    #thresh = cv2.dilate(thresh, None, iterations=2)

    flippedRGB = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)
    results = handsDetector.process(flippedRGB)

    result = np.zeros(gray.shape, dtype=np.uint8)

    if results.multi_hand_landmarks is not None:
        cnts, hierarchy = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if cnts:
            cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
            print(cnts)
            cv2.drawContours(result, [cnts[0]], -1, 255, cv2.FILLED)

    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(thresh, contours, -1, (0, 255, 0), 2)
    cv2.imshow("Hands", thresh)

handsDetector.close()
cap.release()
cv2.destroyAllWindows()