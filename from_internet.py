import cv2
import numpy as np

image = cv2.imread("hand_01.png")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (5, 5), 0)
thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
thresh = cv2.erode(thresh, None, iterations=2)
thresh = cv2.dilate(thresh, None, iterations=2)

cnts, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
c = max(cnts, key=cv2.contourArea)
result = np.zeros(gray.shape, dtype=np.uint8)
cv2.drawContours(result, [max(cnts, key=cv2.contourArea)], -1, 255, cv2.FILLED)

cv2.imshow("Image", result)
cv2.waitKey(0)
cv2.destroyAllWindows()