import cv2
import numpy as np

image = cv2.imread("parking_lot.jpg")

if image is None:
    raise FileNotFoundError("parking_lot.jpg not found!")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150)

contours, _ = cv2.findContours(
    edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
)

for contour in contours:
    if cv2.contourArea(contour) < 1000:
        continue

    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)

    if len(approx) == 4:
        cv2.drawContours(image, [approx], -1, (0, 255, 0), 3)

cv2.imshow("PALS Parking Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()