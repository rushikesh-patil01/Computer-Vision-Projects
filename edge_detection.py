import cv2

# Open webcam
cap = cv2.VideoCapture(0)

while True:

    # Read frame
    success, img = cap.read()

    if not success:
        continue

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect edges
    edges = cv2.Canny(gray, 100, 100)

    # Show result
    cv2.imshow("Edge Detection", edges)

    # Quit on Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()