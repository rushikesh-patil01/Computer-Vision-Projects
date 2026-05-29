import cv2

# Open webcam
cap = cv2.VideoCapture(0)

while True:

    # Read frame
    success, img = cap.read()

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Show grayscale image
    cv2.imshow("Gray Camera", gray)

    # Quit on Q press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam
cap.release()

# Close windows
cv2.destroyAllWindows()