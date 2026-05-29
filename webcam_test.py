import cv2

# Open webcam
cap = cv2.VideoCapture(0)

while True:

    # Read frame from webcam
    success, img = cap.read()

    # Show image
    cv2.imshow("Webcam", img)
    print(img.shape)
    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam
cap.release()

# Close all windows
cv2.destroyAllWindows()