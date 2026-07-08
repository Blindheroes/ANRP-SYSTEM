import cv2

cap = cv2.VideoCapture(
    "app/video/R4_IN_SISTEM_PARKIR_20260620004317_20260620010314_2770947.mp4"
)

# Fetch video properties ONCE before the loop
width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

# Guard against division by zero if video fails to load
if fps > 0:
    duration = frame_count / fps
else:
    duration = 0

print(f"Width      : {width}")
print(f"Height     : {height}")
print(f"FPS        : {fps}")
print(f"Frame Count: {frame_count}")
print(f"Duration   : {duration:.2f} sec")

# Start reading frames
while True:
    ret, frame = cap.read()

    # Break the loop if the video has ended
    if not ret:
        break

    # Display the frame
    cv2.imshow("Video", frame)

    # Press 'q' to quit early
    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()