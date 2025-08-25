import cv2
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from ultralytics import YOLO

# Initialize the YOLOv8 Nano model
model = YOLO("yolov8n.pt")  # Load pre-trained YOLOv8 Nano model

# Initialize the camera
cap = cv2.VideoCapture(0)  # 0 is usually the default USB camera; change if needed
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

# Set lower resolution for microcontroller compatibility
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

# Get frame dimensions
ret, frame = cap.read()
if not ret:
    print("Error: Could not read frame.")
    cap.release()
    exit()
height, width = frame.shape[:2]
center_y = height // 2  # Calculate the vertical center for the horizontal line

# Set up Matplotlib figure and axis
fig, ax = plt.subplots()
img = ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # Convert BGR to RGB
# Plot a horizontal red line at the center
line, = ax.plot([0, width], [center_y, center_y], color='red', linewidth=2)
# Initialize a dummy circle to ensure ax.patches exists
ax.add_patch(plt.Circle((0, 0), 0, fill=False, color='yellow', linewidth=2))
ax.set_title("Real-Time Camera Feed with YOLO Obstacle Detection")
ax.axis('off')  # Hide axes for cleaner display

# Update function for animation
def update(frame, width=width, center_y=center_y):
    ret, frame = cap.read()
    if not ret:
        print("Warning: Could not read frame. Skipping update.")
        return [img, line] + ax.patches  # Return current artists to avoid crash
    
    # Convert frame to RGB for display
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img.set_array(rgb_frame)
    
    # Run YOLOv8 Nano inference
    results = model(frame, verbose=False, conf=0.5)  # Confidence threshold for detection
    
    # Remove existing circles
    for patch in ax.patches[:]:
        patch.remove()
    
    # Draw circles around detected obstacles
    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()  # Get bounding boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box[:4])  # Extract coordinates
            # Calculate center and radius for the circle
            center_x = (x1 + x2) // 2
            center_y_box = (y1 + y2) // 2
            radius = max((x2 - x1) // 2, (y2 - y1) // 2)
            # Add circle to the plot
            circle = plt.Circle((center_x, center_y_box), radius, fill=False, color='yellow', linewidth=2)
            ax.add_patch(circle)
    
    # Redraw the horizontal line
    line.set_data([0, width], [center_y, center_y])
    
    # Return updated artists
    return [img, line] + ax.patches

# Create animation, suppress cache warning
ani = FuncAnimation(fig, update, interval=100, blit=True, cache_frame_data=False)  # 100ms ~ 10 FPS

# Show the plot
try:
    plt.show()
except KeyboardInterrupt:
    print("Animation stopped by user.")
finally:
    # Release the camera
    cap.release()