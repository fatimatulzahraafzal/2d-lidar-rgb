import cv2
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

# Initialize the camera
cap = cv2.VideoCapture(0)  # 0 is usually the default USB camera; change if needed
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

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
# Initialize a collection for circles (to be updated each frame)
circles = ax.add_patch(plt.Circle((0, 0), 0, fill=False, color='yellow', linewidth=2))
ax.set_title("Real-Time Camera Feed with Obstacle Detection")
ax.axis('off')  # Hide axes for cleaner display

# Update function for animation
def update(frame):
    ret, frame = cap.read()
    if ret:
        # Convert frame to RGB for display
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img.set_array(rgb_frame)
        
        # Obstacle detection: Convert to grayscale and apply threshold
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)  # Adjust threshold as needed
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Remove existing circles
        for patch in ax.patches[:]:
            patch.remove()
        
        # Draw circles around detected obstacles
        for contour in contours:
            if cv2.contourArea(contour) > 100:  # Filter small contours (noise)
                # Get the minimum enclosing circle
                (x, y), radius = cv2.minEnclosingCircle(contour)
                center = (int(x), int(y))
                radius = int(radius)
                # Add circle to the plot
                circle = plt.Circle(center, radius, fill=False, color='yellow', linewidth=2)
                ax.add_patch(circle)
        
        # Redraw the horizontal line (static at center)
        line.set_data([0, width], [center_y, center_y])
        
        # Return updated artists
        return [img, line] + ax.patches

# Create animation
ani = FuncAnimation(fig, update, interval=50, blit=True)  # 50ms ~ 20 FPS

# Show the plot
plt.show()

# Release the camera when done
cap.release()