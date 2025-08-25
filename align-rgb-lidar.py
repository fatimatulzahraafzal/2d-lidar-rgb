import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
import math
import cv2
import numpy as np

class CameraLidarAlign(Node):
    def __init__(self):
        super().__init__('camera_lidar_align')
        self.subscription = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)  # Change index if needed
        if not self.cap.isOpened():
            self.get_logger().error("Could not open camera.")
            rclpy.shutdown()
        
        # Get frame dimensions
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().error("Could not read frame.")
            self.cap.release()
            rclpy.shutdown()
        self.height, self.width = frame.shape[:2]
        self.center_y = self.height // 2
        
        # Calibration parameters (replace with your actual values from calibration)
        # Use the lidar_camera_calibration package to obtain these: https://github.com/heethesh/lidar_camera_calibration <grok-card data-id="90da4b" data-type="citation_card"></grok-card>
        # K: camera intrinsic matrix (3x3)
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)  # Replace fx, fy, cx, cy
        # D: distortion coefficients (k1, k2, p1, p2, k3)
        self.D = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)  # Replace if distortion is present
        # R: rotation matrix from LiDAR to camera (3x3)
        self.R = np.eye(3, dtype=np.float32)  # Replace
        # t: translation vector from LiDAR to camera (3x1)
        self.t = np.zeros((3, 1), dtype=np.float32)  # Replace
        self.rvec = cv2.Rodrigues(self.R)[0]  # Convert R to Rodrigues vector
        
        # Window for display
        self.window_name = 'Camera Feed with LiDAR Alignment'
        cv2.namedWindow(self.window_name)

    def scan_callback(self, msg):
        ret, frame = self.cap.read()
        if not ret:
            return
        
        # Convert LaserScan to 3D points in LiDAR frame (z=0 for 2D LiDAR)
        points_3d = []
        for i, r in enumerate(msg.ranges):
            if msg.range_min <= r <= msg.range_max and math.isfinite(r):
                angle = msg.angle_min + i * msg.angle_increment
                x = r * math.cos(angle)
                y = r * math.sin(angle)
                z = 0.0
                points_3d.append([x, y, z])
        
        if not points_3d:
            cv2.imshow(self.window_name, frame)
            cv2.waitKey(1)
            return
        
        points_3d = np.array(points_3d, dtype=np.float32)
        
        # Project LiDAR points to image plane
        image_points, _ = cv2.projectPoints(points_3d, self.rvec, self.t, self.K, self.D)
        image_points = image_points.reshape(-1, 2)
        
        # Filter valid projected points within image bounds
        valid_mask = (image_points[:, 0] >= 0) & (image_points[:, 0] < self.width) & \
                     (image_points[:, 1] >= 0) & (image_points[:, 1] < self.height)
        valid_v = image_points[valid_mask, 1]
        
        # Determine line color based on alignment (projected points should form a horizontal line at center)
        if len(valid_v) > 10:  # Require enough points for reliable check
            mean_v = np.mean(valid_v)
            std_v = np.std(valid_v)
            if std_v < 10 and abs(mean_v - self.center_y) < 20:  # Adjust thresholds as needed
                line_color = (0, 255, 0)  # Green (aligned)
            else:
                line_color = (0, 255, 255)  # Yellow (not aligned)
        else:
            line_color = (0, 255, 255)  # Yellow (insufficient points)
        
        # Draw the center horizontal line
        cv2.line(frame, (0, self.center_y), (self.width, self.center_y), line_color, 2)
        
        # Optional: Overlay projected LiDAR points as small red dots for visual feedback during alignment
        # Comment out if not needed
        for pt in image_points[valid_mask]:
            cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (0, 0, 255), -1)
        
        # Display the frame
        cv2.imshow(self.window_name, frame)
        cv2.waitKey(1)

    def destroy_node(self):
        self.cap.release()
        cv2.destroyAllWindows()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = CameraLidarAlign()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()