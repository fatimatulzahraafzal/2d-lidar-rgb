import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
import math
import numpy as np

class LidarProcessor(Node):
    def __init__(self):
        """Initialize the LIDAR processor node and set up the subscription."""
        super().__init__('lidar_processor')
        self.subscription = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)
        # Initialize storage for rotation data
        self.rotation_data = {}  # Dictionary to store data for each rotation
        self.rotation_count = 0  # Track number of rotations
        self.angle_map = {}  # Store data for averaging by angle
        self.all_points = []  # Store all points for PCD output

    def scan_callback(self, msg):
        """Handle incoming LIDAR scan messages and process rotation data."""
        # Extract timestamp seconds for array naming
        timestamp_sec = msg.header.stamp.sec
        # Rotation ID (0 to 9 based on 10Hz frequency)
        rotation_id = self.rotation_count % 10
        array_name = f"{timestamp_sec}_ID{rotation_id}"

        # Create array for this rotation
        self.rotation_data[array_name] = []

        # Process scan data for valid ranges
        for i, range_val in enumerate(msg.ranges):
            if msg.range_min <= range_val <= msg.range_max:  # Valid range
                angle = msg.angle_min + i * msg.angle_increment
                intensity = msg.intensities[i] if msg.intensities else 0.0  # Handle empty intensities
                # Calculate Cartesian coordinates
                x = range_val * math.cos(angle)
                y = range_val * math.sin(angle)
                # Store data for this rotation
                point = {
                    'timestamp': f"{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}",
                    'angle': angle,
                    'range': range_val,
                    'intensity': intensity,
                    'x': x,
                    'y': y
                }
                self.rotation_data[array_name].append(point)
                # Store for PCD output (x, y, z=0, intensity)
                self.all_points.append([x, y, 0.0, intensity])

                # Accumulate data for averaging by angle
                angle_key = round(angle, 8)  # Round to avoid floating-point issues
                if angle_key not in self.angle_map:
                    self.angle_map[angle_key] = {'ranges': [], 'intensities': []}
                self.angle_map[angle_key]['ranges'].append(range_val)
                self.angle_map[angle_key]['intensities'].append(intensity)

        # Increment rotation count
        self.rotation_count += 1

        # After 10 rotations, compute averages and log
        if self.rotation_count % 10 == 0:
            avg_array_name = f"avg_pos_{timestamp_sec}"
            avg_data = []

            # Calculate averages for each angle
            for angle, data in self.angle_map.items():
                avg_range = sum(data['ranges']) / len(data['ranges']) if data['ranges'] else 0.0
                avg_intensity = sum(data['intensities']) / len(data['intensities']) if data['intensities'] else 0.0
                # Calculate averaged Cartesian coordinates using avg_range
                avg_x = avg_range * math.cos(angle)
                avg_y = avg_range * math.sin(angle)
                avg_data.append({
                    'timestamp': f"{timestamp_sec}.0",
                    'angle': angle,
                    'range': avg_range,
                    'intensity': avg_intensity,
                    'x': avg_x,
                    'y': avg_y
                })

            # Log averaged data to terminal in the requested format
            for point in avg_data:
                self.get_logger().info(
                    f"{avg_array_name} Timestamp: {point['timestamp']}, "
                    f"Angle: {point['angle']:.4f} rad, "
                    f"Range: {point['range']:.4f} m, "
                    f"Intensity: {point['intensity']:.4f}, "
                    f"X: {point['x']:.4f}, "
                    f"Y: {point['y']:.4f}"
                )

            # Clear angle_map for the next set of rotations
            self.angle_map.clear()

    def save_to_pcd(self, filename="lidar_output.pcd"):
        """Save all collected points to a PCD file."""
        with open(filename, "w") as f:
            f.write("# .PCD v0.7 - Point Cloud Data file format\n")
            f.write("VERSION 0.7\n")
            f.write("FIELDS x y z intensity\n")
            f.write("SIZE 4 4 4 4\n")
            f.write("TYPE F F F F\n")
            f.write("COUNT 1 1 1 1\n")
            f.write(f"WIDTH {len(self.all_points)}\n")
            f.write("HEIGHT 1\n")
            f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
            f.write(f"POINTS {len(self.all_points)}\n")
            f.write("DATA ascii\n")
            for point in self.all_points:
                f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} {point[3]:.6f}\n")
        self.get_logger().info(f"Saved {len(self.all_points)} points to {filename}")

    def process_scan_data(self, msg):
        """Process LIDAR scan data and return a list of valid points."""
        points = []
        for i, range_val in enumerate(msg.ranges):
            # Check if the range value is valid
            if msg.range_min <= range_val <= msg.range_max:
                # Calculate angle in radians and degrees
                angle = msg.angle_min + i * msg.angle_increment
                angle_degrees = angle * 180 / math.pi
                # Convert to Cartesian coordinates
                x = range_val * math.cos(angle)
                y = range_val * math.sin(angle)
                # Store point data as a dictionary
                points.append({
                    'index': i,
                    'range': range_val,
                    'angle_rad': angle,
                    'angle_deg': angle_degrees,
                    'x': x,
                    'y': y
                })
        return points

    def log_scan_data(self, msg, points):
        """Log processed LIDAR scan data including timestamp."""
        # Log timestamp in the format: timestamp = sec.nanosec
        self.get_logger().info(
            f'timestamp = {msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}'
        )
        
        # Log additional scan data (uncomment if needed)
        # self.get_logger().info(f'Arguments received: {msg.__slots__}')
        # for point in points:
        #     self.get_logger().info(
        #         f"Point {point['index']}: "
        #         f"Angle={point['angle_rad']:.2f} rad ({point['angle_deg']:.2f} deg), "
        #         f"Range={point['range']:.2f} m, "
        #         f"(x,y)=({point['x']:.2f},{point['y']:.2f})"
        #     )

def main(args=None):
    """Initialize and run the LIDAR processor node."""
    rclpy.init(args=args)
    node = LidarProcessor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save_to_pcd()  # Save points to PCD file
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()