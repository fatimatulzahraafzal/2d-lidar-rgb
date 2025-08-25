import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
import math
import struct

class LidarProcessor(Node):
    def __init__(self):
        """Initialize the LIDAR processor node and set up subscription and publisher."""
        super().__init__('lidar_processor')
        self.subscription = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)
        self.publisher = self.create_publisher(PointCloud2, '/lidar_points', 10)
        # Initialize storage for rotation data
        self.rotation_data = {}  # Dictionary to store data for each rotation
        self.rotation_count = 0  # Track number of rotations
        self.angle_map = {}  # Store data for averaging by angle

    def scan_callback(self, msg):
        """Handle incoming LIDAR scan messages, process data, and publish point cloud."""
        # Extract timestamp seconds for array naming
        timestamp_sec = msg.header.stamp.sec
        # Rotation ID (0 to 9 based on 10Hz frequency)
        rotation_id = self.rotation_count % 10
        array_name = f"{timestamp_sec}_ID{rotation_id}"

        # Create array for this rotation
        self.rotation_data[array_name] = []

        # List for current scan points (for PointCloud2)
        current_points = []

        # Process scan data for valid ranges
        for i, range_val in enumerate(msg.ranges):
            if msg.range_min <= range_val <= msg.range_max:  # Valid range
                angle = msg.angle_min + i * msg.angle_increment
                intensity = msg.intensities[i] if msg.intensities and i < len(msg.intensities) else 0.0  # Safe intensity access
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
                # Add to current points for PointCloud2 (x, y, z=0, intensity)
                current_points.append([x, y, 0.0, intensity])

                # Accumulate data for averaging by angle
                angle_key = round(angle, 8)  # Round to avoid floating-point issues
                if angle_key not in self.angle_map:
                    self.angle_map[angle_key] = {'ranges': [], 'intensities': []}
                self.angle_map[angle_key]['ranges'].append(range_val)
                self.angle_map[angle_key]['intensities'].append(intensity)

        # Publish the current scan as PointCloud2 for real-time visualization
        if current_points:
            # Define PointCloud2 fields (x, y, z, intensity as float32)
            fields = [
                PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
                PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
            ]
            header = msg.header
            header.frame_id = 'laser'  # Match your LIDAR's frame_id

            # Serialize points into binary data
            point_step = 16  # 4 fields * 4 bytes (float32)
            data = []
            for point in current_points:
                # Pack x, y, z, intensity as float32
                data.extend(struct.pack('ffff', point[0], point[1], point[2], point[3]))
            
            # Create PointCloud2 message
            cloud = PointCloud2()
            cloud.header = header
            cloud.height = 1
            cloud.width = len(current_points)
            cloud.fields = fields
            cloud.is_bigendian = False
            cloud.point_step = point_step
            cloud.row_step = point_step * len(current_points)
            cloud.is_dense = True
            cloud.data = bytes(data)

            self.publisher.publish(cloud)
            self.get_logger().info(f"Published {len(current_points)} points to /lidar_points")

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
        self.get_logger().info(
            f'timestamp = {msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}'
        )

def main(args=None):
    """Initialize and run the LIDAR processor node."""
    rclpy.init(args=args)
    node = LidarProcessor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down LIDAR processor")
    except Exception as e:
        node.get_logger().error(f"Error: {e}")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()