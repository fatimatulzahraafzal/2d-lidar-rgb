import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
import math


# message arguments: [INFO] [1755673030.827405651] [lidar_processor]: Arguments received: ['_header', '_angle_min', '_angle_max',
#  '_angle_increment', '_time_increment', '_scan_time', '_range_min', '_range_max', '_ranges', '_intensities']

# _header: [INFO] [1755747519.770722272] [lidar_processor]: header: std_msgs.msg.Header
# (stamp=builtin_interfaces.msg.Time(sec=1755747519, nanosec=27484000), frame_id='laser')

# Angle increment: 0.004363323096185923 
# Mimimum angle: -3.1415927410125732 (-pi)
# Maximum angle: 3.1372294425964355 (+pi)
# Minimum range value is 0.1m 
# Maximum range value is 50.0m

class LidarProcessor(Node):
    def __init__(self):
        super().__init__('lidar_processor')
        self.subscription = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)

    def scan_callback(self, msg):
        for i, range_val in enumerate(msg.ranges):
            if msg.range_min <= range_val <= msg.range_max:  # Valid range
                
                angle = msg.angle_min + i * msg.angle_increment

                # Rotation frequency is 10Hz.
                # An array is created for each rotation. Array name = timestamp+ID (ID is from 0 to 9)
                # For each rotation, these values are recorded in array: timestamp, angle, range, and intensity.
                # For the same angle in the 10 rotations, range and angle are averaged.
                # These values are saved in a new array named avg_pos_ID. (ID=second.)
                # Values saved are: timestamp, angle, range, and intensity.
                
                # Polar to cartesian coordinates conversion 
                x = range_val * math.cos(angle)
                y = range_val * math.sin(angle)    
                self.get_logger().info(f'Angle: {angle}, {range_val}')
                # self.get_logger().info(f'Range: {range_val}')
                

                #### Log scan data for debugging purposes. Uncomment if needed.

                # self.get_logger().info(f'Message {msg}')
                # argument_names = msg.__slots__
                # self.get_logger().info(f'Arguments received: {argument_names}')
                # self.get_logger().info(f'Header information: {msg.header}')
                # self.get_logger().info(f'Unprocessed range values: {msg.ranges}') 
                # self.get_logger().info(f'timestamp = {msg.header.stamp.sec:09d}.{msg.header.stamp.nanosec:09d}')
                # angle_degrees = angle * 180/math.pi
                # self.get_logger().info(f'Angle in degrees: {angle_degrees}')
                # self.get_logger().info(f'Min , Max: {msg.range_min}, {msg.range_max}') 
                # self.get_logger().info(f'Point {i}: Angle={angle:.2f} rad, Range={range_val:.2f} m, (x,y)=({x:.2f},{y:.2f})')
               

def main(args=None):
    # Initialize and run the LIDAR processor node.
    rclpy.init(args=args)
    node = LidarProcessor()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
