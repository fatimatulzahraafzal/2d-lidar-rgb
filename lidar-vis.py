import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
import math
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# message arguments: [INFO] [1755673030.827405651] [lidar_processor]: Arguments received: ['_header', '_angle_min', '_angle_max',
#  '_angle_increment', '_time_increment', '_scan_time', '_range_min', '_range_max', '_ranges', '_intensities']

# _header: [INFO] [1755747519.770722272] [lidar_processor]: header: std_msgs.msg.Header
# (stamp=builtin_interfaces.msg.Time(sec=1755747519, nanosec=27484000), frame_id='laser')

# Angle increment: 0.004363323096185923 
# Mimimum angle: -3.1415927410125732 (-pi)
# Maximum angle: 3.1372294425964355 (+pi)
# Minimum range value is 0.1m 
# Maximum range value is 50.0m


class LidarPlotter(Node):
    def __init__(self):
        super().__init__('lidar_plotter')
        self.subscription = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)
        
        # Initialize matplotlib for real-time plotting
        plt.ion()  # Turn on interactive mode
        self.fig, self.ax = plt.subplots()
        self.scatter = None  # Placeholder for scatter plot
        self.ax.set_xlabel('X (meters)')
        self.ax.set_ylabel('Y (meters)')
        self.ax.set_title('LiDAR Point Cloud (Red = High Intensity, Yellow = Medium, Green = Low)')
        self.ax.grid(True)
        self.ax.set_xlim(-5, 5)  # Adjust based on range
        self.ax.set_ylim(-5, 5)
        self.ax.set_aspect('equal')  # Equal scaling for x and y axes
        # Create custom bright colormap: green (low) -> yellow (medium) -> red (high)
        colors = [(0, 1, 0), (1, 1, 0),  (1, 0, 0)]  # Green, Yellow, Red
        self.cmap = LinearSegmentedColormap.from_list('custom_cmap', colors)
        self.norm = plt.Normalize(1, 150)  # Adjust max based on intensity range
        self.fig.colorbar(plt.cm.ScalarMappable(norm=self.norm, cmap=self.cmap), 
                         ax=self.ax, label='Intensity')

    def scan_callback(self, msg):
        # Lists to store valid points and intensities
        x_points = []
        y_points = []
        intensities = []
        
        # Process scan data from LIDAR
        for i, range_val in enumerate(msg.ranges):
            if math.isfinite(range_val) and msg.range_min <= range_val <= msg.range_max:
                angle = msg.angle_min + i * msg.angle_increment
                x = range_val * math.cos(angle)
                y = range_val * math.sin(angle)
                x_points.append(x)
                y_points.append(y)
                # Get intensity value if available
                intensity = msg.intensities[i] if i < len(msg.intensities) else 0.0
                intensities.append(intensity)
        
        # Update plot
        if x_points:  # Only plot if we have valid points
            # Clear previous points
            if self.scatter is not None:
                self.scatter.remove()
            
            # Normalize intensities for colormap
            intensities = np.array(intensities)
            # Plot new points with color based on intensity
            self.scatter = self.ax.scatter(x_points, y_points, c=intensities, 
                                         cmap=self.cmap, norm=self.norm, s=10)
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            
            # Log summary for debugging
            self.get_logger().info(f'Plotted {len(x_points)} points from scan, '
                                  f'max intensity: {np.max(intensities) if intensities.size > 0 else 0}')

    def destroy_node(self):
        plt.close(self.fig)  # Close plot when node shuts down
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = LidarPlotter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()