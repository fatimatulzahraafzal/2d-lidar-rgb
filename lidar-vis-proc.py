import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
import math
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from itertools import groupby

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
        self.scatters = []  # List for multiple scatters
        self.ax.set_xlabel('X (meters)')
        self.ax.set_ylabel('Y (meters)')
        self.ax.set_title('LiDAR Point Cloud (Red = High Intensity, Green = Medium, Yellow = Low, Black = Noise)')
        self.ax.grid(True)
        self.ax.set_xlim(-1, 1)  # Adjust based on range
        self.ax.set_ylim(-1, 1)
        self.ax.set_aspect('equal')  # Equal scaling for x and y axes
        # Custom bright colormap: yellow (low) -> green (medium) -> red (high)
        colors = [(1, 1, 0), (0, 1, 0), (1, 0, 0)]  # Yellow, Green, Red
        self.cmap = LinearSegmentedColormap.from_list('custom_cmap', colors)
        self.norm = plt.Normalize(0, 150)  # Default normalization
        # Initialize a dummy scatter for colorbar
        dummy_scatter = self.ax.scatter([], [], c=[], cmap=self.cmap, norm=self.norm, s=10)
        self.cb = self.fig.colorbar(dummy_scatter, ax=self.ax, label='Intensity')

    def scan_callback(self, msg):
        # Lists to store valid points and intensities
        x_points = []
        y_points = []
        intensities = []
        
        # Process scan data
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
            points = np.array([x_points, y_points]).T
            intensities = np.array(intensities)
            
            # Denoising: identify noise based on neighbor count
            dist_matrix = np.linalg.norm(points[:, np.newaxis] - points, axis=2)
            radius = 0.2  # Adjust radius for neighbor search
            num_neighbors = np.sum(dist_matrix < radius, axis=1) - 1
            is_noise = num_neighbors < 3  # Adjust threshold
            
            good_idx = np.where(~is_noise)[0]
            noise_idx = np.where(is_noise)[0]
            
            # Normalize intensities for good points
            good_intensities = intensities[good_idx]
            if len(good_intensities) > 0 and np.ptp(good_intensities) > 0:
                self.norm = plt.Normalize(good_intensities.min(), good_intensities.max())
            else:
                self.norm = plt.Normalize(0, 1)
            
            # Align good points using RDP for line segments
            if len(good_idx) > 0:
                # Find consecutive groups of good points
                def consecutive_groups(indices):
                    groups = []
                    for k, g in groupby(enumerate(indices), lambda x: x[0] - x[1]):
                        groups.append([item[1] for item in g])
                    return groups
                
                groups = consecutive_groups(good_idx)
                
                for group in groups:
                    if len(group) < 3:
                        continue
                    group_points = points[group]
                    # RDP to find key indices
                    def perpendicular_distance(p, start, end):
                        line_vec = end - start
                        line_len = np.linalg.norm(line_vec)
                        if line_len == 0:
                            return 0
                        p_vec = p - start
                        proj = np.dot(p_vec, line_vec) / (line_len ** 2)
                        closest = start + proj * line_vec
                        return np.linalg.norm(p - closest)
                    
                    def rdp_rec(start_idx, end_idx):
                        dmax = 0
                        index = 0
                        for i in range(start_idx + 1, end_idx):
                            d = perpendicular_distance(group_points[i], group_points[start_idx], group_points[end_idx])
                            if d > dmax:
                                dmax = d
                                index = i
                        if dmax > 0.05:  # epsilon
                            rec1 = rdp_rec(start_idx, index)
                            rec2 = rdp_rec(index, end_idx)
                            return rec1 + rec2[1:]
                        else:
                            return [start_idx, end_idx]
                    
                    rel_kept = rdp_rec(0, len(group_points) - 1)
                    orig_kept = [group[r] for r in rel_kept]
                    
                    # Project intermediate points to line segments
                    for s in range(len(rel_kept) - 1):
                        seg_start_orig = orig_kept[s]
                        seg_end_orig = orig_kept[s + 1]
                        start_p = points[seg_start_orig]
                        end_p = points[seg_end_orig]
                        line_vec = end_p - start_p
                        line_len = np.linalg.norm(line_vec)
                        if line_len == 0:
                            continue
                        unit_vec = line_vec / line_len
                        for k in range(seg_start_orig + 1, seg_end_orig):
                            p_vec = points[k] - start_p
                            scalar = np.dot(p_vec, unit_vec)
                            scalar = np.clip(scalar, 0, line_len)
                            projected = start_p + scalar * unit_vec
                            points[k] = projected
            
            # Clear previous plots
            for scatter in self.scatters:
                scatter.remove()
            self.scatters = []
            
            # Plot good points with color based on intensity
            if len(good_idx) > 0:
                good_scatter = self.ax.scatter(points[good_idx, 0], points[good_idx, 1],
                                              c=good_intensities, cmap=self.cmap, norm=self.norm, s=10)
                self.scatters.append(good_scatter)
                # Update colorbar
                self.cb.update_normal(good_scatter)
            
            # Plot noise in black
            if len(noise_idx) > 0:
                noise_scatter = self.ax.scatter(points[noise_idx, 0], points[noise_idx, 1],
                                                c="#00000000", s=10)
                self.scatters.append(noise_scatter)
            
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            
            # Log summary for debugging
            self.get_logger().info(f'Plotted {len(x_points)} points from scan ({len(good_idx)} good, {len(noise_idx)} noise), '
                                  f'max intensity: {np.max(intensities) if len(intensities) > 0 else 0}')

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