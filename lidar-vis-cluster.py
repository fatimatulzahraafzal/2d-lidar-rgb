import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
import math
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from itertools import groupby
from sklearn.cluster import DBSCAN
from matplotlib.patches import Circle

class LidarPlotter(Node):
    def __init__(self):
        super().__init__('lidar_plotter')
        self.subscription = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)
        
        # Initialize matplotlib for real-time plotting
        plt.ion()  # Turn on interactive mode
        self.fig, self.ax = plt.subplots()
        self.scatters = []  # List for scatter plots
        self.patches = []   # List for cluster circles
        self.ax.set_xlabel('X (meters)')
        self.ax.set_ylabel('Y (meters)')
        self.ax.set_title('LiDAR Point Cloud (Red = High Intensity, Green = Medium, Yellow = Low, Black = Noise, Black Circles = Clusters)')
        self.ax.grid(True)
        self.ax.set_xlim(-1, 1)  # Adjust based on expected range
        self.ax.set_ylim(-1, 1)
        self.ax.set_aspect('equal')  # Equal scaling for x and y axes
        # Custom bright colormap: yellow (low) -> green (medium) -> red (high)
        colors = [(1, 1, 0), (0, 1, 0), (1, 0, 0)]  # Yellow, Green, Red
        self.cmap = LinearSegmentedColormap.from_list('custom_cmap', colors)
        self.norm = plt.Normalize(0, 1000)  # Default normalization
        # Initialize a dummy scatter for colorbar
        dummy_scatter = self.ax.scatter([], [], c=[], cmap=self.cmap, norm=self.norm, s=10)
        self.cb = self.fig.colorbar(dummy_scatter, ax=self.ax, label='Intensity')

    def scan_callback(self, msg):
        # Lists to store valid points and intensities
        x_points = []
        y_points = []
        ranges = []
        intensities = []
        
        # Process scan data
        for i, range_val in enumerate(msg.ranges):
            if math.isfinite(range_val) and msg.range_min <= range_val <= msg.range_max:
                angle = msg.angle_min + i * msg.angle_increment
                x = range_val * math.cos(angle)
                y = range_val * math.sin(angle)
                x_points.append(x)
                y_points.append(y)
                ranges.append(range_val)
                intensity = msg.intensities[i] if i < len(msg.intensities) else 0.0
                intensities.append(intensity)
        
        # Update plot
        if x_points:  # Only plot if we have valid points
            points = np.array([x_points, y_points]).T
            ranges = np.array(ranges)
            intensities = np.array(intensities)
            
            # Denoising: identify noise based on neighbor count
            dist_matrix = np.linalg.norm(points[:, np.newaxis] - points, axis=2)
            radius = 0.1  # Radius for neighbor search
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
            
            # Clustering with DBSCAN
            if len(good_idx) > 0:
                # Normalize features for better scaling
                normalized_ranges = ranges[good_idx] / np.max(ranges[good_idx]) * 5.0  # Scale to max 5m
                features = np.column_stack((points[good_idx], normalized_ranges))
                db = DBSCAN(eps=0.15, min_samples=10).fit(features)  # Increased eps and min_samples
                labels = db.labels_
                unique_labels = set(labels) - {-1}  # Exclude noise (-1)
                
                # Align good points using RDP for line segments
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
            
            # Clear previous plots and patches
            for scatter in self.scatters:
                scatter.remove()
            for patch in self.patches:
                patch.remove()
            self.scatters = []
            self.patches = []
            
            # Plot good points with color based on intensity
            if len(good_idx) > 0:
                good_scatter = self.ax.scatter(points[good_idx, 0], points[good_idx, 1],
                                              c=good_intensities, cmap=self.cmap, norm=self.norm, s=10)
                self.scatters.append(good_scatter)
                self.cb.update_normal(good_scatter)
            
            # Plot noise in black
            if len(noise_idx) > 0:
                noise_scatter = self.ax.scatter(points[noise_idx, 0], points[noise_idx, 1],
                                                c='black', s=10)
                self.scatters.append(noise_scatter)
            
            # Add circles around clusters with max radius of 0.4m
            if len(good_idx) > 0:
                for label in unique_labels:
                    cluster_idx = good_idx[labels == label]
                    if len(cluster_idx) > 0:
                        cluster_points = points[cluster_idx]
                        center = np.mean(cluster_points, axis=0)
                        radius = min(np.max(np.linalg.norm(cluster_points - center, axis=1)) + 0.1, 0.4)  # Cap radius at 0.4m
                        circle = Circle(center, radius, color='black', alpha=0.5, fill=True, linewidth=0)
                        self.ax.add_patch(circle)
                        self.patches.append(circle)
            
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            
            # Log summary for debugging
            self.get_logger().info(f'Plotted {len(x_points)} points from scan ({len(good_idx)} good, {len(noise_idx)} noise), '
                                  f'max intensity: {np.max(intensities) if len(intensities) > 0 else 0}, '
                                  f'clusters: {len(unique_labels)}')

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