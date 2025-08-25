import numpy as np
import matplotlib.pyplot as plt

def read_pcd(filename="lidar_output.pcd"):
    """Read points from a PCD file."""
    points = []
    with open(filename, "r") as f:
        # Skip header until DATA section
        while True:
            line = f.readline().strip()
            if line.startswith("DATA"):
                break
        # Read point data
        for line in f:
            x, y, z, intensity = map(float, line.strip().split())
            points.append([x, y, z, intensity])
    return np.array(points)

def visualize_pcd(points):
    """Visualize point cloud with intensity-based coloring."""
    x = points[:, 0]
    y = points[:, 1]
    intensities = points[:, 3]

    plt.scatter(x, y, c=intensities, cmap="viridis", s=10)
    plt.colorbar(label="Intensity")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title("2D LIDAR Point Cloud")
    plt.axis("equal")  # Equal scaling for X and Y
    plt.show()

def main():
    # Load and visualize PCD file
    points = read_pcd("lidar_output.pcd")
    visualize_pcd(points)

if __name__ == "__main__":
    main()
