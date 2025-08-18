import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import numpy as np
from src.place_db import PlaceDB
import argparse

class PLVisualizer:
    def __init__(self, case_dir):
        self.placedb = PlaceDB.init_with_atplace_case(case_dir)
        self.fig, self.ax = plt.subplots(figsize=(12, 12))
        
    def parse_pl_file(self, pl_path):
        """Parse .pl file into module positions (bottom-left coordinates)"""
        modules = {}
        with open(pl_path) as f:
            for line in f:
                if not line.strip():
                    continue
                parts = line.strip().split('\t')
                name = parts[0]
                x = float(parts[1])  # Bottom-left x
                y = float(parts[2])  # Bottom-left y
                w = float(parts[3])  # Width
                h = float(parts[4])  # Height
                modules[name] = (x, y, w, h)
        return modules
        
    def draw_module(self, pos_x, pos_y, size_x, size_y, name, color):
        """Draw a single module"""
        rect = patches.Rectangle(
            (pos_x, pos_y), size_x, size_y,
            linewidth=1, edgecolor='black', facecolor=color, alpha=0.7
        )
        self.ax.add_patch(rect)
        
        # Add text label at center
        center_x = pos_x + size_x/2
        center_y = pos_y + size_y/2
        self.ax.text(center_x, center_y, name,
                    ha='center', va='center', fontsize=8)
        
    def draw_connections(self, module_pos):
        """Draw connections between modules"""
        for net_name, net in self.placedb.net_info.items():
            nodes = list(net['nodes'].keys())
            if len(nodes) < 2:
                continue
                
            # Get center points of connected modules
            points = []
            for node in nodes:
                if node in module_pos:
                    x, y, w, h = module_pos[node]
                    points.append((x + w/2, y + h/2))
            
            # Draw lines between centers
            if len(points) > 1:
                for i in range(len(points)-1):
                    line = Line2D(
                        [points[i][0], points[i+1][0]],
                        [points[i][1], points[i+1][1]],
                        color='gray', alpha=0.5, linewidth=0.5
                    )
                    self.ax.add_line(line)
    
    def visualize(self, pl_path, output_path, show_connections=False):
        """Main visualization function"""
        module_pos = self.parse_pl_file(pl_path)
        
        # Generate colors for each module
        colors = plt.cm.tab20(np.linspace(0, 1, len(module_pos)))
        
        for i, (name, (x, y, w, h)) in enumerate(module_pos.items()):
            self.draw_module(x, y, w, h, name, colors[i])
        
        if show_connections:
            self.draw_connections(module_pos)
            
        # Set plot limits using interposer size
        max_size = self.placedb.intp_size
        self.ax.set_xlim(0, max_size)
        self.ax.set_ylim(0, max_size)
        self.ax.set_aspect('equal')
        self.ax.set_title('Module Layout Visualization')
        self.ax.set_xlabel('X position')
        self.ax.set_ylabel('Y position')
        
        # Save and show
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Visualization saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize module layout from .pl file')
    parser.add_argument('case_dir', help='Path to case directory')
    parser.add_argument('pl_path', help='Path to .pl file')
    parser.add_argument('output_path', help='Path to save output image')
    parser.add_argument('--connections', action='store_true', 
                       help='Show connections between modules')
    
    args = parser.parse_args()
    
    visualizer = PLVisualizer(args.case_dir)
    visualizer.visualize(args.pl_path, args.output_path, args.connections)
