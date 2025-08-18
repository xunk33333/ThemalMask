import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import numpy as np
from src.place_db import PlaceDB
import argparse

class ChipletVisualizer:
    def __init__(self, case_dir):
        self.placedb = PlaceDB.init_with_atplace_case(case_dir)
        self.macro_names = self.placedb.node_id_to_name
        self.macros = [self.placedb.node_info[name] for name in self.macro_names]
        self.grid_size = 128  # Default grid size for visualization
        self.fig, self.ax = plt.subplots(figsize=(12, 12))
        self.ratio = self.placedb.intp_size/self.grid_size
        
    def decode_action(self, action):
        """Decode action into position and rotation"""
        pos_index = action // 4
        rot_index = action % 4
        pos_x = pos_index // self.grid_size * self.ratio
        pos_y = pos_index % self.grid_size * self.ratio
        return pos_x, pos_y, rot_index
        
    def load_actions(self, pkl_path):
        """Load actions from pickle file"""
        with open(pkl_path, 'rb') as f:
            return pickle.load(f)
        
    def draw_chiplet(self, pos_x, pos_y, size_x, size_y, name, color):
        """Draw a single chiplet"""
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
        
    def draw_connections(self, macro_pos):
        """Draw connections between chiplets"""
        for net_name, net in self.placedb.net_info.items():
            nodes = list(net['nodes'].keys())
            if len(nodes) < 2:
                continue
                
            # Get center points of connected chiplets
            points = []
            for node in nodes:
                if node in macro_pos:
                    x, y, size_x, size_y = macro_pos[node]
                    points.append((x + size_x/2, y + size_y/2))
            
            # Draw lines between centers
            if len(points) > 1:
                for i in range(len(points)-1):
                    line = Line2D(
                        [points[i][0], points[i+1][0]],
                        [points[i][1], points[i+1][1]],
                        color='gray', alpha=0.5, linewidth=0.5
                    )
                    self.ax.add_line(line)
    
    def visualize(self, pkl_path, output_path, show_connections=False):
        """Main visualization function"""
        actions = self.load_actions(pkl_path)
        macro_pos = {}
        
        # Generate colors for each chiplet
        colors = plt.cm.tab20(np.linspace(0, 1, len(self.macro_names)))
        
        for i, action in enumerate(actions):
            if i >= len(self.macro_names):
                break
                
            pos_x, pos_y, rot_index = self.decode_action(action)
            macro_name = self.macro_names[i]
            macro = self.macros[i]
            
            # Adjust size based on rotation
            if rot_index % 2 == 0:  # 0° or 180°
                size_x = macro['x'] 
                size_y = macro['y']
            else:  # 90° or 270°
                size_x = macro['y']
                size_y = macro['x']
                
            self.draw_chiplet(pos_x, pos_y, size_x, size_y, macro_name, colors[i])
            macro_pos[macro_name] = (pos_x, pos_y, size_x, size_y)
        
        if show_connections:
            self.draw_connections(macro_pos)
            
        # Set plot limits and labels using interposer size
        max_size = self.placedb.intp_size
        self.ax.set_xlim(0, max_size)
        self.ax.set_ylim(0, max_size)
        self.ax.set_aspect('equal')
        self.ax.set_title('Chiplet Layout Visualization')
        self.ax.set_xlabel('X position')
        self.ax.set_ylabel('Y position')
        
        # Save and show
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Visualization saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize chiplet layout')
    parser.add_argument('case_dir', help='Path to case directory')
    parser.add_argument('pkl_path', help='Path to action sequence pickle file')
    parser.add_argument('output_path', help='Path to save output image')
    parser.add_argument('--connections', action='store_true', 
                       help='Show connections between chiplets')
    
    args = parser.parse_args()
    
    visualizer = ChipletVisualizer(args.case_dir)
    visualizer.visualize(args.pkl_path, args.output_path, args.connections)
