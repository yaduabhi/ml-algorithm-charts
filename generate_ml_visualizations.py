#!/usr/bin/env python3
"""
Create enhanced visualizations for ML algorithms using matplotlib
Generates actual graphs and plots for the mathematical formulas
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch

# Set style for professional plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

def create_sigmoid_visualization():
    """Create sigmoid function visualization"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Sigmoid function
    z = np.linspace(-10, 10, 1000)
    sigmoid = 1 / (1 + np.exp(-z))
    
    ax1.plot(z, sigmoid, 'b-', linewidth=3, label='σ(z) = 1/(1+e⁻ᶻ)')
    ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, label='Decision Boundary')
    ax1.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax1.axhline(y=1, color='k', linestyle='-', alpha=0.3)
    ax1.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    
    ax1.set_xlabel('z (Linear Combination)', fontsize=12)
    ax1.set_ylabel('σ(z) (Probability)', fontsize=12)
    ax1.set_title('Sigmoid Function for Logistic Regression', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-0.1, 1.1)
    
    # Add annotations
    ax1.annotate('Probability → 1\n(Class 1)', xy=(5, 0.95), xytext=(6, 0.8),
                arrowprops=dict(arrowstyle='->', color='red'), fontsize=10)
    ax1.annotate('Probability → 0\n(Class 0)', xy=(-5, 0.05), xytext=(-6, 0.2),
                arrowprops=dict(arrowstyle='->', color='red'), fontsize=10)
    
    # Cost function visualization
    p = np.linspace(0.01, 0.99, 1000)
    cost_y1 = -np.log(p)  # Cost when y=1
    cost_y0 = -np.log(1-p)  # Cost when y=0
    
    ax2.plot(p, cost_y1, 'r-', linewidth=3, label='Cost when y=1: -log(p)')
    ax2.plot(p, cost_y0, 'b-', linewidth=3, label='Cost when y=0: -log(1-p)')
    ax2.set_xlabel('Predicted Probability (p)', fontsize=12)
    ax2.set_ylabel('Cost', fontsize=12)
    ax2.set_title('Log Loss Cost Function', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 5)
    
    plt.tight_layout()
    plt.savefig('sigmoid_and_logloss.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_gradient_descent_visualization():
    """Create gradient descent optimization visualization"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # 2D cost function surface
    theta1 = np.linspace(-2, 2, 100)
    theta2 = np.linspace(-2, 2, 100)
    Theta1, Theta2 = np.meshgrid(theta1, theta2)
    
    # Simple quadratic cost function
    J = (Theta1**2 + Theta2**2) / 2 + 0.1 * np.sin(3*Theta1) * np.cos(3*Theta2)
    
    contour = ax1.contour(Theta1, Theta2, J, levels=20, alpha=0.7)
    ax1.clabel(contour, inline=True, fontsize=8)
    
    # Gradient descent path
    path_theta1 = [1.5, 1.2, 0.8, 0.5, 0.2, 0.05, 0.01]
    path_theta2 = [1.8, 1.4, 1.0, 0.6, 0.3, 0.1, 0.02]
    
    ax1.plot(path_theta1, path_theta2, 'ro-', linewidth=3, markersize=8, 
             label='Gradient Descent Path')
    ax1.plot(path_theta1[0], path_theta2[0], 'go', markersize=12, label='Start')
    ax1.plot(path_theta1[-1], path_theta2[-1], 'r*', markersize=15, label='Minimum')
    
    ax1.set_xlabel('θ₁', fontsize=12)
    ax1.set_ylabel('θ₂', fontsize=12)
    ax1.set_title('Gradient Descent Optimization Path', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Learning rate comparison
    iterations = np.arange(0, 50)
    
    # Different learning rates
    lr_small = 0.01
    lr_optimal = 0.1
    lr_large = 0.8
    
    cost_small = 10 * np.exp(-lr_small * iterations) + np.random.normal(0, 0.1, len(iterations))
    cost_optimal = 10 * np.exp(-lr_optimal * iterations) + np.random.normal(0, 0.05, len(iterations))
    cost_large = 10 * np.exp(-lr_large * 0.3 * iterations) * (1 + 0.3 * np.sin(iterations)) + np.random.normal(0, 0.2, len(iterations))
    
    ax2.plot(iterations, cost_small, 'b-', linewidth=2, label='η = 0.01 (Too Small)')
    ax2.plot(iterations, cost_optimal, 'g-', linewidth=2, label='η = 0.1 (Optimal)')
    ax2.plot(iterations, cost_large, 'r-', linewidth=2, label='η = 0.8 (Too Large)')
    
    ax2.set_xlabel('Iterations', fontsize=12)
    ax2.set_ylabel('Cost Function J(θ)', fontsize=12)
    ax2.set_title('Learning Rate Effects on Convergence', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig('gradient_descent_visualization.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_regularization_visualization():
    """Create regularization effects visualization"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Generate synthetic data with noise
    np.random.seed(42)
    x = np.linspace(0, 1, 50)
    y_true = 1.5 * x + 0.5
    y_noisy = y_true + 0.3 * np.random.normal(0, 1, len(x))
    
    x_plot = np.linspace(0, 1, 100)
    
    # No regularization (overfitting)
    poly_features = np.vander(x, 15, increasing=True)
    poly_features_plot = np.vander(x_plot, 15, increasing=True)
    
    # Simulate overfitted polynomial
    coeffs_overfit = np.random.normal(0, 1, 15)
    coeffs_overfit[1] = 1.5  # True linear coefficient
    coeffs_overfit[0] = 0.5  # True intercept
    y_overfit = poly_features_plot @ coeffs_overfit
    
    y_true_plot = 1.5 * x_plot + 0.5  # True function for plotting
    
    axes[0,0].scatter(x, y_noisy, alpha=0.6, color='blue', label='Data')
    axes[0,0].plot(x_plot, y_true_plot, 'g--', linewidth=2, label='True Function')
    axes[0,0].plot(x_plot, y_overfit, 'r-', linewidth=2, label='Overfit Model')
    axes[0,0].set_title('No Regularization (Overfitting)', fontsize=12, fontweight='bold')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Ridge regularization
    y_ridge = 1.4 * x_plot + 0.6  # Simpler, regularized fit
    axes[0,1].scatter(x, y_noisy, alpha=0.6, color='blue', label='Data')
    axes[0,1].plot(x_plot, y_true_plot, 'g--', linewidth=2, label='True Function')
    axes[0,1].plot(x_plot, y_ridge, 'purple', linewidth=2, label='Ridge Model')
    axes[0,1].set_title('Ridge Regularization (L₂)', fontsize=12, fontweight='bold')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # Constraint shapes
    theta1 = np.linspace(-2, 2, 100)
    theta2 = np.linspace(-2, 2, 100)
    Theta1, Theta2 = np.meshgrid(theta1, theta2)
    
    # L1 constraint (diamond)
    l1_constraint = np.abs(Theta1) + np.abs(Theta2) <= 1.5
    axes[1,0].contourf(Theta1, Theta2, l1_constraint.astype(int), levels=[0, 0.5, 1], 
                      colors=['white', 'lightblue'], alpha=0.7)
    axes[1,0].contour(Theta1, Theta2, l1_constraint.astype(int), levels=[0.5], 
                     colors=['blue'], linewidths=3)
    axes[1,0].set_xlabel('θ₁')
    axes[1,0].set_ylabel('θ₂')
    axes[1,0].set_title('L₁ Regularization Constraint (Diamond)', fontsize=12, fontweight='bold')
    axes[1,0].grid(True, alpha=0.3)
    axes[1,0].set_aspect('equal')
    
    # L2 constraint (circle)
    l2_constraint = Theta1**2 + Theta2**2 <= 1.5**2
    axes[1,1].contourf(Theta1, Theta2, l2_constraint.astype(int), levels=[0, 0.5, 1], 
                      colors=['white', 'lightcoral'], alpha=0.7)
    axes[1,1].contour(Theta1, Theta2, l2_constraint.astype(int), levels=[0.5], 
                     colors=['red'], linewidths=3)
    axes[1,1].set_xlabel('θ₁')
    axes[1,1].set_ylabel('θ₂')
    axes[1,1].set_title('L₂ Regularization Constraint (Circle)', fontsize=12, fontweight='bold')
    axes[1,1].grid(True, alpha=0.3)
    axes[1,1].set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig('regularization_visualization.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_neural_network_architecture():
    """Create neural network architecture diagram"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # Simple feedforward network
    layers = [3, 4, 4, 2]  # Input, hidden1, hidden2, output
    layer_names = ['Input\nLayer', 'Hidden\nLayer 1', 'Hidden\nLayer 2', 'Output\nLayer']
    
    # Node positions
    max_nodes = max(layers)
    x_positions = np.arange(len(layers))
    
    for i, (num_nodes, x_pos, name) in enumerate(zip(layers, x_positions, layer_names)):
        y_positions = np.linspace(0, max_nodes-1, num_nodes) - (max_nodes-1)/2
        
        # Draw nodes
        for j, y_pos in enumerate(y_positions):
            if i == 0:  # Input layer
                color = 'lightblue'
            elif i == len(layers)-1:  # Output layer
                color = 'lightcoral'
            else:  # Hidden layers
                color = 'lightgreen'
                
            circle = plt.Circle((x_pos, y_pos), 0.15, color=color, ec='black', linewidth=2)
            ax1.add_patch(circle)
            
            # Add node labels for input and output
            if i == 0:
                ax1.text(x_pos-0.3, y_pos, f'x₁', ha='center', va='center', fontsize=10)
            elif i == len(layers)-1:
                ax1.text(x_pos+0.3, y_pos, f'ŷ₁', ha='center', va='center', fontsize=10)
        
        # Draw connections to next layer
        if i < len(layers) - 1:
            next_y_positions = np.linspace(0, max_nodes-1, layers[i+1]) - (max_nodes-1)/2
            for y1 in y_positions:
                for y2 in next_y_positions:
                    ax1.plot([x_pos+0.15, x_pos+0.85], [y1, y2], 'k-', alpha=0.3, linewidth=1)
        
        # Add layer names
        ax1.text(x_pos, -2.5, name, ha='center', va='center', fontsize=11, fontweight='bold')
    
    ax1.set_xlim(-0.5, len(layers)-0.5)
    ax1.set_ylim(-3, 2)
    ax1.set_aspect('equal')
    ax1.axis('off')
    ax1.set_title('Feedforward Neural Network Architecture', fontsize=14, fontweight='bold', y=0.95)
    
    # Activation functions comparison
    x = np.linspace(-5, 5, 1000)
    
    # Different activation functions
    sigmoid = 1 / (1 + np.exp(-x))
    tanh = np.tanh(x)
    relu = np.maximum(0, x)
    leaky_relu = np.where(x > 0, x, 0.1 * x)
    
    ax2.plot(x, sigmoid, 'b-', linewidth=2, label='Sigmoid: σ(x) = 1/(1+e⁻ˣ)')
    ax2.plot(x, tanh, 'r-', linewidth=2, label='Tanh: tanh(x)')
    ax2.plot(x, relu, 'g-', linewidth=2, label='ReLU: max(0,x)')
    ax2.plot(x, leaky_relu, 'm-', linewidth=2, label='Leaky ReLU: max(0.1x,x)')
    
    ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax2.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    ax2.set_xlabel('Input (x)', fontsize=12)
    ax2.set_ylabel('Output f(x)', fontsize=12)
    ax2.set_title('Activation Functions Comparison', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(-5, 5)
    ax2.set_ylim(-2, 5)
    
    plt.tight_layout()
    plt.savefig('neural_network_architecture.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_cnn_visualization():
    """Create CNN convolution operation visualization"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Input feature map
    input_map = np.random.rand(6, 6)
    im1 = axes[0,0].imshow(input_map, cmap='Blues', alpha=0.8)
    axes[0,0].set_title('Input Feature Map (6×6)', fontsize=12, fontweight='bold')
    
    # Add grid
    for i in range(7):
        axes[0,0].axhline(i-0.5, color='black', linewidth=1)
        axes[0,0].axvline(i-0.5, color='black', linewidth=1)
    
    # Add numbers
    for i in range(6):
        for j in range(6):
            axes[0,0].text(j, i, f'{input_map[i,j]:.1f}', ha='center', va='center', fontsize=8)
    
    axes[0,0].set_xticks([])
    axes[0,0].set_yticks([])
    
    # Kernel/Filter
    kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])
    im2 = axes[0,1].imshow(kernel, cmap='RdBu', alpha=0.8, vmin=-1, vmax=1)
    axes[0,1].set_title('Convolution Kernel (3×3)', fontsize=12, fontweight='bold')
    
    # Add grid for kernel
    for i in range(4):
        axes[0,1].axhline(i-0.5, color='black', linewidth=2)
        axes[0,1].axvline(i-0.5, color='black', linewidth=2)
    
    # Add kernel values
    for i in range(3):
        for j in range(3):
            axes[0,1].text(j, i, f'{kernel[i,j]}', ha='center', va='center', 
                          fontsize=12, fontweight='bold')
    
    axes[0,1].set_xticks([])
    axes[0,1].set_yticks([])
    
    # Output feature map (convolution result)
    output_map = np.random.rand(4, 4) * 2 - 1  # Random values between -1 and 1
    im3 = axes[1,0].imshow(output_map, cmap='RdBu', alpha=0.8, vmin=-1, vmax=1)
    axes[1,0].set_title('Output Feature Map (4×4)', fontsize=12, fontweight='bold')
    
    # Add grid for output
    for i in range(5):
        axes[1,0].axhline(i-0.5, color='black', linewidth=1)
        axes[1,0].axvline(i-0.5, color='black', linewidth=1)
    
    # Add output values
    for i in range(4):
        for j in range(4):
            axes[1,0].text(j, i, f'{output_map[i,j]:.1f}', ha='center', va='center', fontsize=8)
    
    axes[1,0].set_xticks([])
    axes[1,0].set_yticks([])
    
    # CNN Architecture pipeline
    axes[1,1].text(0.5, 0.9, 'CNN Architecture Pipeline', ha='center', va='center', 
                  fontsize=14, fontweight='bold', transform=axes[1,1].transAxes)
    
    # Pipeline stages
    stages = ['Input\n28×28×1', 'Conv1\n24×24×32', 'Pool1\n12×12×32', 
              'Conv2\n8×8×64', 'Pool2\n4×4×64', 'FC\n128', 'Output\n10']
    
    x_positions = np.linspace(0.1, 0.9, len(stages))
    y_position = 0.5
    
    for i, (stage, x_pos) in enumerate(zip(stages, x_positions)):
        # Draw boxes
        if 'Input' in stage:
            color = 'lightblue'
        elif 'Conv' in stage:
            color = 'lightgreen'
        elif 'Pool' in stage:
            color = 'lightyellow'
        elif 'FC' in stage:
            color = 'lightcoral'
        else:  # Output
            color = 'lightpink'
        
        bbox = FancyBboxPatch((x_pos-0.06, y_position-0.1), 0.12, 0.2, 
                             boxstyle="round,pad=0.01", facecolor=color, 
                             edgecolor='black', linewidth=1)
        axes[1,1].add_patch(bbox)
        
        axes[1,1].text(x_pos, y_position, stage, ha='center', va='center', 
                      fontsize=9, fontweight='bold')
        
        # Draw arrows
        if i < len(stages) - 1:
            axes[1,1].arrow(x_pos+0.06, y_position, 0.07, 0, head_width=0.02, 
                           head_length=0.01, fc='black', ec='black')
    
    axes[1,1].set_xlim(0, 1)
    axes[1,1].set_ylim(0, 1)
    axes[1,1].axis('off')
    
    plt.tight_layout()
    plt.savefig('cnn_visualization.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_reinforcement_learning_diagram():
    """Create reinforcement learning environment diagram"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # RL Agent-Environment Loop
    # Agent box
    agent_box = FancyBboxPatch((0.2, 0.6), 0.25, 0.2, boxstyle="round,pad=0.02", 
                              facecolor='lightblue', edgecolor='black', linewidth=2)
    ax1.add_patch(agent_box)
    ax1.text(0.325, 0.7, 'Agent', ha='center', va='center', fontsize=14, fontweight='bold')
    
    # Environment box
    env_box = FancyBboxPatch((0.55, 0.6), 0.25, 0.2, boxstyle="round,pad=0.02", 
                            facecolor='lightgreen', edgecolor='black', linewidth=2)
    ax1.add_patch(env_box)
    ax1.text(0.675, 0.7, 'Environment', ha='center', va='center', fontsize=14, fontweight='bold')
    
    # Action arrow
    ax1.arrow(0.45, 0.75, 0.08, 0, head_width=0.02, head_length=0.015, 
             fc='red', ec='red', linewidth=2)
    ax1.text(0.5, 0.78, 'Action (aₜ)', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # State and Reward arrows
    ax1.arrow(0.55, 0.65, -0.08, 0, head_width=0.02, head_length=0.015, 
             fc='blue', ec='blue', linewidth=2)
    ax1.text(0.5, 0.68, 'State (sₜ₊₁)', ha='center', va='top', fontsize=11, fontweight='bold')
    
    ax1.arrow(0.55, 0.6, -0.08, 0, head_width=0.02, head_length=0.015, 
             fc='green', ec='green', linewidth=2)
    ax1.text(0.5, 0.57, 'Reward (rₜ₊₁)', ha='center', va='top', fontsize=11, fontweight='bold')
    
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0.4, 1)
    ax1.set_title('Reinforcement Learning Loop', fontsize=16, fontweight='bold')
    ax1.axis('off')
    
    # Add time step notation
    ax1.text(0.5, 0.45, 'Time step: t → t+1', ha='center', va='center', 
            fontsize=12, style='italic')
    
    # Q-Learning Update Visualization
    # Create Q-table
    states = ['S₁', 'S₂', 'S₃', 'S₄']
    actions = ['A₁', 'A₂', 'A₃']
    
    q_values = np.array([[0.8, 0.6, 0.2],
                        [0.4, 0.9, 0.7],
                        [0.3, 0.1, 0.8],
                        [0.6, 0.5, 0.4]])
    
    im = ax2.imshow(q_values, cmap='RdYlGn', alpha=0.8, vmin=0, vmax=1)
    
    # Add Q-values text
    for i in range(len(states)):
        for j in range(len(actions)):
            ax2.text(j, i, f'{q_values[i,j]:.1f}', ha='center', va='center', 
                    fontsize=12, fontweight='bold')
    
    ax2.set_xticks(range(len(actions)))
    ax2.set_yticks(range(len(states)))
    ax2.set_xticklabels(actions, fontsize=12)
    ax2.set_yticklabels(states, fontsize=12)
    ax2.set_xlabel('Actions', fontsize=12, fontweight='bold')
    ax2.set_ylabel('States', fontsize=12, fontweight='bold')
    ax2.set_title('Q-Table (State-Action Values)', fontsize=14, fontweight='bold')
    
    # Add grid
    for i in range(len(states)+1):
        ax2.axhline(i-0.5, color='black', linewidth=1)
    for j in range(len(actions)+1):
        ax2.axvline(j-0.5, color='black', linewidth=1)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax2, shrink=0.8)
    cbar.set_label('Q-Value', fontsize=12, fontweight='bold')
    
    # Highlight best actions
    best_actions = np.argmax(q_values, axis=1)
    for i, j in enumerate(best_actions):
        rect = patches.Rectangle((j-0.4, i-0.4), 0.8, 0.8, linewidth=3, 
                               edgecolor='red', facecolor='none')
        ax2.add_patch(rect)
    
    plt.tight_layout()
    plt.savefig('reinforcement_learning_diagram.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Generate all visualizations"""
    print("🎨 Generating ML Algorithm Visualizations...")
    
    # Create output directory if it doesn't exist
    Path("ml_visualizations").mkdir(exist_ok=True)
    
    # Generate all visualizations
    create_sigmoid_visualization()
    print("✅ Created sigmoid and log loss visualization")
    
    create_gradient_descent_visualization()
    print("✅ Created gradient descent visualization")
    
    create_regularization_visualization()
    print("✅ Created regularization visualization")
    
    create_neural_network_architecture()
    print("✅ Created neural network architecture")
    
    create_cnn_visualization()
    print("✅ Created CNN visualization")
    
    create_reinforcement_learning_diagram()
    print("✅ Created reinforcement learning diagram")
    
    print("\n🎉 All visualizations generated successfully!")
    print("📁 Files created:")
    print("   - sigmoid_and_logloss.png")
    print("   - gradient_descent_visualization.png")
    print("   - regularization_visualization.png")
    print("   - neural_network_architecture.png")
    print("   - cnn_visualization.png")
    print("   - reinforcement_learning_diagram.png")

if __name__ == "__main__":
    main()