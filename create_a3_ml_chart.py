#!/usr/bin/env python3
"""
Create a comprehensive A3-sized chart combining all ML algorithm visualizations
with mathematical formulas and explanations in a professional poster format
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import seaborn as sns
from PIL import Image
import io
from pathlib import Path

# Set up the figure for A3 size (420mm x 297mm = 16.54" x 11.69")
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10
plt.style.use('default')

def create_comprehensive_ml_chart():
    """Create comprehensive A3 chart with all ML algorithms and visualizations"""
    
    # Create A3 figure (landscape orientation)
    fig = plt.figure(figsize=(16.54, 11.69))
    fig.patch.set_facecolor('white')
    
    # Create title
    fig.suptitle('Machine Learning Algorithms: Mathematical Foundations & Visualizations', 
                fontsize=24, fontweight='bold', y=0.97)
    fig.text(0.5, 0.94, 'Comprehensive Reference Chart - Supervised Learning, Deep Learning & Reinforcement Learning',
             ha='center', fontsize=14, style='italic')
    
    # Define layout grid (4x3 for main content)
    gs = fig.add_gridspec(4, 6, height_ratios=[1.2, 1.2, 1.2, 1], 
                         width_ratios=[1, 1, 1, 1, 1, 1],
                         hspace=0.3, wspace=0.25,
                         top=0.92, bottom=0.08, left=0.05, right=0.95)
    
    # Color scheme
    colors = {
        'supervised': '#3498db',      # Blue
        'deep': '#e74c3c',           # Red
        'reinforcement': '#2ecc71',   # Green
        'optimization': '#9b59b6',    # Purple
        'background': '#f8f9fa',      # Light gray
        'text': '#2c3e50'            # Dark blue-gray
    }
    
    # Section 1: Linear Regression (Top Left)
    ax1 = fig.add_subplot(gs[0, 0:2])
    create_linear_regression_section(ax1, colors)
    
    # Section 2: Logistic Regression (Top Middle)
    ax2 = fig.add_subplot(gs[0, 2:4])
    create_logistic_regression_section(ax2, colors)
    
    # Section 3: Regularization (Top Right)
    ax3 = fig.add_subplot(gs[0, 4:6])
    create_regularization_section(ax3, colors)
    
    # Section 4: Neural Networks (Second Row Left)
    ax4 = fig.add_subplot(gs[1, 0:2])
    create_neural_network_section(ax4, colors)
    
    # Section 5: Gradient Descent (Second Row Middle)
    ax5 = fig.add_subplot(gs[1, 2:4])
    create_gradient_descent_section(ax5, colors)
    
    # Section 6: CNN (Second Row Right)
    ax6 = fig.add_subplot(gs[1, 4:6])
    create_cnn_section(ax6, colors)
    
    # Section 7: LSTM (Third Row Left)
    ax7 = fig.add_subplot(gs[2, 0:2])
    create_lstm_section(ax7, colors)
    
    # Section 8: Attention (Third Row Middle)
    ax8 = fig.add_subplot(gs[2, 2:4])
    create_attention_section(ax8, colors)
    
    # Section 9: Reinforcement Learning (Third Row Right)
    ax9 = fig.add_subplot(gs[2, 4:6])
    create_reinforcement_section(ax9, colors)
    
    # Section 10: Algorithm Comparison Summary (Bottom Full Width)
    ax10 = fig.add_subplot(gs[3, :])
    create_summary_section(ax10, colors)
    
    # Add legend and footer
    create_legend_and_footer(fig, colors)
    
    plt.savefig('ml_algorithms_a3_comprehensive_chart.png', dpi=300, 
                bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig('ml_algorithms_a3_comprehensive_chart.pdf', dpi=300, 
                bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()

def create_section_background(ax, color, title):
    """Create standardized section background with title"""
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=color, alpha=0.1, zorder=0))
    ax.text(0.5, 0.95, title, transform=ax.transAxes, fontsize=12, 
           fontweight='bold', ha='center', va='top')

def create_linear_regression_section(ax, colors):
    """Linear Regression section"""
    create_section_background(ax, colors['supervised'], 'Linear Regression')
    
    # Mathematical formulas
    formulas = [
        r'$\hat{y} = \theta^T x$',
        r'$MSE = \frac{1}{m}\sum_{i=1}^{m}(\hat{y}^{(i)} - y^{(i)})^2$',
        r'$\theta = (X^TX)^{-1}X^Ty$'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.8 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=10, ha='left', va='center')
    
    # Simple visualization
    x = np.linspace(0, 1, 50)
    y = 0.5 + 1.2*x + 0.1*np.random.randn(50)
    y_pred = 0.5 + 1.2*x
    
    ax.scatter(x, y, alpha=0.6, s=20, color=colors['supervised'])
    ax.plot(x, y_pred, 'r-', linewidth=2, label='Linear Fit')
    ax.set_xlabel('Feature (x)', fontsize=9)
    ax.set_ylabel('Target (y)', fontsize=9)
    ax.tick_params(labelsize=8)

def create_logistic_regression_section(ax, colors):
    """Logistic Regression section"""
    create_section_background(ax, colors['supervised'], 'Logistic Regression')
    
    # Mathematical formulas
    formulas = [
        r'$\sigma(z) = \frac{1}{1+e^{-z}}$',
        r'$p = \sigma(\theta^T x)$',
        r'$J = -\frac{1}{m}\sum[y\log(p) + (1-y)\log(1-p)]$'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.8 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=10, ha='left', va='center')
    
    # Sigmoid curve
    z = np.linspace(-6, 6, 100)
    sigmoid = 1 / (1 + np.exp(-z))
    
    ax.plot(z, sigmoid, color=colors['supervised'], linewidth=3)
    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.7)
    ax.set_xlabel('z = θᵀx', fontsize=9)
    ax.set_ylabel('σ(z)', fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_ylim(-0.1, 1.1)

def create_regularization_section(ax, colors):
    """Regularization section"""
    create_section_background(ax, colors['supervised'], 'Regularization')
    
    # Mathematical formulas
    formulas = [
        r'Ridge: $J = MSE + \frac{\alpha}{2}\sum\theta_i^2$',
        r'Lasso: $J = MSE + \alpha\sum|\theta_i|$',
        r'Elastic: $J = MSE + r\alpha\sum|\theta_i| + \frac{1-r}{2}\alpha\sum\theta_i^2$'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.8 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=9, ha='left', va='center')
    
    # L1 vs L2 constraint visualization
    theta = np.linspace(-1.5, 1.5, 100)
    
    # L2 (circle)
    circle_x = np.cos(np.linspace(0, 2*np.pi, 100))
    circle_y = np.sin(np.linspace(0, 2*np.pi, 100))
    ax.plot(circle_x, circle_y, 'b-', linewidth=2, label='L2 (Ridge)')
    
    # L1 (diamond)
    diamond_x = [0, 1, 0, -1, 0]
    diamond_y = [1, 0, -1, 0, 1]
    ax.plot(diamond_x, diamond_y, 'r-', linewidth=2, label='L1 (Lasso)')
    
    ax.set_xlabel('θ₁', fontsize=9)
    ax.set_ylabel('θ₂', fontsize=9)
    ax.legend(fontsize=8)
    ax.set_aspect('equal')
    ax.tick_params(labelsize=8)

def create_neural_network_section(ax, colors):
    """Neural Network section"""
    create_section_background(ax, colors['deep'], 'Neural Networks')
    
    # Mathematical formulas
    formulas = [
        r'$z^{[l]} = W^{[l]}a^{[l-1]} + b^{[l]}$',
        r'$a^{[l]} = g(z^{[l]})$',
        r'ReLU: $g(z) = \max(0,z)$'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.8 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=10, ha='left', va='center')
    
    # Simple network diagram
    layers = [2, 3, 1]
    x_positions = [0.2, 0.5, 0.8]
    
    for i, (n_nodes, x_pos) in enumerate(zip(layers, x_positions)):
        y_positions = np.linspace(0.2, 0.6, n_nodes)
        
        for y_pos in y_positions:
            circle = plt.Circle((x_pos, y_pos), 0.03, color=colors['deep'], 
                               transform=ax.transAxes)
            ax.add_patch(circle)
            
        # Draw connections
        if i < len(layers) - 1:
            next_y_positions = np.linspace(0.2, 0.6, layers[i+1])
            for y1 in y_positions:
                for y2 in next_y_positions:
                    ax.plot([x_pos, x_positions[i+1]], [y1, y2], 'k-', 
                           alpha=0.3, linewidth=1, transform=ax.transAxes)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_gradient_descent_section(ax, colors):
    """Gradient Descent section"""
    create_section_background(ax, colors['optimization'], 'Gradient Descent')
    
    # Mathematical formulas
    formulas = [
        r'$\theta_{new} = \theta - \eta\nabla J(\theta)$',
        r'$\nabla J = \frac{\partial J}{\partial \theta}$',
        r'Learning Rate: $\eta$'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.8 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=10, ha='left', va='center')
    
    # Cost function surface with gradient descent path
    theta = np.linspace(-2, 2, 100)
    cost = theta**2 + 1
    
    ax.plot(theta, cost, 'b-', linewidth=2, label='Cost Function')
    
    # Gradient descent path
    path_theta = [1.5, 1.2, 0.8, 0.4, 0.1, 0.01]
    path_cost = [t**2 + 1 for t in path_theta]
    
    ax.plot(path_theta, path_cost, 'ro-', linewidth=2, markersize=4, 
           label='GD Path')
    ax.set_xlabel('θ', fontsize=9)
    ax.set_ylabel('J(θ)', fontsize=9)
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=8)

def create_cnn_section(ax, colors):
    """CNN section"""
    create_section_background(ax, colors['deep'], 'Convolutional Neural Networks')
    
    # Mathematical formulas
    formulas = [
        r'$z_{i,j} = \sum_{u,v} x_{i+u,j+v} \cdot w_{u,v} + b$',
        r'Convolution $\rightarrow$ Pooling $\rightarrow$ FC',
        r'Feature Maps: Local → Global'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.8 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=9, ha='left', va='center')
    
    # Simple convolution visualization
    # Input feature map
    input_size = 4
    kernel_size = 2
    output_size = input_size - kernel_size + 1
    
    # Draw input
    for i in range(input_size):
        for j in range(input_size):
            rect = Rectangle((i*0.08, j*0.08), 0.07, 0.07, 
                           facecolor='lightblue', edgecolor='black', 
                           transform=ax.transAxes)
            ax.add_patch(rect)
    
    # Draw kernel
    for i in range(kernel_size):
        for j in range(kernel_size):
            rect = Rectangle((0.4 + i*0.08, 0.1 + j*0.08), 0.07, 0.07, 
                           facecolor='red', edgecolor='black', alpha=0.7,
                           transform=ax.transAxes)
            ax.add_patch(rect)
    
    # Draw output
    for i in range(output_size):
        for j in range(output_size):
            rect = Rectangle((0.7 + i*0.08, 0.1 + j*0.08), 0.07, 0.07, 
                           facecolor='lightgreen', edgecolor='black',
                           transform=ax.transAxes)
            ax.add_patch(rect)
    
    ax.text(0.15, 0.35, 'Input', transform=ax.transAxes, ha='center', fontsize=8)
    ax.text(0.47, 0.35, 'Kernel', transform=ax.transAxes, ha='center', fontsize=8)
    ax.text(0.77, 0.35, 'Output', transform=ax.transAxes, ha='center', fontsize=8)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_lstm_section(ax, colors):
    """LSTM section"""
    create_section_background(ax, colors['deep'], 'Long Short-Term Memory')
    
    # Mathematical formulas
    formulas = [
        r'$c^{(t)} = f^{(t)} \cdot c^{(t-1)} + i^{(t)} \cdot g^{(t)}$',
        r'Gates: Forget, Input, Output',
        r'$h^{(t)} = o^{(t)} \cdot \tanh(c^{(t)})$'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.8 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=9, ha='left', va='center')
    
    # LSTM cell diagram
    # Cell state line
    ax.plot([0.1, 0.9], [0.4, 0.4], 'k-', linewidth=3, transform=ax.transAxes)
    
    # Gates
    gates = ['f', 'i', 'o']
    gate_positions = [0.3, 0.5, 0.7]
    
    for gate, x_pos in zip(gates, gate_positions):
        # Gate box
        rect = Rectangle((x_pos-0.03, 0.35), 0.06, 0.1, 
                        facecolor='yellow', edgecolor='black',
                        transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(x_pos, 0.4, gate, transform=ax.transAxes, ha='center', 
               va='center', fontsize=10, fontweight='bold')
    
    # Input and output arrows
    ax.arrow(0.5, 0.2, 0, 0.1, head_width=0.02, head_length=0.02, 
            fc='blue', ec='blue', transform=ax.transAxes)
    ax.arrow(0.7, 0.45, 0, 0.1, head_width=0.02, head_length=0.02, 
            fc='red', ec='red', transform=ax.transAxes)
    
    ax.text(0.5, 0.15, 'Input', transform=ax.transAxes, ha='center', fontsize=8)
    ax.text(0.7, 0.6, 'Output', transform=ax.transAxes, ha='center', fontsize=8)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_attention_section(ax, colors):
    """Attention section"""
    create_section_background(ax, colors['deep'], 'Attention Mechanism')
    
    # Mathematical formulas
    formulas = [
        r'$Attention(Q,K,V) = softmax(\frac{QK^T}{\sqrt{d_k}})V$',
        r'Query, Key, Value matrices',
        r'Self-Attention in Transformers'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.8 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=9, ha='left', va='center')
    
    # Attention weights visualization
    attention_weights = np.array([[0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]])
    
    im = ax.imshow(attention_weights, cmap='Blues', aspect='equal', 
                   extent=[0.3, 0.9, 0.1, 0.5], alpha=0.8)
    
    # Add text annotations
    for i in range(3):
        for j in range(3):
            ax.text(0.4 + j*0.2, 0.4 - i*0.13, f'{attention_weights[i,j]:.1f}', 
                   ha='center', va='center', fontsize=8, fontweight='bold')
    
    ax.text(0.6, 0.55, 'Attention Weights', transform=ax.transAxes, 
           ha='center', fontsize=9, fontweight='bold')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_reinforcement_section(ax, colors):
    """Reinforcement Learning section"""
    create_section_background(ax, colors['reinforcement'], 'Reinforcement Learning')
    
    # Mathematical formulas
    formulas = [
        r'Bellman: $V^*(s) = \max_a \sum_{s^{\prime}} T(s,a,s^{\prime})[R + \gamma V^*(s^{\prime})]$',
        r'Q-Learning: $Q(s,a) \leftarrow \alpha[r + \gamma \max_{a^{\prime}} Q(s^{\prime},a^{\prime})]$',
        r'Agent $\leftrightarrow$ Environment Loop'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.8 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=8, ha='left', va='center')
    
    # Agent-Environment loop
    # Agent
    agent_rect = Rectangle((0.15, 0.45), 0.2, 0.15, facecolor='lightblue', 
                          edgecolor='black', transform=ax.transAxes)
    ax.add_patch(agent_rect)
    ax.text(0.25, 0.525, 'Agent', transform=ax.transAxes, ha='center', 
           va='center', fontsize=9, fontweight='bold')
    
    # Environment
    env_rect = Rectangle((0.65, 0.45), 0.2, 0.15, facecolor='lightgreen', 
                        edgecolor='black', transform=ax.transAxes)
    ax.add_patch(env_rect)
    ax.text(0.75, 0.525, 'Env', transform=ax.transAxes, ha='center', 
           va='center', fontsize=9, fontweight='bold')
    
    # Arrows
    ax.arrow(0.35, 0.55, 0.28, 0, head_width=0.02, head_length=0.03, 
            fc='red', ec='red', transform=ax.transAxes)
    ax.arrow(0.65, 0.48, -0.28, 0, head_width=0.02, head_length=0.03, 
            fc='blue', ec='blue', transform=ax.transAxes)
    
    ax.text(0.5, 0.58, 'Action', transform=ax.transAxes, ha='center', fontsize=8)
    ax.text(0.5, 0.42, 'State, Reward', transform=ax.transAxes, ha='center', fontsize=8)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_summary_section(ax, colors):
    """Algorithm comparison summary"""
    ax.text(0.5, 0.9, 'Algorithm Comparison & Applications', 
           transform=ax.transAxes, fontsize=14, fontweight='bold', ha='center')
    
    # Create comparison table
    algorithms = [
        ['Linear Regression', 'Continuous prediction', 'Fast, interpretable', 'Housing prices, sales forecasting'],
        ['Logistic Regression', 'Binary classification', 'Probabilistic output', 'Email spam, medical diagnosis'],
        ['Neural Networks', 'Complex patterns', 'Universal approximator', 'Image recognition, NLP'],
        ['CNN', 'Spatial patterns', 'Translation invariant', 'Computer vision, medical imaging'],
        ['LSTM', 'Sequential data', 'Long-term memory', 'Time series, language modeling'],
        ['Reinforcement Learning', 'Decision making', 'Learn from interaction', 'Game playing, robotics']
    ]
    
    headers = ['Algorithm', 'Purpose', 'Key Strength', 'Applications']
    
    # Table headers
    x_positions = [0.02, 0.22, 0.42, 0.62]
    for i, header in enumerate(headers):
        ax.text(x_positions[i], 0.75, header, transform=ax.transAxes, 
               fontsize=11, fontweight='bold')
    
    # Table content
    for i, row in enumerate(algorithms):
        y_pos = 0.65 - i * 0.08
        for j, cell in enumerate(row):
            ax.text(x_positions[j], y_pos, cell, transform=ax.transAxes, 
                   fontsize=9, va='center')
    
    # Add horizontal lines
    for i in range(len(algorithms) + 2):
        y_pos = 0.78 - i * 0.08
        ax.plot([0.01, 0.99], [y_pos, y_pos], 'k-', alpha=0.3, 
               transform=ax.transAxes)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_legend_and_footer(fig, colors):
    """Add legend and footer information"""
    
    # Color legend
    legend_y = 0.06
    fig.text(0.05, legend_y, 'Color Coding:', fontsize=10, fontweight='bold')
    
    categories = [
        ('Supervised Learning', colors['supervised']),
        ('Deep Learning', colors['deep']),
        ('Optimization', colors['optimization']),
        ('Reinforcement Learning', colors['reinforcement'])
    ]
    
    x_start = 0.15
    for i, (label, color) in enumerate(categories):
        x_pos = x_start + i * 0.18
        # Color box - create a small axes for the rectangle
        rect_ax = fig.add_axes([x_pos, legend_y-0.005, 0.02, 0.015])
        rect_ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=color, alpha=0.7))
        rect_ax.set_xlim(0, 1)
        rect_ax.set_ylim(0, 1)
        rect_ax.axis('off')
        fig.text(x_pos + 0.025, legend_y, label, fontsize=9)
    
    # Footer
    fig.text(0.95, 0.02, 'Generated: November 2025 | ML Algorithms Reference Chart', 
            ha='right', fontsize=8, style='italic')
    fig.text(0.05, 0.02, 'Mathematical Foundations of Machine Learning', 
            ha='left', fontsize=8, style='italic')

def main():
    """Generate the comprehensive A3 chart"""
    print("🎨 Creating comprehensive A3 ML algorithms chart...")
    
    create_comprehensive_ml_chart()
    
    print("✅ A3 Chart created successfully!")
    print("📁 Files generated:")
    print("   - ml_algorithms_a3_comprehensive_chart.png (High resolution)")
    print("   - ml_algorithms_a3_comprehensive_chart.pdf (Vector format)")
    print("📏 Format: A3 landscape (16.54\" x 11.69\")")
    print("🖨️  Ready for printing or presentation use")

if __name__ == "__main__":
    main()