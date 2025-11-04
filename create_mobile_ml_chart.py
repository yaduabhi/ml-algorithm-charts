#!/usr/bin/env python3
"""
Create a mobile-optimized ML algorithms chart with watermarking
Designed for smartphone and tablet viewing with proper attribution
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import seaborn as sns
from datetime import datetime

# Mobile-optimized settings
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 12
plt.style.use('default')

def create_mobile_ml_chart():
    """Create A4-sized vertical layout chart"""
    
    # A4 portrait format (8.27" x 11.69")
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor('#f8f9fa')
    
    # Color scheme optimized for mobile screens
    colors = {
        'primary': '#2E86AB',      # Ocean blue
        'secondary': '#A23B72',    # Deep magenta  
        'accent': '#F18F01',       # Warm orange
        'success': '#C73E1D',      # Deep red
        'background': '#ffffff',   # Pure white
        'text': '#2c3e50',        # Dark slate
        'light': '#ecf0f1',       # Light gray
        'watermark': '#bdc3c7'    # Light gray for watermark
    }
    
    # Main title with attribution - A4 optimized
    fig.suptitle('Machine Learning Algorithms\nComprehensive Reference Guide', 
                fontsize=18, fontweight='bold', y=0.98, color=colors['text'])
    
    # Create vertical layout grid for A4 format (single column, multiple rows)
    gs = fig.add_gridspec(12, 1, height_ratios=[0.8, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.6, 0.5],
                         hspace=0.4, top=0.95, bottom=0.04, left=0.08, right=0.92)
    
    # Header section with book attribution
    ax_header = fig.add_subplot(gs[0])
    create_header_section(ax_header, colors)
    
    # Algorithm sections (mobile-optimized single column)
    sections = [
        ('Linear Regression', create_mobile_linear_regression),
        ('Logistic Regression', create_mobile_logistic_regression),
        ('Regularization (Ridge/Lasso)', create_mobile_regularization),
        ('Neural Networks', create_mobile_neural_networks),
        ('Gradient Descent', create_mobile_gradient_descent),
        ('Convolutional Networks', create_mobile_cnn),
        ('LSTM Networks', create_mobile_lstm),
        ('Attention Mechanism', create_mobile_attention),
        ('Reinforcement Learning', create_mobile_rl)
    ]
    
    for i, (title, func) in enumerate(sections, 1):
        ax = fig.add_subplot(gs[i])
        func(ax, colors, title)
    
    # Summary section
    ax_summary = fig.add_subplot(gs[10])
    create_mobile_summary(ax_summary, colors)
    
    # Footer with watermark and attribution
    ax_footer = fig.add_subplot(gs[11])
    create_footer_with_watermark(ax_footer, colors)
    
    # Save chart versions
    plt.savefig('ml_algorithms_a4_copyright.png', dpi=300, 
                bbox_inches='tight', facecolor='#f8f9fa', edgecolor='none')
    try:
        plt.savefig('ml_algorithms_a4_copyright.pdf', dpi=300, 
                    bbox_inches='tight', facecolor='#f8f9fa', edgecolor='none')
    except PermissionError:
        print("⚠️  PDF file may be open - PNG version created successfully")
    plt.close()

def create_header_section(ax, colors):
    """Create header with book attribution"""
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['primary'], alpha=0.1))
    
    # Book reference
    ax.text(0.5, 0.7, 'Based on "Hands-On Machine Learning"', 
           transform=ax.transAxes, fontsize=14, fontweight='bold',
           ha='center', va='center', color=colors['primary'])
    
    ax.text(0.5, 0.3, 'by Aurélien Géron (O\'Reilly Media)', 
           transform=ax.transAxes, fontsize=11, style='italic',
           ha='center', va='center', color=colors['text'])
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_mobile_section_base(ax, colors, title, color_key='primary'):
    """Create standardized mobile section layout"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors[color_key], alpha=0.08))
    
    # Title bar
    ax.add_patch(Rectangle((0, 0.85), 1, 0.15, transform=ax.transAxes, 
                          facecolor=colors[color_key], alpha=0.2))
    
    # Title
    ax.text(0.5, 0.9, title, transform=ax.transAxes, fontsize=13, 
            fontweight='bold', ha='center', va='center', color=colors['primary'])
    
    return ax

def create_mobile_linear_regression(ax, colors, title):
    """Mobile-optimized Linear Regression section"""
    create_mobile_section_base(ax, colors, title, 'primary')
    
    # Formulas - optimized for mobile reading
    formulas = [
        r'Model: $\hat{y} = \theta^T x$',
        r'Cost: $MSE = \frac{1}{m}\sum(\hat{y}^{(i)} - y^{(i)})^2$',
        r'Solution: $\theta = (X^TX)^{-1}X^Ty$'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.7 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=9, ha='left', va='center', color=colors['text'])
    
    # Simple mobile-friendly visualization
    x = np.linspace(0, 1, 30)
    y = 0.3 + 0.4*x + 0.05*np.random.randn(30)
    y_pred = 0.3 + 0.4*x
    
    # Create mini plot area
    plot_area = [0.55, 0.15, 0.4, 0.6]
    ax.scatter([0.55 + 0.4*xi for xi in x], [0.15 + 0.6*yi for yi in (y-0.3)/0.4], 
              s=15, alpha=0.7, color=colors['primary'], transform=ax.transAxes)
    ax.plot([0.55 + 0.4*xi for xi in x], [0.15 + 0.6*yi for yi in (y_pred-0.3)/0.4], 
           color=colors['accent'], linewidth=2, transform=ax.transAxes)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_mobile_logistic_regression(ax, colors, title):
    """Mobile-optimized Logistic Regression section"""
    create_mobile_section_base(ax, colors, title, 'secondary')
    
    # Formulas
    formulas = [
        r'Sigmoid: $\sigma(z) = \frac{1}{1+e^{-z}}$',
        r'Probability: $p = \sigma(\theta^T x)$',
        r'Cost: $-\frac{1}{m}\sum[y\log(p) + (1-y)\log(1-p)]$'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.7 - i*0.12, formula, transform=ax.transAxes, 
               fontsize=10, ha='left', va='center', color=colors['text'])
    
    # Sigmoid curve visualization
    z = np.linspace(-4, 4, 100)
    sigmoid = 1 / (1 + np.exp(-z))
    
    # Normalize for mobile display
    z_norm = (z + 4) / 8
    sigmoid_norm = sigmoid
    
    # Plot sigmoid curve
    for i in range(len(z_norm)-1):
        x_start, x_end = 0.55 + 0.35*z_norm[i], 0.55 + 0.35*z_norm[i+1]
        y_start, y_end = 0.2 + 0.4*sigmoid_norm[i], 0.2 + 0.4*sigmoid_norm[i+1]
        ax.plot([x_start, x_end], [y_start, y_end], 
               color=colors['secondary'], linewidth=2, transform=ax.transAxes)
    
    # Decision boundary line
    ax.plot([0.725, 0.725], [0.2, 0.6], '--', 
           color=colors['accent'], linewidth=2, alpha=0.7, transform=ax.transAxes)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_mobile_regularization(ax, colors, title):
    """Mobile-optimized Regularization section"""
    create_mobile_section_base(ax, colors, title, 'accent')
    
    # Formulas - compact for mobile
    formulas = [
        r'Ridge: $J = MSE + \frac{\alpha}{2}\sum\theta_i^2$ (L2)',
        r'Lasso: $J = MSE + \alpha\sum|\theta_i|$ (L1)',
        r'Prevents overfitting by constraining weights'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.7 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=10, ha='left', va='center', color=colors['text'])
    
    # L1 vs L2 constraint visualization (simplified for mobile)
    # L2 circle
    theta = np.linspace(0, 2*np.pi, 50)
    circle_x = 0.75 + 0.08*np.cos(theta)
    circle_y = 0.35 + 0.08*np.sin(theta)
    ax.plot(circle_x, circle_y, color=colors['primary'], linewidth=2, 
           label='L2 (Ridge)', transform=ax.transAxes)
    
    # L1 diamond
    diamond_x = [0.75, 0.83, 0.75, 0.67, 0.75]
    diamond_y = [0.43, 0.35, 0.27, 0.35, 0.43]
    ax.plot(diamond_x, diamond_y, color=colors['secondary'], linewidth=2, 
           label='L1 (Lasso)', transform=ax.transAxes)
    
    ax.text(0.6, 0.45, 'L2', transform=ax.transAxes, fontsize=10, 
           color=colors['primary'], fontweight='bold')
    ax.text(0.6, 0.25, 'L1', transform=ax.transAxes, fontsize=10, 
           color=colors['secondary'], fontweight='bold')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_mobile_neural_networks(ax, colors, title):
    """Mobile-optimized Neural Networks section"""
    create_mobile_section_base(ax, colors, title, 'success')
    
    # Formulas
    formulas = [
        r'Forward: $z^{[l]} = W^{[l]}a^{[l-1]} + b^{[l]}$',
        r'Activation: $a^{[l]} = g(z^{[l]})$',
        r'ReLU: $g(z) = \max(0,z)$'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.7 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=10, ha='left', va='center', color=colors['text'])
    
    # Simple network diagram for mobile
    layers = [2, 3, 1]
    x_positions = [0.6, 0.75, 0.9]
    
    for i, (n_nodes, x_pos) in enumerate(zip(layers, x_positions)):
        y_positions = np.linspace(0.2, 0.6, n_nodes)
        
        for y_pos in y_positions:
            circle = plt.Circle((x_pos, y_pos), 0.025, color=colors['success'], 
                               alpha=0.8, transform=ax.transAxes)
            ax.add_patch(circle)
            
        # Draw connections
        if i < len(layers) - 1:
            next_y_positions = np.linspace(0.2, 0.6, layers[i+1])
            for y1 in y_positions:
                for y2 in next_y_positions:
                    ax.plot([x_pos, x_positions[i+1]], [y1, y2], 'k-', 
                           alpha=0.3, linewidth=0.8, transform=ax.transAxes)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_mobile_gradient_descent(ax, colors, title):
    """Mobile-optimized Gradient Descent section"""
    create_mobile_section_base(ax, colors, title, 'primary')
    
    # Formulas
    formulas = [
        r'Update: $\theta_{new} = \theta - \eta\nabla J(\theta)$',
        r'Learning rate: $\eta$ (critical hyperparameter)',
        r'Iteratively minimizes cost function'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.7 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=10, ha='left', va='center', color=colors['text'])
    
    # Cost function with GD path
    theta = np.linspace(0, 1, 50)
    cost = (theta - 0.7)**2 + 0.2
    
    # Normalize and plot
    cost_norm = (cost - 0.2) / 0.25
    
    for i in range(len(theta)-1):
        x_start, x_end = 0.55 + 0.35*theta[i], 0.55 + 0.35*theta[i+1]
        y_start, y_end = 0.15 + 0.5*cost_norm[i], 0.15 + 0.5*cost_norm[i+1]
        ax.plot([x_start, x_end], [y_start, y_end], 
               color=colors['primary'], linewidth=2, transform=ax.transAxes)
    
    # GD path points
    gd_points_x = [0.55 + 0.35*0.9, 0.55 + 0.35*0.8, 0.55 + 0.35*0.72]
    gd_points_y = [0.15 + 0.5*((0.9-0.7)**2)/0.25, 0.15 + 0.5*((0.8-0.7)**2)/0.25, 0.15 + 0.5*((0.72-0.7)**2)/0.25]
    
    ax.plot(gd_points_x, gd_points_y, 'ro-', markersize=4, linewidth=2, 
           color=colors['accent'], transform=ax.transAxes)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_mobile_cnn(ax, colors, title):
    """Mobile-optimized CNN section"""
    create_mobile_section_base(ax, colors, title, 'secondary')
    
    # Formulas
    formulas = [
        r'Conv: $z_{i,j} = \sum_{u,v} x_{i+u,j+v} \cdot w_{u,v}$',
        r'Pipeline: Input → Conv → Pool → FC',
        r'Detects spatial patterns & features'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.7 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=10, ha='left', va='center', color=colors['text'])
    
    # Simplified convolution visualization for mobile
    # Input feature map
    for i in range(3):
        for j in range(3):
            rect = Rectangle((0.55 + i*0.04, 0.4 + j*0.04), 0.035, 0.035, 
                           facecolor=colors['light'], edgecolor=colors['secondary'], 
                           transform=ax.transAxes)
            ax.add_patch(rect)
    
    # Kernel
    for i in range(2):
        for j in range(2):
            rect = Rectangle((0.7 + i*0.04, 0.4 + j*0.04), 0.035, 0.035, 
                           facecolor=colors['secondary'], alpha=0.7, edgecolor='black',
                           transform=ax.transAxes)
            ax.add_patch(rect)
    
    # Output
    for i in range(2):
        for j in range(2):
            rect = Rectangle((0.85 + i*0.04, 0.4 + j*0.04), 0.035, 0.035, 
                           facecolor=colors['accent'], alpha=0.8, edgecolor='black',
                           transform=ax.transAxes)
            ax.add_patch(rect)
    
    # Labels
    ax.text(0.59, 0.35, 'Input', transform=ax.transAxes, fontsize=8, ha='center')
    ax.text(0.74, 0.35, 'Kernel', transform=ax.transAxes, fontsize=8, ha='center')
    ax.text(0.89, 0.35, 'Output', transform=ax.transAxes, fontsize=8, ha='center')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_mobile_lstm(ax, colors, title):
    """Mobile-optimized LSTM section"""
    create_mobile_section_base(ax, colors, title, 'accent')
    
    # Formulas
    formulas = [
        r'Cell: $c^{(t)} = f^{(t)} \cdot c^{(t-1)} + i^{(t)} \cdot g^{(t)}$',
        r'Gates: Forget (f), Input (i), Output (o)',
        r'Handles long-term dependencies'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.7 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=9, ha='left', va='center', color=colors['text'])
    
    # Simplified LSTM cell for mobile
    # Cell state line
    ax.plot([0.6, 0.9], [0.4, 0.4], 'k-', linewidth=3, transform=ax.transAxes)
    
    # Gates
    gates = ['f', 'i', 'o']
    gate_x = [0.65, 0.75, 0.85]
    
    for gate, x_pos in zip(gates, gate_x):
        rect = Rectangle((x_pos-0.02, 0.36), 0.04, 0.08, 
                        facecolor=colors['accent'], alpha=0.7, edgecolor='black',
                        transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(x_pos, 0.4, gate, transform=ax.transAxes, ha='center', 
               va='center', fontsize=10, fontweight='bold')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_mobile_attention(ax, colors, title):
    """Mobile-optimized Attention section"""
    create_mobile_section_base(ax, colors, title, 'success')
    
    # Formulas
    formulas = [
        r'Attention: $\text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$',
        r'Q: Query, K: Key, V: Value matrices',
        r'Focus mechanism for Transformers'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.7 - i*0.15, formula, transform=ax.transAxes, 
               fontsize=10, ha='left', va='center', color=colors['text'])
    
    # Attention matrix visualization (simplified)
    attention_matrix = np.array([[0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]])
    
    # Draw simplified attention heatmap
    for i in range(3):
        for j in range(3):
            alpha_val = attention_matrix[i, j]
            rect = Rectangle((0.65 + j*0.08, 0.45 - i*0.08), 0.07, 0.07, 
                           facecolor=colors['success'], alpha=alpha_val, 
                           edgecolor='black', linewidth=0.5, transform=ax.transAxes)
            ax.add_patch(rect)
            ax.text(0.685 + j*0.08, 0.485 - i*0.08, f'{alpha_val:.1f}', 
                   transform=ax.transAxes, ha='center', va='center', 
                   fontsize=8, fontweight='bold')
    
    ax.text(0.75, 0.55, 'Attention\nWeights', transform=ax.transAxes, 
           ha='center', va='center', fontsize=9, fontweight='bold')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_mobile_rl(ax, colors, title):
    """Mobile-optimized Reinforcement Learning section"""
    create_mobile_section_base(ax, colors, title, 'primary')
    
    # Formulas
    formulas = [
        r'Bellman: $V^*(s) = \max_a \sum_{s^{\prime}} T[R + \gamma V^*(s^{\prime})]$',
        r'Q-Learning: $Q(s,a) \leftarrow \alpha[r + \gamma \max Q(s^{\prime},a^{\prime})]$',
        r'Learn through trial and error'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.05, 0.7 - i*0.12, formula, transform=ax.transAxes, 
               fontsize=9, ha='left', va='center', color=colors['text'])
    
    # Agent-Environment loop (mobile-friendly)
    # Agent
    agent_rect = Rectangle((0.6, 0.45), 0.15, 0.1, facecolor=colors['light'], 
                          edgecolor=colors['primary'], linewidth=2, transform=ax.transAxes)
    ax.add_patch(agent_rect)
    ax.text(0.675, 0.5, 'Agent', transform=ax.transAxes, ha='center', 
           va='center', fontsize=9, fontweight='bold')
    
    # Environment
    env_rect = Rectangle((0.8, 0.45), 0.15, 0.1, facecolor=colors['light'], 
                        edgecolor=colors['success'], linewidth=2, transform=ax.transAxes)
    ax.add_patch(env_rect)
    ax.text(0.875, 0.5, 'Env', transform=ax.transAxes, ha='center', 
           va='center', fontsize=9, fontweight='bold')
    
    # Arrows
    ax.annotate('', xy=(0.8, 0.52), xytext=(0.75, 0.52), 
               arrowprops=dict(arrowstyle='->', color=colors['accent'], lw=2),
               transform=ax.transAxes)
    ax.annotate('', xy=(0.75, 0.48), xytext=(0.8, 0.48), 
               arrowprops=dict(arrowstyle='->', color=colors['secondary'], lw=2),
               transform=ax.transAxes)
    
    ax.text(0.775, 0.54, 'Action', transform=ax.transAxes, ha='center', fontsize=7)
    ax.text(0.775, 0.42, 'Reward', transform=ax.transAxes, ha='center', fontsize=7)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_mobile_summary(ax, colors):
    """Mobile-optimized summary section"""
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['light'], alpha=0.5))
    
    ax.text(0.5, 0.8, 'Quick Algorithm Guide', 
           transform=ax.transAxes, fontsize=14, fontweight='bold', 
           ha='center', va='center', color=colors['text'])
    
    # Compact algorithm guide for mobile
    guide_text = [
        '• Linear/Logistic: Simple, fast, interpretable',
        '• Neural Networks: Complex patterns, universal approximators',
        '• CNNs: Image processing, spatial pattern detection',
        '• LSTMs: Sequential data, time series, language',
        '• Attention: Focus mechanism, state-of-the-art NLP',
        '• Reinforcement: Decision making, game playing, robotics'
    ]
    
    for i, text in enumerate(guide_text):
        ax.text(0.05, 0.65 - i*0.08, text, transform=ax.transAxes, 
               fontsize=10, ha='left', va='center', color=colors['text'])
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_footer_with_watermark(ax, colors):
    """Create footer with copyright information"""
    # Clean background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['light'], alpha=0.2))
    
    # Clear copyright statement
    ax.text(0.5, 0.85, '© 2025 Abhishek Kumar. All Rights Reserved.', 
           transform=ax.transAxes, fontsize=11, fontweight='bold', 
           ha='center', va='center', color=colors['text'])
    
    ax.text(0.5, 0.7, 'This work is the exclusive property of Abhishek Kumar', 
           transform=ax.transAxes, fontsize=9, 
           ha='center', va='center', color=colors['text'])
    
    # Attribution to source material
    ax.text(0.5, 0.45, 'Educational content based on "Hands-On Machine Learning" by Aurélien Géron', 
           transform=ax.transAxes, fontsize=8, style='italic',
           ha='center', va='center', color=colors['text'], alpha=0.8)
    
    # Date and usage
    current_date = datetime.now().strftime("%B %Y")
    ax.text(0.5, 0.25, f'Created {current_date} • For Educational Purpose', 
           transform=ax.transAxes, fontsize=8, 
           ha='center', va='center', color=colors['text'], alpha=0.7)
    
    ax.text(0.5, 0.1, 'Unauthorized reproduction or distribution is prohibited', 
           transform=ax.transAxes, fontsize=7, 
           ha='center', va='center', color=colors['text'], alpha=0.6)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def main():
    """Generate mobile-optimized ML chart with watermarking"""
    print("� Creating A4-sized ML algorithms chart...")
    print("©️ Adding copyright statement for Abhishek Kumar")
    print("📚 Based on Hands-On Machine Learning book")
    
    create_mobile_ml_chart()
    
    print("✅ Chart created successfully!")
    print("📁 Files generated:")
    print("   - ml_algorithms_a4_copyright.png (High resolution)")
    print("   - ml_algorithms_a4_copyright.pdf (A4 format)")
    print("� Format: A4 portrait with proper spacing")
    print("©️ Copyright: All rights reserved to Abhishek Kumar")
    print("📖 Perfect for printing and digital viewing")

if __name__ == "__main__":
    main()