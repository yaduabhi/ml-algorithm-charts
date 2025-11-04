#!/usr/bin/env python3
"""
Enhanced ML Algorithms Chart with Mathematical Visualizations
© 2025 Abhishek Kumar. All Rights Reserved.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style and fonts
plt.style.use('default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.facecolor'] = 'white'

def create_enhanced_ml_chart_with_visualizations():
    """Create comprehensive ML chart with mathematical visualizations"""
    
    # A3 landscape format for maximum space
    fig = plt.figure(figsize=(16.54, 11.69), dpi=300)
    fig.patch.set_facecolor('#f8f9fa')
    
    # Color scheme
    colors = {
        'primary': '#2E86AB',      # Ocean blue
        'secondary': '#A23B72',    # Deep magenta
        'accent': '#F18F01',       # Warm orange
        'success': '#C73E1D',      # Deep red
        'neural': '#8E44AD',       # Purple
        'cnn': '#27AE60',          # Green
        'background': '#ffffff',   # Pure white
        'text': '#2c3e50',        # Dark slate
        'light': '#ecf0f1',       # Light gray
        'watermark': '#bdc3c7'    # Light gray for watermark
    }
    
    # Main title
    fig.suptitle('Machine Learning Algorithms with Mathematical Visualizations\nComprehensive Reference Guide', 
                fontsize=20, fontweight='bold', y=0.96, color=colors['text'])
    
    # Create complex grid layout (4 rows x 3 columns + footer)
    gs = fig.add_gridspec(5, 3, height_ratios=[1, 1, 1, 1, 0.3],
                         hspace=0.4, wspace=0.3, top=0.92, bottom=0.08, 
                         left=0.05, right=0.95)
    
    # Row 1: Basic Algorithms
    create_linear_regression_with_viz(fig.add_subplot(gs[0, 0]), colors)
    create_logistic_regression_with_viz(fig.add_subplot(gs[0, 1]), colors)
    create_regularization_with_viz(fig.add_subplot(gs[0, 2]), colors)
    
    # Row 2: Neural Networks
    create_neural_network_with_viz(fig.add_subplot(gs[1, 0]), colors)
    create_gradient_descent_with_viz(fig.add_subplot(gs[1, 1]), colors)
    create_activation_functions_with_viz(fig.add_subplot(gs[1, 2]), colors)
    
    # Row 3: Advanced Architectures
    create_cnn_with_viz(fig.add_subplot(gs[2, 0]), colors)
    create_lstm_with_viz(fig.add_subplot(gs[2, 1]), colors)
    create_attention_with_viz(fig.add_subplot(gs[2, 2]), colors)
    
    # Row 4: Specialized Methods
    create_decision_tree_with_viz(fig.add_subplot(gs[3, 0]), colors)
    create_svm_with_viz(fig.add_subplot(gs[3, 1]), colors)
    create_reinforcement_learning_with_viz(fig.add_subplot(gs[3, 2]), colors)
    
    # Footer with copyright
    create_footer_with_copyright(fig.add_subplot(gs[4, :]), colors)
    
    # Save with visualizations
    plt.savefig('ml_algorithms_with_visualizations.png', dpi=300, 
                bbox_inches='tight', facecolor='#f8f9fa', edgecolor='none')
    plt.savefig('ml_algorithms_with_visualizations.pdf', dpi=300, 
                bbox_inches='tight', facecolor='#f8f9fa', edgecolor='none')
    plt.close()

def create_section_with_viz(ax, title, color, formulas, viz_func):
    """Create a section with title, formulas, and visualization"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=color, alpha=0.1))
    
    # Title
    ax.text(0.5, 0.95, title, transform=ax.transAxes, fontsize=12, 
            fontweight='bold', ha='center', va='top', color=color)
    
    # Formulas (left side)
    for i, formula in enumerate(formulas):
        ax.text(0.02, 0.85 - i*0.08, formula, transform=ax.transAxes, 
               fontsize=8, ha='left', va='top', color=colors['text'])
    
    # Visualization (right side) 
    viz_func(ax)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_linear_regression_with_viz(ax, colors):
    """Linear regression with scatter plot and regression line"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['primary'], alpha=0.1))
    
    # Title
    ax.text(0.5, 0.95, 'Linear Regression', transform=ax.transAxes, fontsize=12, 
            fontweight='bold', ha='center', va='top', color=colors['primary'])
    
    # Formulas
    formulas = [
        r'Model: ŷ = θᵀx',
        r'Cost: MSE = (1/2m)Σ(ŷ-y)²',
        r'Solution: θ = (XᵀX)⁻¹Xᵀy'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.02, 0.82 - i*0.08, formula, transform=ax.transAxes, 
               fontsize=8, ha='left', va='top', color=colors['text'])
    
    # Visualization - scatter plot with regression line
    np.random.seed(42)
    x_viz = np.linspace(0.5, 0.95, 20)
    y_true = 0.3 + 0.4 * (x_viz - 0.5) / 0.45
    y_noise = y_true + np.random.normal(0, 0.03, len(x_viz))
    y_pred = 0.3 + 0.4 * (x_viz - 0.5) / 0.45
    
    # Scatter plot
    ax.scatter(x_viz, y_noise + 0.1, c=colors['primary'], alpha=0.6, s=15, 
              transform=ax.transAxes, zorder=3)
    
    # Regression line
    ax.plot(x_viz, y_pred + 0.1, color=colors['accent'], linewidth=2, 
           transform=ax.transAxes, zorder=2)
    
    # Axes
    ax.plot([0.5, 0.95], [0.1, 0.1], color='black', linewidth=0.5, 
           transform=ax.transAxes)
    ax.plot([0.5, 0.5], [0.1, 0.55], color='black', linewidth=0.5, 
           transform=ax.transAxes)
    
    ax.text(0.72, 0.05, 'x', transform=ax.transAxes, fontsize=8, ha='center')
    ax.text(0.47, 0.3, 'y', transform=ax.transAxes, fontsize=8, ha='center', rotation=90)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_logistic_regression_with_viz(ax, colors):
    """Logistic regression with sigmoid curve"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['secondary'], alpha=0.1))
    
    # Title
    ax.text(0.5, 0.95, 'Logistic Regression', transform=ax.transAxes, fontsize=12, 
            fontweight='bold', ha='center', va='top', color=colors['secondary'])
    
    # Formulas
    formulas = [
        r'Sigmoid: σ(z) = 1/(1+e⁻ᶻ)',
        r'Model: p̂ = σ(θᵀx)',
        r'Cost: -Σ[y log(p̂) + (1-y)log(1-p̂)]'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.02, 0.82 - i*0.08, formula, transform=ax.transAxes, 
               fontsize=8, ha='left', va='top', color=colors['text'])
    
    # Visualization - sigmoid curve
    x_sig = np.linspace(0.5, 0.95, 100)
    z = (x_sig - 0.725) * 20  # Scale to make S-curve visible
    y_sig = 1 / (1 + np.exp(-z))
    y_sig = 0.15 + y_sig * 0.35  # Scale for display
    
    ax.plot(x_sig, y_sig, color=colors['secondary'], linewidth=3, 
           transform=ax.transAxes)
    
    # Add probability labels
    ax.plot([0.5, 0.95], [0.325, 0.325], color=colors['text'], 
           linestyle='--', alpha=0.5, linewidth=1, transform=ax.transAxes)
    ax.text(0.48, 0.325, '0.5', transform=ax.transAxes, fontsize=7, ha='right', va='center')
    ax.text(0.48, 0.15, '0', transform=ax.transAxes, fontsize=7, ha='right', va='center')
    ax.text(0.48, 0.5, '1', transform=ax.transAxes, fontsize=7, ha='right', va='center')
    
    # Axes
    ax.plot([0.5, 0.95], [0.15, 0.15], color='black', linewidth=0.5, 
           transform=ax.transAxes)
    ax.plot([0.5, 0.5], [0.15, 0.5], color='black', linewidth=0.5, 
           transform=ax.transAxes)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_regularization_with_viz(ax, colors):
    """Regularization with L1 vs L2 visualization"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['accent'], alpha=0.1))
    
    # Title
    ax.text(0.5, 0.95, 'Regularization', transform=ax.transAxes, fontsize=12, 
            fontweight='bold', ha='center', va='top', color=colors['accent'])
    
    # Formulas
    formulas = [
        r'L2 (Ridge): λΣθᵢ²',
        r'L1 (Lasso): λΣ|θᵢ|',
        r'Elastic Net: λ₁Σ|θᵢ| + λ₂Σθᵢ²'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.02, 0.82 - i*0.08, formula, transform=ax.transAxes, 
               fontsize=8, ha='left', va='top', color=colors['text'])
    
    # Visualization - L1 vs L2 constraint regions
    theta = np.linspace(0, 2*np.pi, 100)
    
    # L2 constraint (circle)
    r = 0.08
    center_x, center_y = 0.7, 0.35
    x_l2 = center_x + r * np.cos(theta)
    y_l2 = center_y + r * np.sin(theta)
    ax.plot(x_l2, y_l2, color=colors['primary'], linewidth=2, 
           transform=ax.transAxes, label='L2')
    
    # L1 constraint (diamond)
    x_l1 = np.array([center_x, center_x + r, center_x, center_x - r, center_x])
    y_l1 = np.array([center_y + r, center_y, center_y - r, center_y, center_y + r])
    ax.plot(x_l1, y_l1, color=colors['success'], linewidth=2, 
           transform=ax.transAxes, label='L1')
    
    # Labels
    ax.text(0.78, 0.35, 'L2', transform=ax.transAxes, fontsize=8, 
           color=colors['primary'], fontweight='bold')
    ax.text(0.62, 0.35, 'L1', transform=ax.transAxes, fontsize=8, 
           color=colors['success'], fontweight='bold')
    
    # Axes
    ax.plot([0.55, 0.85], [center_y, center_y], color='black', linewidth=0.5, 
           alpha=0.7, transform=ax.transAxes)
    ax.plot([center_x, center_x], [0.2, 0.5], color='black', linewidth=0.5, 
           alpha=0.7, transform=ax.transAxes)
    
    ax.text(0.82, center_y-0.02, 'θ₁', transform=ax.transAxes, fontsize=7, ha='center')
    ax.text(center_x-0.02, 0.52, 'θ₂', transform=ax.transAxes, fontsize=7, ha='center')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_neural_network_with_viz(ax, colors):
    """Neural network with architecture diagram"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['neural'], alpha=0.1))
    
    # Title
    ax.text(0.5, 0.95, 'Neural Networks', transform=ax.transAxes, fontsize=12, 
            fontweight='bold', ha='center', va='top', color=colors['neural'])
    
    # Formulas
    formulas = [
        r'Forward: aˡ = σ(Wˡaˡ⁻¹ + bˡ)',
        r'Backprop: ∂J/∂W = ∂J/∂a × ∂a/∂W',
        r'Update: W := W - α∇J'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.02, 0.82 - i*0.08, formula, transform=ax.transAxes, 
               fontsize=8, ha='left', va='top', color=colors['text'])
    
    # Visualization - simple neural network
    # Input layer
    input_y = [0.45, 0.35, 0.25]
    for i, y in enumerate(input_y):
        circle = Circle((0.55, y), 0.025, color=colors['primary'], 
                       transform=ax.transAxes, zorder=3)
        ax.add_patch(circle)
    
    # Hidden layer  
    hidden_y = [0.4, 0.3]
    for i, y in enumerate(hidden_y):
        circle = Circle((0.72, y), 0.025, color=colors['accent'], 
                       transform=ax.transAxes, zorder=3)
        ax.add_patch(circle)
    
    # Output layer
    circle = Circle((0.89, 0.35), 0.025, color=colors['success'], 
                   transform=ax.transAxes, zorder=3)
    ax.add_patch(circle)
    
    # Connections
    for inp_y in input_y:
        for hid_y in hidden_y:
            ax.plot([0.575, 0.695], [inp_y, hid_y], 'k-', alpha=0.3, 
                   linewidth=0.5, transform=ax.transAxes, zorder=1)
    
    for hid_y in hidden_y:
        ax.plot([0.745, 0.865], [hid_y, 0.35], 'k-', alpha=0.3, 
               linewidth=0.5, transform=ax.transAxes, zorder=1)
    
    # Labels
    ax.text(0.55, 0.18, 'Input', transform=ax.transAxes, fontsize=7, ha='center')
    ax.text(0.72, 0.18, 'Hidden', transform=ax.transAxes, fontsize=7, ha='center')
    ax.text(0.89, 0.18, 'Output', transform=ax.transAxes, fontsize=7, ha='center')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_gradient_descent_with_viz(ax, colors):
    """Gradient descent with optimization path"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['primary'], alpha=0.1))
    
    # Title
    ax.text(0.5, 0.95, 'Gradient Descent', transform=ax.transAxes, fontsize=12, 
            fontweight='bold', ha='center', va='top', color=colors['primary'])
    
    # Formulas
    formulas = [
        r'Update: θ := θ - α∇J(θ)',
        r'SGD: Uses single examples',
        r'Adam: Adaptive learning rate'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.02, 0.82 - i*0.08, formula, transform=ax.transAxes, 
               fontsize=8, ha='left', va='top', color=colors['text'])
    
    # Visualization - cost function and descent path
    x_gd = np.linspace(0.5, 0.95, 100)
    y_gd = 0.2 + 0.25 * (x_gd - 0.725)**2 / 0.05  # Parabola
    
    ax.plot(x_gd, y_gd, color=colors['text'], linewidth=2, 
           transform=ax.transAxes, alpha=0.7)
    
    # Gradient descent path
    gd_x = [0.9, 0.85, 0.78, 0.74, 0.725]
    gd_y = [0.2 + 0.25 * (x - 0.725)**2 / 0.05 for x in gd_x]
    
    ax.plot(gd_x, gd_y, 'ro-', markersize=4, linewidth=2, 
           color=colors['accent'], transform=ax.transAxes, zorder=3)
    
    # Arrow showing direction
    for i in range(len(gd_x)-1):
        ax.annotate('', xy=(gd_x[i+1], gd_y[i+1]), xytext=(gd_x[i], gd_y[i]),
                   xycoords=ax.transAxes, textcoords=ax.transAxes,
                   arrowprops=dict(arrowstyle='->', color=colors['accent'], lw=1))
    
    # Labels
    ax.text(0.725, 0.15, 'θ*', transform=ax.transAxes, fontsize=8, ha='center', 
           color=colors['success'], fontweight='bold')
    ax.text(0.72, 0.05, 'θ', transform=ax.transAxes, fontsize=8, ha='center')
    ax.text(0.47, 0.35, 'J(θ)', transform=ax.transAxes, fontsize=8, ha='center', rotation=90)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_activation_functions_with_viz(ax, colors):
    """Activation functions visualization"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['success'], alpha=0.1))
    
    # Title
    ax.text(0.5, 0.95, 'Activation Functions', transform=ax.transAxes, fontsize=12, 
            fontweight='bold', ha='center', va='top', color=colors['success'])
    
    # Formulas
    formulas = [
        r'ReLU: f(x) = max(0,x)',
        r'Sigmoid: f(x) = 1/(1+e⁻ˣ)',
        r'Tanh: f(x) = (eˣ-e⁻ˣ)/(eˣ+e⁻ˣ)'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.02, 0.82 - i*0.08, formula, transform=ax.transAxes, 
               fontsize=8, ha='left', va='top', color=colors['text'])
    
    # Visualization - three activation functions
    x_act = np.linspace(0.55, 0.95, 50)
    x_centered = (x_act - 0.75) * 10  # Center and scale
    
    # ReLU
    relu = np.maximum(0, x_centered)
    relu_scaled = 0.45 + (relu / np.max(relu)) * 0.08
    ax.plot(x_act, relu_scaled, color=colors['primary'], linewidth=2, 
           transform=ax.transAxes, label='ReLU')
    
    # Sigmoid  
    sigmoid = 1 / (1 + np.exp(-x_centered))
    sigmoid_scaled = 0.32 + sigmoid * 0.08
    ax.plot(x_act, sigmoid_scaled, color=colors['secondary'], linewidth=2, 
           transform=ax.transAxes, label='Sigmoid')
    
    # Tanh
    tanh = np.tanh(x_centered)
    tanh_scaled = 0.23 + (tanh + 1) * 0.04  # Shift to positive
    ax.plot(x_act, tanh_scaled, color=colors['accent'], linewidth=2, 
           transform=ax.transAxes, label='Tanh')
    
    # Labels
    ax.text(0.97, 0.5, 'ReLU', transform=ax.transAxes, fontsize=7, 
           color=colors['primary'], rotation=45)
    ax.text(0.97, 0.37, 'Sigmoid', transform=ax.transAxes, fontsize=7, 
           color=colors['secondary'])
    ax.text(0.97, 0.28, 'Tanh', transform=ax.transAxes, fontsize=7, 
           color=colors['accent'])
    
    # Axes
    ax.plot([0.55, 0.95], [0.2, 0.2], color='black', linewidth=0.5, 
           alpha=0.7, transform=ax.transAxes)
    ax.plot([0.75, 0.75], [0.2, 0.55], color='black', linewidth=0.5, 
           alpha=0.7, transform=ax.transAxes)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_cnn_with_viz(ax, colors):
    """CNN with convolution visualization"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['cnn'], alpha=0.1))
    
    # Title
    ax.text(0.5, 0.95, 'Convolutional Neural Networks', transform=ax.transAxes, fontsize=12, 
            fontweight='bold', ha='center', va='top', color=colors['cnn'])
    
    # Formulas
    formulas = [
        r'Conv: (f*g)[n] = Σf[m]g[n-m]',
        r'Output: (I+2P-K)/S + 1',
        r'Pool: Max/Average reduction'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.02, 0.82 - i*0.08, formula, transform=ax.transAxes, 
               fontsize=8, ha='left', va='top', color=colors['text'])
    
    # Visualization - convolution operation
    # Input feature map
    input_rect = Rectangle((0.55, 0.35), 0.1, 0.1, 
                          facecolor=colors['primary'], alpha=0.3,
                          transform=ax.transAxes)
    ax.add_patch(input_rect)
    
    # Kernel
    kernel_rect = Rectangle((0.7, 0.4), 0.04, 0.04, 
                           facecolor=colors['accent'], alpha=0.8,
                           transform=ax.transAxes)
    ax.add_patch(kernel_rect)
    
    # Output feature map
    output_rect = Rectangle((0.8, 0.38), 0.08, 0.08, 
                           facecolor=colors['success'], alpha=0.5,
                           transform=ax.transAxes)
    ax.add_patch(output_rect)
    
    # Arrows
    ax.annotate('', xy=(0.69, 0.42), xytext=(0.66, 0.4),
               xycoords=ax.transAxes, textcoords=ax.transAxes,
               arrowprops=dict(arrowstyle='->', color=colors['text'], lw=1.5))
    
    ax.annotate('', xy=(0.79, 0.42), xytext=(0.75, 0.42),
               xycoords=ax.transAxes, textcoords=ax.transAxes,
               arrowprops=dict(arrowstyle='->', color=colors['text'], lw=1.5))
    
    # Labels
    ax.text(0.6, 0.32, 'Input', transform=ax.transAxes, fontsize=7, ha='center')
    ax.text(0.72, 0.36, 'Kernel', transform=ax.transAxes, fontsize=7, ha='center')
    ax.text(0.84, 0.32, 'Output', transform=ax.transAxes, fontsize=7, ha='center')
    
    # Grid pattern to show convolution
    for i in range(3):
        for j in range(3):
            x, y = 0.56 + i*0.026, 0.36 + j*0.026
            rect = Rectangle((x, y), 0.022, 0.022, 
                           facecolor='none', edgecolor=colors['text'], 
                           linewidth=0.5, transform=ax.transAxes)
            ax.add_patch(rect)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_lstm_with_viz(ax, colors):
    """LSTM with gate visualization"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['neural'], alpha=0.1))
    
    # Title
    ax.text(0.5, 0.95, 'LSTM Networks', transform=ax.transAxes, fontsize=12, 
            fontweight='bold', ha='center', va='top', color=colors['neural'])
    
    # Formulas
    formulas = [
        r'Forget: fₜ = σ(Wf[hₜ₋₁,xₜ] + bf)',
        r'Input: iₜ = σ(Wi[hₜ₋₁,xₜ] + bi)',
        r'Cell: Cₜ = fₜ*Cₜ₋₁ + iₜ*C̃ₜ'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.02, 0.82 - i*0.08, formula, transform=ax.transAxes, 
               fontsize=7, ha='left', va='top', color=colors['text'])
    
    # Visualization - LSTM cell structure
    # Cell state line
    ax.plot([0.55, 0.9], [0.4, 0.4], color=colors['primary'], linewidth=3, 
           transform=ax.transAxes, label='Cell State')
    
    # Gates (circles)
    gate_positions = [(0.62, 0.35), (0.72, 0.35), (0.82, 0.35)]
    gate_colors = [colors['accent'], colors['success'], colors['secondary']]
    gate_labels = ['f', 'i', 'o']
    
    for (x, y), color, label in zip(gate_positions, gate_colors, gate_labels):
        circle = Circle((x, y), 0.02, color=color, alpha=0.7,
                       transform=ax.transAxes)
        ax.add_patch(circle)
        ax.text(x, y, label, transform=ax.transAxes, fontsize=8, 
               ha='center', va='center', fontweight='bold', color='white')
    
    # Connections to cell state
    for x, y in gate_positions:
        ax.plot([x, x], [y+0.02, 0.38], color=colors['text'], linewidth=1, 
               transform=ax.transAxes, alpha=0.7)
    
    # Input and output
    ax.arrow(0.53, 0.3, 0.04, 0.08, head_width=0.01, head_length=0.01, 
            fc=colors['text'], ec=colors['text'], transform=ax.transAxes)
    ax.arrow(0.87, 0.38, 0.04, -0.08, head_width=0.01, head_length=0.01, 
            fc=colors['text'], ec=colors['text'], transform=ax.transAxes)
    
    # Labels
    ax.text(0.52, 0.25, 'xₜ', transform=ax.transAxes, fontsize=8, ha='center')
    ax.text(0.92, 0.25, 'hₜ', transform=ax.transAxes, fontsize=8, ha='center')
    ax.text(0.72, 0.45, 'Cₜ', transform=ax.transAxes, fontsize=8, ha='center', 
           color=colors['primary'], fontweight='bold')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_attention_with_viz(ax, colors):
    """Attention mechanism visualization"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['secondary'], alpha=0.1))
    
    # Title
    ax.text(0.5, 0.95, 'Attention & Transformers', transform=ax.transAxes, fontsize=12, 
            fontweight='bold', ha='center', va='top', color=colors['secondary'])
    
    # Formulas
    formulas = [
        r'Attn(Q,K,V) = softmax(QKᵀ/√dₖ)V',
        r'Multi-head: Concat(head₁...headₕ)W°',
        r'Pos Enc: PE = sin/cos functions'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.02, 0.82 - i*0.08, formula, transform=ax.transAxes, 
               fontsize=7, ha='left', va='top', color=colors['text'])
    
    # Visualization - attention matrix heatmap
    # Create a small attention matrix
    np.random.seed(42)
    attention_matrix = np.random.rand(4, 4)
    attention_matrix = attention_matrix / attention_matrix.sum(axis=1, keepdims=True)
    
    # Draw heatmap manually
    for i in range(4):
        for j in range(4):
            intensity = attention_matrix[i, j]
            color_intensity = plt.cm.Reds(intensity)
            rect = Rectangle((0.6 + j*0.06, 0.45 - i*0.06), 0.05, 0.05,
                           facecolor=color_intensity, edgecolor='white', linewidth=0.5,
                           transform=ax.transAxes)
            ax.add_patch(rect)
    
    # Labels for attention matrix
    ax.text(0.58, 0.35, 'Query', transform=ax.transAxes, fontsize=7, 
           rotation=90, va='center', ha='center')
    ax.text(0.75, 0.48, 'Key', transform=ax.transAxes, fontsize=7, 
           ha='center', va='center')
    
    # Multi-head visualization
    head_colors = [colors['primary'], colors['accent'], colors['success']]
    for i, color in enumerate(head_colors):
        circle = Circle((0.55 + i*0.04, 0.28), 0.015, color=color, alpha=0.7,
                       transform=ax.transAxes)
        ax.add_patch(circle)
    
    ax.text(0.63, 0.24, 'Multi-Head', transform=ax.transAxes, fontsize=7, 
           ha='center', va='center')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_decision_tree_with_viz(ax, colors):
    """Decision tree visualization"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['cnn'], alpha=0.1))
    
    # Title
    ax.text(0.5, 0.95, 'Decision Trees', transform=ax.transAxes, fontsize=12, 
            fontweight='bold', ha='center', va='top', color=colors['cnn'])
    
    # Formulas
    formulas = [
        r'Gini: 1 - Σpᵢ²',
        r'Entropy: -Σpᵢlog₂(pᵢ)',
        r'Split: Best feature & threshold'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.02, 0.82 - i*0.08, formula, transform=ax.transAxes, 
               fontsize=8, ha='left', va='top', color=colors['text'])
    
    # Visualization - simple decision tree
    # Root node
    root_rect = FancyBboxPatch((0.67, 0.45), 0.16, 0.08, 
                              boxstyle="round,pad=0.01",
                              facecolor=colors['primary'], alpha=0.7,
                              transform=ax.transAxes)
    ax.add_patch(root_rect)
    ax.text(0.75, 0.49, 'x₁ < 5?', transform=ax.transAxes, fontsize=8, 
           ha='center', va='center', color='white', fontweight='bold')
    
    # Left child
    left_rect = FancyBboxPatch((0.58, 0.32), 0.12, 0.06, 
                              boxstyle="round,pad=0.01",
                              facecolor=colors['success'], alpha=0.7,
                              transform=ax.transAxes)
    ax.add_patch(left_rect)
    ax.text(0.64, 0.35, 'Class A', transform=ax.transAxes, fontsize=7, 
           ha='center', va='center', color='white')
    
    # Right child
    right_rect = FancyBboxPatch((0.8, 0.32), 0.12, 0.06, 
                               boxstyle="round,pad=0.01",
                               facecolor=colors['accent'], alpha=0.7,
                               transform=ax.transAxes)
    ax.add_patch(right_rect)
    ax.text(0.86, 0.35, 'Class B', transform=ax.transAxes, fontsize=7, 
           ha='center', va='center', color='white')
    
    # Connections
    ax.plot([0.71, 0.64], [0.45, 0.38], color=colors['text'], linewidth=1.5, 
           transform=ax.transAxes)
    ax.plot([0.79, 0.86], [0.45, 0.38], color=colors['text'], linewidth=1.5, 
           transform=ax.transAxes)
    
    # Labels
    ax.text(0.67, 0.41, 'Yes', transform=ax.transAxes, fontsize=7, 
           ha='center', va='center', color=colors['success'])
    ax.text(0.83, 0.41, 'No', transform=ax.transAxes, fontsize=7, 
           ha='center', va='center', color=colors['accent'])
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_svm_with_viz(ax, colors):
    """SVM with margin visualization"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['accent'], alpha=0.1))
    
    # Title
    ax.text(0.5, 0.95, 'Support Vector Machines', transform=ax.transAxes, fontsize=12, 
            fontweight='bold', ha='center', va='top', color=colors['accent'])
    
    # Formulas
    formulas = [
        r'Decision: f(x) = sign(wᵀx + b)',
        r'Margin: 2/||w||',
        r'Kernel: K(x,x′) = φ(x)ᵀφ(x′)'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.02, 0.82 - i*0.08, formula, transform=ax.transAxes, 
               fontsize=8, ha='left', va='top', color=colors['text'])
    
    # Visualization - SVM decision boundary with margin
    # Data points
    np.random.seed(42)
    # Class 1 (blue)
    x1_class1 = np.random.normal(0.6, 0.05, 8)
    y1_class1 = np.random.normal(0.4, 0.03, 8)
    ax.scatter(x1_class1, y1_class1, c=colors['primary'], s=20, alpha=0.8,
              transform=ax.transAxes, zorder=3)
    
    # Class 2 (red) 
    x1_class2 = np.random.normal(0.82, 0.05, 8)
    y1_class2 = np.random.normal(0.3, 0.03, 8)
    ax.scatter(x1_class2, y1_class2, c=colors['success'], s=20, alpha=0.8,
              transform=ax.transAxes, zorder=3)
    
    # Decision boundary
    x_line = np.array([0.55, 0.85])
    y_line = np.array([0.45, 0.25])
    ax.plot(x_line, y_line, color=colors['text'], linewidth=2, 
           transform=ax.transAxes, zorder=2)
    
    # Margin lines
    offset = 0.03
    ax.plot(x_line, y_line + offset, '--', color=colors['text'], alpha=0.7, 
           transform=ax.transAxes, zorder=1)
    ax.plot(x_line, y_line - offset, '--', color=colors['text'], alpha=0.7, 
           transform=ax.transAxes, zorder=1)
    
    # Support vectors (circled)
    support_vectors = [(0.65, 0.42), (0.77, 0.32)]
    for x, y in support_vectors:
        circle = Circle((x, y), 0.02, fill=False, edgecolor=colors['accent'], 
                       linewidth=2, transform=ax.transAxes, zorder=4)
        ax.add_patch(circle)
    
    # Labels
    ax.text(0.58, 0.48, 'Class 1', transform=ax.transAxes, fontsize=7, 
           color=colors['primary'], fontweight='bold')
    ax.text(0.84, 0.22, 'Class 2', transform=ax.transAxes, fontsize=7, 
           color=colors['success'], fontweight='bold')
    ax.text(0.75, 0.5, 'Margin', transform=ax.transAxes, fontsize=7, 
           rotation=-40, color=colors['text'])
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_reinforcement_learning_with_viz(ax, colors):
    """Reinforcement learning environment visualization"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['neural'], alpha=0.1))
    
    # Title
    ax.text(0.5, 0.95, 'Reinforcement Learning', transform=ax.transAxes, fontsize=12, 
            fontweight='bold', ha='center', va='top', color=colors['neural'])
    
    # Formulas
    formulas = [
        r'Bellman: V(s) = E[r + γV(s′)]',
        r'Q-Learning: Q(s,a) ← Q + α[r + γmax Q′ - Q]',
        r'Policy: π(a|s) = P(action|state)'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(0.02, 0.82 - i*0.06, formula, transform=ax.transAxes, 
               fontsize=7, ha='left', va='top', color=colors['text'])
    
    # Visualization - Agent-Environment interaction
    # Agent
    agent_circle = Circle((0.65, 0.35), 0.04, color=colors['primary'], alpha=0.8,
                         transform=ax.transAxes)
    ax.add_patch(agent_circle)
    ax.text(0.65, 0.35, 'A', transform=ax.transAxes, fontsize=10, 
           ha='center', va='center', color='white', fontweight='bold')
    
    # Environment
    env_rect = Rectangle((0.8, 0.3), 0.12, 0.1, 
                        facecolor=colors['cnn'], alpha=0.6,
                        transform=ax.transAxes)
    ax.add_patch(env_rect)
    ax.text(0.86, 0.35, 'ENV', transform=ax.transAxes, fontsize=8, 
           ha='center', va='center', color='white', fontweight='bold')
    
    # Action arrow (Agent -> Environment)
    ax.annotate('', xy=(0.79, 0.37), xytext=(0.7, 0.37),
               xycoords=ax.transAxes, textcoords=ax.transAxes,
               arrowprops=dict(arrowstyle='->', color=colors['accent'], lw=2))
    ax.text(0.745, 0.4, 'action', transform=ax.transAxes, fontsize=6, 
           ha='center', va='bottom', color=colors['accent'])
    
    # Reward arrow (Environment -> Agent)  
    ax.annotate('', xy=(0.7, 0.32), xytext=(0.79, 0.32),
               xycoords=ax.transAxes, textcoords=ax.transAxes,
               arrowprops=dict(arrowstyle='->', color=colors['success'], lw=2))
    ax.text(0.745, 0.29, 'reward', transform=ax.transAxes, fontsize=6, 
           ha='center', va='top', color=colors['success'])
    
    # State arrow (Environment -> Agent)
    ax.annotate('', xy=(0.69, 0.29), xytext=(0.8, 0.29),
               xycoords=ax.transAxes, textcoords=ax.transAxes,
               arrowprops=dict(arrowstyle='->', color=colors['secondary'], lw=1.5))
    ax.text(0.745, 0.25, 'state', transform=ax.transAxes, fontsize=6, 
           ha='center', va='top', color=colors['secondary'])
    
    # Value function representation
    states_x = [0.55, 0.58, 0.61]
    values = [0.48, 0.52, 0.45]
    colors_bars = [colors['primary'], colors['accent'], colors['success']]
    
    for i, (x, v, c) in enumerate(zip(states_x, values, colors_bars)):
        ax.add_patch(Rectangle((x, 0.15), 0.02, v-0.15, 
                              facecolor=c, alpha=0.7, transform=ax.transAxes))
    
    ax.text(0.58, 0.12, 'V(s)', transform=ax.transAxes, fontsize=7, 
           ha='center', va='center', color=colors['text'])
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def create_footer_with_copyright(ax, colors):
    """Create comprehensive footer with copyright"""
    # Background
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, 
                          facecolor=colors['light'], alpha=0.8))
    
    # Main copyright statement
    ax.text(0.5, 0.8, '© 2025 Abhishek Kumar. All Rights Reserved.', 
           transform=ax.transAxes, fontsize=14, fontweight='bold', 
           ha='center', va='center', color=colors['text'])
    
    ax.text(0.5, 0.6, 'This comprehensive machine learning reference with mathematical visualizations is the exclusive property of Abhishek Kumar', 
           transform=ax.transAxes, fontsize=10, 
           ha='center', va='center', color=colors['text'])
    
    # Attribution and technical info
    ax.text(0.25, 0.35, 'Educational content based on\n"Hands-On Machine Learning" by Aurélien Géron', 
           transform=ax.transAxes, fontsize=9, style='italic',
           ha='center', va='center', color=colors['text'], alpha=0.8)
    
    ax.text(0.75, 0.35, f'Created: November 2025\nFormat: A3 Landscape with Visualizations', 
           transform=ax.transAxes, fontsize=9, 
           ha='center', va='center', color=colors['text'], alpha=0.8)
    
    # Legal notice
    ax.text(0.5, 0.1, 'Unauthorized reproduction, distribution, or commercial use prohibited • For educational purposes only', 
           transform=ax.transAxes, fontsize=8, 
           ha='center', va='center', color=colors['text'], alpha=0.6)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

def main():
    """Generate enhanced ML chart with visualizations"""
    print("📊 Creating Enhanced ML Algorithms Chart with Visualizations...")
    print("©️ Copyright: Abhishek Kumar - All Rights Reserved")
    print("📈 Including: Mathematical graphs, diagrams, and visual representations")
    print()
    
    create_enhanced_ml_chart_with_visualizations()
    
    print("✅ Enhanced chart with visualizations created successfully!")
    print("📁 Files generated:")
    print("   - ml_algorithms_with_visualizations.png (High resolution)")
    print("   - ml_algorithms_with_visualizations.pdf (A3 format)")
    print("📊 Features: 12 algorithm sections with mathematical visualizations")
    print("🎨 Includes: Graphs, diagrams, neural networks, attention maps, and more")
    print("©️ Copyright protected content with comprehensive visual learning aids")

if __name__ == "__main__":
    main()