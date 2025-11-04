# Machine Learning Algorithms: Mathematical Formulas and Visualizations

## Table of Contents
1. [Supervised Learning Algorithms](#supervised-learning-algorithms)
2. [Optimization and Deep Learning Fundamentals](#optimization-and-deep-learning-fundamentals)
3. [Reinforcement Learning Algorithms](#reinforcement-learning-algorithms)

---

## I. Supervised Learning Algorithms

### 1. Linear Regression

**Linear Regression** predicts continuous values by computing a weighted sum of input features plus a bias term.

#### Mathematical Formulas:

**Model Prediction (Vectorized Form):**
```
ŷ = h_θ(x) = θ · x   or   ŷ = θᵀx
```
where θ is the parameter vector and x is the feature vector with x₀ = 1.

**Mean Squared Error (MSE) Cost Function:**
```
MSE(X, h_θ) = (1/m) Σ(i=1 to m) (θᵀx⁽ⁱ⁾ - y⁽ⁱ⁾)²
```

**Normal Equation (Closed-Form Solution):**
```
θ = (XᵀX)⁻¹Xᵀy
```

#### Visualization:

```
Linear Regression Visualization:

y  |     * Data Points
   |    /  * Regression Line
   |   /    *
   |  /      *
   | /        *
   |/          *
   +--------------> x
   0

Cost Function (MSE) Surface:
     MSE
      ↑
      |     
      |   ╱╲
      |  ╱  ╲    Global Minimum
      | ╱____╲_________
      |╱            ╲
      +───────────────→ θ
      0

Gradient Descent Path:
      |
      | ○ ← Start
      |  ╲
      |   ○ ← Step 2
      |    ╲
      |     ○ ← Step 3
      |      ╲
      |       ● ← Converged (Minimum)
      +─────────────→
```

### 2. Regularized Linear Models

**Regularization** adds penalty terms to prevent overfitting by constraining model weights.

#### Mathematical Formulas:

**Ridge Regression Cost Function (L₂ penalty):**
```
J(θ) = MSE(θ) + (α/2) Σ(i=1 to n) θᵢ²
```

**Lasso Regression Cost Function (L₁ penalty):**
```
J(θ) = MSE(θ) + α Σ(i=1 to n) |θᵢ|
```

**Elastic Net Cost Function (L₁ + L₂ penalties):**
```
J(θ) = MSE(θ) + rα Σ(i=1 to n) |θᵢ| + ((1-r)/2)α Σ(i=1 to n) θᵢ²
```

#### Visualization:

```
Regularization Effects Comparison:

No Regularization:        Ridge (L₂):           Lasso (L₁):
     |                        |                     |
  y  | ~~~  Overfitting       | ___  Smooth        | ___  Sparse
     |/   ╲                   |/    ╲              |/    ╲
     |     ╲~~~               |      ╲             |      ╲
     +-------→ x              +-------→ x          +-------→ x

Penalty Shapes:
L₁ (Lasso):              L₂ (Ridge):
     ↑                        ↑
   ╱ | ╲                    ╱   ╲
  ╱  |  ╲                  │  ○  │  ← Circle
 ╱   |   ╲                 │     │
◊────+────◊ θ₂              ╲   ╱
 ╲   |   ╱                  ╲_╱
  ╲  |  ╱                     ↓
   ╲_|_╱                      θ₁
     θ₁
Diamond shape                 Circular shape
```

### 3. Logistic Regression (Binary Classification)

**Logistic Regression** estimates the probability that an instance belongs to a particular class.

#### Mathematical Formulas:

**Logistic (Sigmoid) Function:**
```
σ(z) = 1 / (1 + exp(-z))
```

**Model Estimated Probability:**
```
p = h_θ(x) = σ(xᵀθ)
```

**Cost Function (Log Loss):**
```
J(θ) = -(1/m) Σ(i=1 to m) [y⁽ⁱ⁾ log(p⁽ⁱ⁾) + (1-y⁽ⁱ⁾) log(1-p⁽ⁱ⁾)]
```

**Partial Derivative:**
```
∂J(θ)/∂θⱼ = (1/m) Σ(i=1 to m) [σ(θᵀx⁽ⁱ⁾) - y⁽ⁱ⁾] xⱼ⁽ⁱ⁾
```

#### Visualization:

```
Sigmoid Function:
p(y=1)
   1 |     ╭─────
     |   ╱
   0.5| ╱       Decision Boundary
     |╱         (p = 0.5)
   0 +─────────────→ z
    -∞  0        +∞

Logistic Regression Decision Boundary:
     |  ○ ○        ● ●  Class 1
  x₂ |    ○      ● ●    (y = 1)
     |      ○  ● ●
     |       /●        ← Decision Boundary
     |    ○ /          
     |  ○ ○/           Class 0
     +──────────────→   (y = 0)
     0              x₁

Log Loss Function:
 Loss |
      |╲
      | ╲
      |  ╲____
      |      ╲╲╲_____
      +─────────────────→ p
      0   0.5         1
         Predicted Probability
```

### 4. Softmax Regression (Multiclass Classification)

**Softmax Regression** generalizes logistic regression to support multiple classes.

#### Mathematical Formulas:

**Softmax Score for Class k:**
```
sₖ(x) = xᵀθ⁽ᵏ⁾
```

**Softmax Function:**
```
pₖ = σ(s(x))ₖ = exp(sₖ(x)) / Σ(j=1 to K) exp(sⱼ(x))
```

**Cross Entropy Cost Function:**
```
J(Θ) = -(1/m) Σ(i=1 to m) Σ(k=1 to K) yₖ⁽ⁱ⁾ log(pₖ⁽ⁱ⁾)
```

#### Visualization:

```
Softmax Multiclass Classification:

3 Classes Visualization:
     |   ○○○     ●●●
  x₂ |    ○○   ●●●    Class 2 (Red)
     |     ○○ ●●●
     |    ○○/●●●
     |   ○○/●●●      
     | ■■■/■■       Class 0 (Blue)
     |■■■ /         Class 1 (Green)  
     +─────────────→
     0            x₁

Softmax Probability Distribution:
p(Class)
   1.0 |     ┌─┐
       |     │ │      
   0.8 |     │ │     
       |   ┌─┘ └─┐   
   0.6 |   │     │   
       | ┌─┘     └─┐ 
   0.4 | │         │
       |─┘         └─
   0.0 +─────────────→ Classes
       A    B    C
```

---

## II. Optimization and Deep Learning Fundamentals

### 1. Gradient Descent (GD)

**Gradient Descent** iteratively optimizes parameters by moving in the direction of steepest descent.

#### Mathematical Formula:

**Gradient Descent Step:**
```
θ_next_step = θ - η∇_θ J(θ)
```
where η is the learning rate.

**Batch Gradient Vector (for MSE):**
```
∇_θ MSE(θ) = (2/m) Xᵀ(Xθ - y)
```

#### Visualization:

```
Gradient Descent Optimization Process:

Cost Function Landscape:
      J(θ)
       ↑
       |     ╱╲
       |    ╱  ╲
       |   ╱    ╲     
       |  ╱ ○    ╲    ← Start Point
       | ╱   ╲    ╲
       |╱     ○    ╲  ← Step 2
       +╱_______○___╲─→ θ
      0          ●     ← Global Minimum

Learning Rate Effects:
Too Small η:           Optimal η:           Too Large η:
    J |                    J |                   J |
      |○                     |○                    |○
      | ○                    | ○                   | ╲○╱
      |  ○                   |  ●                  |  ╲○╱
      |   ○                  +────→                |   ╲○╱
      |    ●                                       |    ╲○╱
      +─────→                                      +─────→
   Slow Convergence      Fast Convergence       Oscillation/Divergence
```

### 2. Convolutional Neural Networks (CNN)

**CNNs** apply convolution operations to detect local features in data.

#### Mathematical Formula:

**Neuron Output Calculation:**
```
z_i,j,k = bₖ + Σ(u=0 to fₕ-1) Σ(v=0 to fᵨ-1) Σ(k'=0 to f_n'-1) x_i',j',k' · w_u,v,k',k

where: i' = i×sₕ + u and j' = j×sᵨ + v
```

#### Visualization:

```
Convolutional Operation:

Input Feature Map:        Kernel/Filter:        Output Feature Map:
┌─────────────┐          ┌─────┐               ┌─────────┐
│ 1  2  3  4 │          │ 1 0 │               │ 4  6  8 │
│ 5  6  7  8 │     *    │ 0 1 │       =       │12 14 16│
│ 9 10 11 12 │          └─────┘               └─────────┘
└─────────────┘

Convolution Process:
Step 1:  [1 2] * [1 0] = 1×1 + 2×0 + 5×0 + 6×1 = 7
         [5 6]   [0 1]

Step 2:  [2 3] * [1 0] = 2×1 + 3×0 + 6×0 + 7×1 = 9
         [6 7]   [0 1]

CNN Architecture Visualization:
Input → Conv → Pool → Conv → Pool → FC → Output
28×28   24×24  12×12  8×8   4×4    128    10
  │       │      │     │     │      │      │
  └─[5×5]─┘      └─[5×5]─┘    └─────┘      │
         └─[2×2]─┘      └─[2×2]─┘           │
                                    └─[Softmax]─┘
```

### 3. LSTM Cell

**LSTM** handles long sequences through gating mechanisms.

#### Mathematical Formula:

**Cell State Update:**
```
c⁽ᵗ⁾ = f⁽ᵗ⁾ ⊗ c⁽ᵗ⁻¹⁾ + i⁽ᵗ⁾ ⊗ g⁽ᵗ⁾
```
where f⁽ᵗ⁾ is forget gate, i⁽ᵗ⁾ is input gate, g⁽ᵗ⁾ is candidate state.

#### Visualization:

```
LSTM Cell Architecture:

    c(t-1) ───────────────────────────→ c(t)
           │                         │
           │    ┌─────┐    ┌─────┐   │
           │    │ ×   │    │  +  │   │
           │    └─────┘    └─────┘   │
           │       │         │      │
           │    ┌─────┐    ┌─────┐   │
           └──→ │  f  │    │  i  │ ←─┼─ x(t)
                └─────┘    └─────┘   │
                   │         │      │
                ┌─────┐   ┌─────┐    │
                │ σ   │   │tanh │    │
                └─────┘   └─────┘    │
                   │         │      │
                   └─── g ───┘      │
                                    │
    h(t-1) ─────────────────────────┼─────→ h(t)
                                    │
                                 ┌─────┐
                                 │  o  │
                                 └─────┘
                                    │
                                 ┌─────┐
                                 │tanh │
                                 └─────┘

Gates: f=forget, i=input, o=output, g=candidate
```

### 4. Scaled Dot-Product Attention

**Attention mechanism** allows models to focus on relevant parts of input sequences.

#### Mathematical Formula:

**Attention Function:**
```
Attention(Q,K,V) = softmax(QKᵀ/√(d_keys)) V
```

#### Visualization:

```
Attention Mechanism:

Query-Key-Value Concept:
┌─────────┐  ┌─────────┐  ┌─────────┐
│ Queries │  │  Keys   │  │ Values  │
│    Q    │  │    K    │  │    V    │
└─────────┘  └─────────┘  └─────────┘
     │            │            │
     └────────────┼────────────┘
                  │
            ┌─────────┐
            │Attention│
            │ Weights │
            └─────────┘
                  │
            ┌─────────┐
            │ Output  │
            └─────────┘

Attention Score Matrix:
       Keys →
    ┌─────────────┐
Q │ │ 0.8  0.1  0.1│ ← High attention to key 1
u │ │ 0.2  0.6  0.2│ ← Moderate attention to key 2  
e │ │ 0.1  0.2  0.7│ ← High attention to key 3
r │ └─────────────┘
i
e
s
↓
```

---

## III. Reinforcement Learning Algorithms

### 1. Bellman Optimality Equation (Value Iteration)

**Value Iteration** computes optimal state values in Markov Decision Processes.

#### Mathematical Formula:

**Bellman Optimality Equation:**
```
V*(s) = max_a Σ(s') T(s,a,s') [R(s,a,s') + γ·V*(s')]
```
where T is transition probability, R is reward, γ is discount factor.

#### Visualization:

```
MDP State-Action-Reward Diagram:

States and Transitions:
    ┌─────┐  a₁   ┌─────┐  a₂   ┌─────┐
    │ S₁  │ ────→ │ S₂  │ ────→ │ S₃  │
    └─────┘       └─────┘       └─────┘
       ↑             │             │
       │a₃          │a₁           │a₄
       │             ↓             ↓
    ┌─────┐       ┌─────┐       ┌─────┐
    │ S₄  │ ←──── │ S₅  │ ────→ │Goal │
    └─────┘  a₂   └─────┘  a₃   └─────┘

Value Function Convergence:
V(s)
  ↑
  │     ────────  V*(s) Optimal Value
  │   ╱
  │ ╱
  │╱
  +──────────────────→ Iterations
  0                   ∞

Bellman Backup Operation:
        V(s)
         ↑
    ┌─────────┐
    │max over │  ← Choose best action
    │actions  │
    └─────────┘
         ↑
    ┌─────────┐
    │R + γV(s')│ ← Expected future reward
    └─────────┘
```

### 2. Q-Learning

**Q-Learning** learns optimal state-action values through experience.

#### Mathematical Formula:

**Q-Learning Update Rule:**
```
Q(s,a) ← α[r + γ·max(a') Q(s',a')]
```
where α is learning rate, r is reward, max(a') Q(s',a') is maximum future reward.

#### Visualization:

```
Q-Learning Algorithm:

Q-Table Update Process:
       Actions →
     ┌─────────────┐
S  │ │  a₁   a₂   a₃ │
t  │ │ 0.8  0.6  0.2 │ ← s₁
a  │ │ 0.4  0.9  0.7 │ ← s₂  
t  │ │ 0.3  0.1  0.8 │ ← s₃
e  │ └─────────────┘
s
↓

Q-Learning Update:
Current: Q(s,a) = 0.5
Experience: r = 1, s' → max Q(s',a') = 0.8
New: Q(s,a) ← 0.1[1 + 0.9×0.8] = 0.1[1.72] = 0.172

Exploration vs Exploitation:
ε-greedy Policy:

High ε (Exploration):     Low ε (Exploitation):
┌─────────────┐          ┌─────────────┐
│ 90% Random  │          │ 10% Random  │
│ 10% Greedy  │          │ 90% Greedy  │
└─────────────┘          └─────────────┘
    Early Learning          Converged Policy

Learning Progress:
Cumulative Reward
        ↑
        │      ╭────────
        │     ╱         
        │    ╱          
        │   ╱           
        │  ╱            
        │ ╱             
        +───────────────→ Episodes
        0               ∞
     Exploration      Exploitation
```

---

## Summary

This document presents the mathematical foundations of key machine learning algorithms, from basic supervised learning to advanced deep learning and reinforcement learning. Each algorithm is accompanied by:

1. **Mathematical formulas** - The core equations that define the algorithm
2. **Visual representations** - Diagrams showing how the algorithms work
3. **Learning dynamics** - How the algorithms improve through training

These algorithms form the backbone of modern AI systems, enabling machines to learn from data, make predictions, and optimize decision-making processes across various domains.

**Key Algorithm Categories:**
- **Supervised Learning**: Linear/Logistic Regression, Softmax
- **Deep Learning**: CNNs, LSTMs, Attention Mechanisms  
- **Optimization**: Gradient Descent, Backpropagation
- **Reinforcement Learning**: Value Iteration, Q-Learning

Understanding these mathematical foundations is crucial for developing, debugging, and improving machine learning systems in practice.