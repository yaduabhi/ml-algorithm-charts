# Machine Learning Algorithms: Mathematical Formulas and Visualizations

## Table of Contents
1. Supervised Learning Algorithms
2. Optimization and Deep Learning Fundamentals  
3. Reinforcement Learning Algorithms

---

## I. Supervised Learning Algorithms

### 1. Linear Regression

**Linear Regression** predicts continuous values by computing a weighted sum of input features plus a bias term.

#### Mathematical Formulas:

**Model Prediction (Vectorized Form):**
$$\hat{y} = h_\theta(x) = \theta \cdot x \quad \text{or} \quad \hat{y} = \theta^T x$$

where $\theta$ is the parameter vector and $x$ is the feature vector with $x_0 = 1$.

**Mean Squared Error (MSE) Cost Function:**
$$\text{MSE}(X, h_\theta) = \frac{1}{m} \sum_{i=1}^{m} (\theta^T x^{(i)} - y^{(i)})^2$$

**Normal Equation (Closed-Form Solution):**
$$\theta = (X^T X)^{-1} X^T y$$

#### Visualization Concept:

- **Linear Relationship**: Data points scattered around a straight line
- **Cost Function**: Bowl-shaped surface with global minimum
- **Optimization**: Gradient descent follows path to minimum

### 2. Regularized Linear Models

**Regularization** adds penalty terms to prevent overfitting by constraining model weights.

#### Mathematical Formulas:

**Ridge Regression Cost Function (L2 penalty):**
$$J(\theta) = \text{MSE}(\theta) + \frac{\alpha}{2} \sum_{i=1}^{n} \theta_i^2$$

**Lasso Regression Cost Function (L1 penalty):**
$$J(\theta) = \text{MSE}(\theta) + \alpha \sum_{i=1}^{n} |\theta_i|$$

**Elastic Net Cost Function (L1 + L2 penalties):**
$$J(\theta) = \text{MSE}(\theta) + r\alpha \sum_{i=1}^{n} |\theta_i| + \frac{(1-r)}{2}\alpha \sum_{i=1}^{n} \theta_i^2$$

#### Key Concepts:

- **L1 Penalty**: Creates sparse solutions (diamond-shaped constraint)
- **L2 Penalty**: Creates smooth solutions (circular constraint)  
- **Trade-off**: Balances model complexity vs. fitting accuracy

### 3. Logistic Regression (Binary Classification)

**Logistic Regression** estimates the probability that an instance belongs to a particular class.

#### Mathematical Formulas:

**Logistic (Sigmoid) Function:**
$$\sigma(z) = \frac{1}{1 + \exp(-z)}$$

**Model Estimated Probability:**
$$p = h_\theta(x) = \sigma(x^T \theta)$$

**Cost Function (Log Loss):**
$$J(\theta) = -\frac{1}{m} \sum_{i=1}^{m} [y^{(i)} \log(p^{(i)}) + (1-y^{(i)}) \log(1-p^{(i)})]$$

**Partial Derivative:**
$$\frac{\partial J(\theta)}{\partial \theta_j} = \frac{1}{m} \sum_{i=1}^{m} [\sigma(\theta^T x^{(i)}) - y^{(i)}] x_j^{(i)}$$

#### Key Properties:

- **S-shaped curve**: Maps any real value to probability [0,1]
- **Decision boundary**: Linear separation in feature space
- **Convex cost**: Guarantees global minimum

### 4. Softmax Regression (Multiclass Classification)

**Softmax Regression** generalizes logistic regression to support multiple classes.

#### Mathematical Formulas:

**Softmax Score for Class k:**
$$s_k(x) = x^T \theta^{(k)}$$

**Softmax Function:**
$$p_k = \sigma(s(x))_k = \frac{\exp(s_k(x))}{\sum_{j=1}^{K} \exp(s_j(x))}$$

**Cross Entropy Cost Function:**
$$J(\Theta) = -\frac{1}{m} \sum_{i=1}^{m} \sum_{k=1}^{K} y_k^{(i)} \log(p_k^{(i)})$$

#### Key Features:

- **Probability distribution**: Outputs sum to 1 across all classes
- **Exponential normalization**: Amplifies differences between scores
- **Multi-class extension**: Handles K > 2 classes naturally

---

## II. Optimization and Deep Learning Fundamentals

### 1. Gradient Descent (GD)

**Gradient Descent** iteratively optimizes parameters by moving in the direction of steepest descent.

#### Mathematical Formula:

**Gradient Descent Step:**
$$\theta_{\text{next step}} = \theta - \eta \nabla_\theta J(\theta)$$

where $\eta$ is the learning rate.

**Batch Gradient Vector (for MSE):**
$$\nabla_\theta \text{MSE}(\theta) = \frac{2}{m} X^T (X\theta - y)$$

#### Optimization Dynamics:

- **Learning rate effects**: Too small (slow), too large (unstable)
- **Convergence**: Follows gradient to local/global minimum
- **Batch vs. stochastic**: Trade-off between accuracy and speed

### 2. Convolutional Neural Networks (CNN)

**CNNs** apply convolution operations to detect local features in data.

#### Mathematical Formula:

**Neuron Output Calculation:**
$$z_{i,j,k} = b_k + \sum_{u=0}^{f_h-1} \sum_{v=0}^{f_w-1} \sum_{k'=0}^{f_{n'}-1} x_{i',j',k'} \cdot w_{u,v,k',k}$$

where $i' = i \times s_h + u$ and $j' = j \times s_w + v$

#### Architecture Components:

- **Convolution**: Local feature detection with shared weights
- **Pooling**: Spatial dimension reduction and translation invariance
- **Hierarchical**: Low-level to high-level feature extraction

### 3. LSTM Cell

**LSTM** handles long sequences through gating mechanisms.

#### Mathematical Formula:

**Cell State Update:**
$$c^{(t)} = f^{(t)} \odot c^{(t-1)} + i^{(t)} \odot g^{(t)}$$

where:
- $f^{(t)}$ is forget gate
- $i^{(t)}$ is input gate  
- $g^{(t)}$ is candidate state
- $\odot$ is element-wise multiplication

#### Gate Functions:

- **Forget gate**: Decides what to discard from cell state
- **Input gate**: Controls what new information to store
- **Output gate**: Determines what parts to output

### 4. Scaled Dot-Product Attention

**Attention mechanism** allows models to focus on relevant parts of input sequences.

#### Mathematical Formula:

**Attention Function:**
$$\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_{\text{keys}}}}\right) V$$

#### Mechanism:

- **Queries (Q)**: What we're looking for
- **Keys (K)**: What we're comparing against  
- **Values (V)**: What we retrieve
- **Scaling**: Prevents softmax saturation

---

## III. Reinforcement Learning Algorithms

### 1. Bellman Optimality Equation (Value Iteration)

**Value Iteration** computes optimal state values in Markov Decision Processes.

#### Mathematical Formula:

**Bellman Optimality Equation:**
$$V^*(s) = \max_a \sum_{s'} T(s,a,s') [R(s,a,s') + \gamma \cdot V^*(s')]$$

where:
- $T(s,a,s')$ is transition probability
- $R(s,a,s')$ is reward function
- $\gamma$ is discount factor

#### Key Concepts:

- **Dynamic programming**: Breaks down problem into subproblems
- **Optimal policy**: Choose action that maximizes expected value
- **Convergence**: Iteratively improves value estimates

### 2. Q-Learning

**Q-Learning** learns optimal state-action values through experience.

#### Mathematical Formula:

**Q-Learning Update Rule:**
$$Q(s,a) \leftarrow \alpha[r + \gamma \cdot \max_{a'} Q(s',a')]$$

where:
- $\alpha$ is learning rate
- $r$ is immediate reward
- $\max_{a'} Q(s',a')$ is maximum future reward from next state

#### Learning Process:

- **Temporal difference**: Learns from prediction errors
- **Off-policy**: Learns optimal policy while following exploratory policy
- **Model-free**: No need for environment model

---

## Mathematical Formula Summary

### Core Linear Algebra Operations:

**Vector Operations:**
- Dot product: $x \cdot y = \sum_i x_i y_i$
- Matrix multiplication: $(AB)_{ij} = \sum_k A_{ik} B_{kj}$
- Transpose: $(A^T)_{ij} = A_{ji}$

**Calculus Foundations:**
- Chain rule: $\frac{\partial}{\partial x} f(g(x)) = f'(g(x)) \cdot g'(x)$
- Gradient: $\nabla f = [\frac{\partial f}{\partial x_1}, ..., \frac{\partial f}{\partial x_n}]^T$

**Probability and Statistics:**
- Expectation: $E[X] = \sum_x x P(X = x)$
- Conditional probability: $P(A|B) = \frac{P(A \cap B)}{P(B)}$

**Activation Functions:**
- Sigmoid: $\sigma(z) = \frac{1}{1 + e^{-z}}$
- ReLU: $\text{ReLU}(z) = \max(0, z)$
- Tanh: $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$

---

## Conclusion

This comprehensive overview presents the mathematical foundations of modern machine learning algorithms. Each formula represents years of research and optimization, forming the backbone of AI systems that power everything from search engines to autonomous vehicles.

**Key Takeaways:**

1. **Supervised Learning**: Builds on optimization theory and statistical learning
2. **Deep Learning**: Leverages calculus (backpropagation) and linear algebra
3. **Reinforcement Learning**: Combines dynamic programming with online learning

Understanding these mathematical principles enables practitioners to:
- Debug and improve existing models
- Develop novel algorithms for specific problems  
- Make informed decisions about model architecture and hyperparameters
- Bridge the gap between theory and practical applications

The visualizations and formulas provided here serve as both reference material and intuitive guides for understanding how these powerful algorithms transform data into intelligent behavior.