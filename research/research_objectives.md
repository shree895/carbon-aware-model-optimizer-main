
# Carbon-Aware Search-Based Optimization
## Research Objectives

### 1. Research Problem

Machine learning models are generally optimized for predictive
accuracy, often without considering their total environmental
cost during training and inference.

This research investigates search-based optimization
techniques for identifying machine learning configurations
that balance predictive accuracy, energy consumption
and carbon emissions.

### 2. Primary Objective

To develop and evaluate a search-based optimization
framework for selecting environmentally efficient
machine learning configurations.

### 3. Research Questions

RQ1. How do different search algorithms perform when
optimizing accuracy, energy and carbon emissions?

RQ2. Which search algorithm discovers efficient model
configurations with the lowest search overhead?

RQ3. How do model optimization techniques affect
training and inference energy differently?

RQ4. Can an adaptive carbon-budgeted search strategy
improve the efficiency of model configuration search?

RQ5. How does inference workload affect the selection
of an environmentally efficient model?

### 4. Algorithms to Investigate

- Random Search
- Bayesian Optimization
- NSGA-II
- Particle Swarm Optimization
- Multi-Objective Particle Swarm Optimization

### 5. Proposed Contribution

Carbon-Budgeted Adaptive Search (CBAS).

The proposed method will investigate adaptive candidate
selection based on predicted model performance,
environmental cost and available search budget.

### 6. Experimental Environment

- Dataset: CIFAR-10
- Framework: PyTorch
- Hardware: NVIDIA RTX 4050 Laptop GPU
- Model: Baseline CNN
- Evaluation: Training and inference
- Metrics: Accuracy, energy, carbon emissions,
  latency, memory and model size.

### 7. Expected Outcome

A comparative experimental framework and an evaluated
carbon-aware search strategy for machine learning
model optimization.
