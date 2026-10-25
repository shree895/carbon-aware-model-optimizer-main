🌱 Carbon-Aware Model Optimizer

Building AI that cares about more than accuracy.

AI models are becoming more powerful, but running them also consumes computing resources and energy. As AI continues to grow, we need to think not only about how well a model performs, but also about how efficiently it uses resources.

Carbon-Aware Model Optimizer is a project that explores how model optimization techniques can help balance predictive accuracy, model size, energy consumption, and estimated carbon emissions.

Our goal is simple: find a more environmentally efficient AI model without sacrificing more accuracy than necessary.

🔗 Live Dashboard: "Explore the Carbon-Aware Model Optimizer" (https://carbon-aware-model-optimizer-main-mmncbra4thdzygwunbgbwu.streamlit.app/)

---

🎯 What are we trying to solve?

Traditionally, machine learning models are often compared mainly by their accuracy. However, a model's environmental cost matters too.

A model might deliver good predictions but require more computing resources than necessary. In some cases, an optimized model can offer similar performance while being smaller or more efficient to run.

This project explores that trade-off by comparing different versions of a model and using their measured performance and estimated environmental impact to support more informed model selection.

💡 Our approach

We use the CIFAR-10 image classification dataset to experiment with a baseline Convolutional Neural Network (CNN) and optimization techniques.

Our current work includes:

- Baseline model: Establishing a reference point for accuracy, model size, and inference performance.
- Pruning: Removing or zeroing less important model weights to explore the effect on model performance.
- Quantization: Representing model weights with lower-precision numerical formats to reduce storage requirements.
- Environmental estimation: Estimating energy consumption and associated CO₂-equivalent emissions.
- Model comparison: Bringing the results together to understand the trade-offs between accuracy, efficiency, and environmental impact.
- Interactive dashboard: Presenting the results through a web interface so they are easier to explore and understand.

The longer-term objective is to develop a model selection process that identifies an environmentally efficient option while meeting a specified accuracy requirement.

📊 Current experimental results

We trained and evaluated our initial models on CIFAR-10. The following table summarizes the results obtained so far.

Model| Accuracy| Model size
Baseline CNN| 75.61%| 2.371 MB
Pruned CNN| 74.93%| 2.371 MB
Dynamic INT8 quantized model| 75.62%| 0.865 MB

What do these results tell us?

- Baseline CNN: Provides the reference accuracy and model size for comparison.
- Pruned CNN: Shows a small accuracy decrease. Its saved checkpoint size remains unchanged because the pruned weights are still stored in a dense model format.
- Dynamic INT8 quantized model: Achieves 75.62% accuracy while reducing the saved model size by approximately 63.5% compared with the baseline.

These initial results demonstrate why optimization needs to be evaluated carefully. A technique may reduce model size without automatically reducing the size of a saved dense checkpoint, and improvements in storage do not necessarily translate into equivalent energy savings.

Note: These are current experimental results, not final benchmark claims. Further testing is needed to establish fair comparisons across hardware and runtime conditions.

🌍 Looking beyond accuracy

A central part of this project is exploring how computational efficiency relates to environmental impact.

We estimate energy consumption using inference time and an assumed power value:

[
E_{\mathrm{Wh}}=\frac{P_{\mathrm{W}}\times t_{\mathrm{s}}}{3600}
]

Estimated carbon emissions are calculated from energy consumption and an assumed electricity-grid carbon intensity:

[
CO_2e_{\mathrm{g}}=
\frac{E_{\mathrm{Wh}}}{1000}
\times I_{\mathrm{g/kWh}}
]

For our preliminary estimates, we use assumed power values of 30 W for GPU execution and 15 W for CPU execution, with a grid carbon intensity of 700 g CO₂e/kWh.

These calculations help us explore the relationship between inference performance, energy use, and emissions. However, they are estimates rather than direct power measurements. Because some experiments use different hardware, the current environmental comparisons should be treated as preliminary.

Our next step is to improve measurement consistency by controlling hardware, batch size, warm-up runs, and repeated inference tests.

🖥️ Interactive dashboard

We have also developed and deployed a Streamlit dashboard to make the project results accessible through a web browser.

The dashboard brings our model comparisons and environmental estimates into one place, helping users explore the differences between model configurations without needing to inspect every experiment manually.

Try it here: "Open the live dashboard" (https://carbon-aware-model-optimizer-main-mmncbra4thdzygwunbgbwu.streamlit.app/)

🛠️ Technology stack

- Python — Main programming language
- PyTorch — Model development and experimentation
- Torchvision — Dataset utilities and image-processing support
- CIFAR-10 — Image classification dataset
- Pandas — Organizing and comparing experimental results
- Streamlit — Interactive dashboard
- Plotly — Data visualization

📁 Project structure

carbon-aware-model-optimizer-main/
│
├── dashboard/
│   └── app.py
│
├── data/
│
├── evaluations/
│
├── experiments/
│
├── models/
│   ├── baseline_cnn.pth
│   ├── pruned_cnn.pth
│   └── quantized_linear_int8.pth
│
├── notebooks/
│   └── 01_baseline.ipynb
│
├── optimization/
│
├── results/
│   ├── accuracy_comparison.png
│   ├── carbon_comparison.png
│   ├── energy_carbon_estimates.json
│   ├── model_comparison.json
│   ├── model_selector_results.json
│   └── model_size_comparison.png
│
├── requirements.txt
└── README.md

The folders contain the project's notebooks, model checkpoints, optimization work, and experimental outputs. The CIFAR-10 dataset itself is excluded from Git to avoid committing large dataset files.

🚀 Run the dashboard locally

You can explore the dashboard on your own machine.

1. Clone the repository

git clone https://github.com/shree895/carbon-aware-model-optimizer-main.git
cd carbon-aware-model-optimizer-main

2. Create and activate a virtual environment

Windows PowerShell:

python -m venv .venv
.\.venv\Scripts\Activate.ps1

macOS or Linux:

python3 -m venv .venv
source .venv/bin/activate

3. Install the dashboard dependencies

python -m pip install -r requirements.txt

4. Start the dashboard

streamlit run dashboard/app.py

Streamlit will provide a local URL, usually "http://localhost:8501", where you can open the dashboard.

🔬 Current status and future work

The project has progressed from baseline model training to optimization experiments and a publicly deployed dashboard. There is still work to do before we can make strong claims about environmental improvements.

Our planned next steps include:

- Improving the consistency and reliability of energy and carbon estimates.
- Evaluating model inference under controlled conditions.
- Refining model selection based on accuracy and environmental constraints.
- Exploring additional optimization techniques, including knowledge distillation.
- Improving the dashboard and documenting the experimental methodology.
- Investigating how the approach can be extended to other models and datasets.

🌿 Why this project matters

We believe that building better AI should involve more than improving accuracy alone. Storage, computational cost, energy consumption, and environmental impact deserve consideration too.

This project is our attempt to explore that idea through practical experiments, transparent comparisons, and an interactive tool.

It is a work in progress, and we intend to keep improving it as we learn more from the results.

🎯 Sustainable Development Goals

This project primarily supports UN Sustainable Development Goal 13: Climate Action, with connections to:

- SDG 7 — Affordable and Clean Energy
- SDG 9 — Industry, Innovation and Infrastructure
- SDG 12 — Responsible Consumption and Production

---

Built as a final-year academic project exploring greener and more efficient AI. 🌱

