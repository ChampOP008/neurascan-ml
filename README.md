<div align="center">

# 🧠 NeuraScan ML

**In-Browser Machine Learning Training, Evaluation & Real-Time Inference Studio**

[![Live Demo](https://img.shields.io/badge/Live_Demo-neurascan--ml--abhay.netlify.app-00C7B7?style=for-the-badge&logo=netlify&logoColor=white)](https://neurascan-ml-abhay.netlify.app)
[![Machine Learning](https://img.shields.io/badge/AI_%2F_ML-Client_Side-A78BFA?style=for-the-badge)](#)
[![React](https://img.shields.io/badge/React-19-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-v4-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)

[Algorithms](#-implemented-algorithms) • [Interactive Studio](#-interactive-studio) • [Project Structure](#-project-structure) • [Run Locally](#-run-locally)

</div>

---

## 🧪 Overview

**NeuraScan ML** is a zero-backend Machine Learning playground that trains real statistical and ML models directly in the browser using pure JavaScript math—letting users tune hyperparameters, inspect convergence curves & confusion matrices, and run live slider-driven inference.

## 🤖 Implemented Algorithms

| Task | Algorithm | Built-in Dataset | Metrics & Visuals |
| :--- | :--- | :--- | :--- |
| 🚦 **Classification** | **Logistic Regression** (Gradient Descent + Sigmoid) | *Cloud Workload Anomaly Classifier* (`CPU %`, `Memory %`, `5xx Errors`) | Accuracy, Precision, Recall, Confusion Matrix (`TP/FP/TN/FN`), Log-Loss Curve |
| 📈 **Regression** | **Multivariate Linear Regression** (Normalized Gradient Descent) | *Cloud Compute Cost Regression* (`vCPU`, `SSD TB`, `Network Egress`) | `R²` Score, `RMSE`, Actual vs. Predicted comparison, RMSE Convergence Curve |
| 🎯 **Clustering** | **K-Means Clustering** (`k = 2..4` centroids) | *Traffic Latency Segmentation* (`Requests/s` vs `P95 Latency ms`) | Interactive 2D Cluster Scatter Plot & nearest-centroid assignment |

## ✨ Interactive Studio

- **Hyperparameter Controls**: Adjust **Learning Rate** (`0.05 – 0.60`), **Training Epochs** (`20 – 260`), or **Clusters (`K`)** and watch metrics and SVG loss curves update instantaneously.
- **Live Inference Sliders**: Drag feature inputs to see predicted anomaly probability (`%`), forecasted monthly cloud spend (`$`), or cluster assignment in real time.

## 📂 Project Structure

```text
neurascan-ml/
├── src/
│   ├── utils/
│   │   └── mlEngine.js   # Z-score normalization, Logistic/Linear GD & K-Means engine
│   ├── App.jsx           # Hyperparameter tuning, SVG charts & live inference UI
│   ├── index.css
│   └── main.jsx
├── index.html
├── netlify.toml
└── package.json
```

## 💻 Run Locally

```bash
git clone https://github.com/ChampOP008/neurascan-ml.git
cd neurascan-ml
npm install
npm run dev
```

Build for production:

```bash
npm run build
```

## 👤 Author

**Abhay Dinesh Naik** — MCA Candidate · Cloud & Full-Stack Developer  
🐙 [github.com/ChampOP008](https://github.com/ChampOP008) · 📧 `nabhay858@gmail.com`
