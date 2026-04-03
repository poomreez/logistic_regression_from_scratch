# Logistic Regression from Scratch

This project implements a **Logistic Regression** model from scratch using Python and NumPy. It focuses on binary classification and demonstrates a rigorous approach to handling common machine learning challenges like overfitting, feature scaling, and numerical stability.

## 🛠 Features & Highlights
* **Custom Sigmoid & Log Loss**: Built-in implementation of the Sigmoid activation function and Binary Cross-Entropy loss.
* **L2 Regularization (Ridge)**: Integrated penalty term to prevent weights from exploding, ensuring better generalization on smaller datasets.
* **Flexible Decision Threshold**: Unlike standard implementations that lock the threshold at 0.5, this model allows dynamic thresholding during inference.
* **Feature Scaling**: Includes an internal `feature_scaling` method to standardize data, which is crucial for Gradient Descent convergence.
* **Zero-Library Core**: The core logic of the model is implemented using only NumPy.

## 🧪 Experimentation & Insights
The project includes a detailed analysis within `experiment.ipynb`, simulating a real-world scenario with 1,000 samples and 10 features:

1.  **Sabotage Test**: Two features were intentionally scaled by extreme factors (x10,000 and x0.001). The model successfully normalized these differences to achieve a mean of 0.00 and standard deviation of 1.00.
2.  **The "Silent Bug" Milestone**: During development, an initial issue where the learning curve trended upwards was identified as a mathematical error in the cost function formula (a missing negative sign). Correcting this led to a perfectly smooth, monotonic decrease in cost.
3.  **Optimal Convergence**: Through tuning, the model was found to reach its "Sweet Spot" (convergence) around **300–400 iterations** with a Learning Rate of **0.1**.

## 📊 Benchmarking: Scratch vs. Scikit-learn
The implementation was validated against Scikit-learn’s `LogisticRegression`.

| Metric | Custom Model (Scratch) | Scikit-learn |
| :--- | :--- | :--- |
| **Accuracy (Validation)** | **~88%** | **~88%** |
| **Prediction Consistency** | **Identical** | **Identical** |

*Note: Results confirm that the manual Gradient Descent logic reaches the same global minimum as optimized industry libraries.*

## 📈 Key Results
* **Robust Learning Curve**: After resolving the cost function bug, the model exhibits a classic convergence curve, flattening out well before the 1,000th iteration.
* **Zero Overfitting**: By comparing Train MAE and Test MAE, the model shows high fidelity without "memorizing" the noise, even when tested on smaller manually-created datasets.

## 📁 Project Structure
* `src/logistic_regression.py`: The core class containing `fit`, `predict`, and `sigmoid` methods.
* `notebooks/experiment.ipynb`: A step-by-step notebook covering data generation, scaling verification, hyperparameter tuning, and benchmarking.

## 🚀 How to Run
1.  Clone the repo: `git clone https://github.com/poomreez/logistic_regression_from_scratch.git`
2.  Install dependencies: `pip install -r requirements.txt`.
3.  Run `experiment.ipynb` to visualize the training process and decision boundaries.
