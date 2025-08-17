# KNN Categorical Classification with Outlier Removal and Class Balancing

## 🎯 Problem Statement and Goal of Project

This project explores the application of the **K-Nearest Neighbors (KNN)** algorithm on a real-world telecom dataset with categorical and numerical features. The primary goals are:

* To classify customers into predefined categories using KNN.
* To improve prediction quality by:

  * Removing outliers using statistical techniques.
  * Ensuring class balance for fair evaluation.

---

## 🛠 Solution Approach

The project implements a clean and thoughtful ML pipeline with the following stages:

1. **Data Loading & Inspection**: Load customer data from a CSV file and review basic statistics.
2. **Outlier Removal**: Apply the **IQR method** to eliminate outliers across all numeric features.
3. **Class Balancing**: Use **undersampling** to create a balanced dataset across all target classes.
4. **Feature Scaling**: Normalize the features using `StandardScaler` to ensure fair distance calculation in KNN.
5. **Train/Test Split**: Split the data with a 70/30 ratio using `train_test_split`.
6. **Model Training**: Fit a **KNN classifier** with a default `k=3`.
7. **Evaluation**:

   * Accuracy measurement
   * Confusion matrix
8. **Hyperparameter Tuning**: Plot error rate across `k = 1 to 49` to find the optimal value.

---

## 🧰 Technologies & Libraries Used

* Python 3
* `pandas`, `numpy` — data processing
* `scikit-learn` — modeling, preprocessing, evaluation
* `matplotlib`, `seaborn` — visualization

---

## 📁 Dataset Description

* **Name**: `teleCust1000t.csv`
* **Rows**: \~1000 customer records
* **Target variable**: `custcat` (Customer Category)
* **Features**: 11 numerical/categorical attributes including:

  * `region`, `tenure`, `age`, `income`, `gender`, etc.

> 📌 *Note: Dataset path is local. You must download or relocate the CSV to the notebook’s directory to run it.*

---

## ⚙️ Installation & Execution Guide

1. Clone the repository or download the `.ipynb` notebook file.
2. Install the required Python packages:

   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```
3. Launch the notebook using Jupyter:

   ```bash
   jupyter notebook 01_KNN-Categoric-Classification.ipynb
   ```

---

## 📊 Key Results / Performance

* **Initial accuracy (k=3):** \~84%
* **After preprocessing (outlier removal + balancing):** improved consistency
* **Hyperparameter tuning:** Optimal error observed around `k=13`
* **Confusion matrix** confirms significant improvement in class-level prediction fairness after balancing.

---

## 📸 Sample Outputs

* ✅ Outlier filtering using IQR
* ✅ Balanced dataset with equal class representation
* ✅ Accuracy metric output
* ✅ Confusion matrix heatmap
* ✅ Plot: Error rate vs. `k` (number of neighbors)

---

## 📚 Additional Learnings / Reflections

* Removing **outliers** improved model stability and generalization.
* **Class balancing** prevented biased predictions toward overrepresented categories.
* The project reinforced the impact of **data preprocessing** on distance-based algorithms like KNN.
* Visual tuning of `k` helped understand the **bias-variance trade-off**.

---

## 👤 Author

## mehran Asgari

**Email:** [imehranasgari@gmail.com](mailto:imehranasgari@gmail.com)
**GitHub:** [https://github.com/imehranasgari](https://github.com/imehranasgari)

---

## 📄 License

This project is licensed under the Apache 2.0 License – see the `LICENSE` file for details.

---

> 💡 *Some interactive outputs (e.g., plots, widgets) may not display correctly on GitHub. If so, please view this notebook via [nbviewer.org](https://nbviewer.org) for full rendering.*

---
