# 🚦 Machine Learning-Based Accident Hotspot Prediction System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://accident-hotspot-fsgsq77vn2sxtexmp4kfy3.streamlit.app)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E.svg)](https://scikit-learn.org/)

An interactive, decision-support web application that analyzes UK Department for Transport (DfT) road safety collision data to identify geographic accident hotspots, visualize risk factors, and predict relative risk levels (**Low / Medium / High**) with confidence scores and tailored safety advisories.

### 🔗 **[Live Demo: Launch Streamlit Dashboard](https://accident-hotspot-fsgsq77vn2sxtexmp4kfy3.streamlit.app)**

---

##  Key Features 
* **Interactive Overview & Weather Analysis:** Explore 101,500+ collision records filtered by year and severity across hourly, weekday, monthly, and **weather condition** charts.
* **Geospatial Hotspot Mapping:** Interactive density heatmap (`open-street-map`) and a Top 20 ranking of high-concentration 1 km (0.01° × 0.01°) grid cells.
* **Model Evaluation Dashboard:** Side-by-side comparison of **Decision Tree (Baseline)** vs. **Random Forest** classifiers with Accuracy, Macro F1, confusion matrix, and feature importance charts.
* **Decision-Support Risk Predictor:**
  * Predicts relative risk (**Low / Medium / High**) with **color-coded alerts** and **exact confidence percentages** (`predict_proba`).
  * Generates **actionable safety advisories** tailored to the predicted risk category.
  * Displays class probability distribution in real time.
* **One-Click Report Export:** Sidebar **Download Filtered Data (CSV)** button to export customized collision reports directly from the dashboard.
* **Performance Optimized:** Uses `@st.cache_data` for dataset loading and `@st.cache_resource` for model caching to keep slider and filter interactions instant.

---

##  Tech Stack
| Category | Technologies Used |
| :--- | :--- |
| **Language** | Python 3.12 |
| **Web Framework** | Streamlit |
| **Data Processing** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn (`DecisionTreeClassifier`, `RandomForestClassifier`), Joblib |
| **Visualization** | Plotly Express (`bar`, `line`, `density_map`, `imshow`), PyDeck |
| **Deployment** | Streamlit Community Cloud, GitHub |

---

##  Dataset
* **Source:** [UK Department for Transport — Road Safety Data (GOV.UK)](https://www.gov.uk/government/statistics/road-safety-data)
* **File Used:** `Road Safety Data - Collisions - 2025` (101,523 validated records)
* **Note:** Keep `"collision"` in the filename when placing raw CSV file(s) inside the `data/` folder.

---

##  Project Structure
```text
accident-hotspot/
├── app.py               # Streamlit dashboard (caching, EDA, maps, predictor, advisories, CSV export)
├── prepare_data.py      # Data cleaning, 0.01° grid mapping, and risk labeling
├── train_model.py       # Model training & evaluation (Decision Tree vs. Random Forest)
├── requirements.txt     # Pinned project dependencies (scikit-learn==1.6.1)
├── data/                # Raw DfT CSV and generated clean.csv
└── models/              # Saved model.joblib and metrics.json
