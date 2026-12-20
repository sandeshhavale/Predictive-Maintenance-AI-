# Predictive Maintenance AI

An end-to-end machine learning application that predicts industrial equipment failure from real-time sensor telemetry, built with a **Random Forest** classifier and deployed as an interactive **Streamlit** dashboard.

> **Live Demo:** [Insert Deployed App Link]

---

## Business Problem

Unplanned machine downtime costs manufacturing facilities thousands of dollars per hour. This project shifts maintenance from **reactive** to **predictive** by analyzing operational sensor data to identify potential failures before breakdowns occur.

## Key Features

- **Failure Prediction Engine** — Classifies machine states and outputs failure probabilities using a trained Random Forest model.
- **Interactive Health Dashboard** — Streamlit UI where operators input sensor readings (torque, rotational speed, temperature, tool wear) and visualize risk levels in real time.
- **Modular ML Pipeline** — Clean separation between data preprocessing, model training, and inference serving.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Machine Learning | Scikit-Learn (Random Forest), Pandas, NumPy |
| Frontend & Deployment | Streamlit |
| Language | Python 3.12+ |

## Dataset

Trained on the **[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/609/ai4i2020+predictive+maintenance+dataset)** (UCI Machine Learning Repository) — 10,000 simulated records of industrial milling machine sensor telemetry.

| Attribute | Details |
|-----------|---------|
| Target | `Machine failure` (binary: 0 / 1) |
| Features | Machine type, air temperature, process temperature, rotational speed, torque, tool wear |
| Class distribution | ~3.4% failures / ~96.6% healthy |

## Project Structure
   ├── data/
│ └── ai4i2021.csv # Sensor dataset
├── app.py # Streamlit dashboard application
├── train.py # Model training & serialization script
├── model.pkl # Saved Random Forest model
└── requirements.txt # Project dependencies

python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate   

pip install -r requirements.txt   

## Train the model
python train.py

Trains the Random Forest classifier and serializes it to model.pkl.
python train.py   

## Launch the dashboard
streamlit run app.py
Open your browser to http://localhost:8501.
