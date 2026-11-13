# Predictive Maintenance AI 🔧

Predicts machine failure from sensor data using Random Forest,
with a Streamlit dashboard showing machine health.

## Run locally
python -m venv venv
venv\Scripts\activate        # Windows (source venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
python train.py              # trains and saves model.pkl
streamlit run app.py         # opens dashboard at localhost:8501

## Dataset
AI4I 2020 Predictive Maintenance Dataset (UCI ML Repository).
Place `data/ai4i2021.csv` before training.

## Deployed at
<your-streamlit-app-url>