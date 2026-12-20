Predictive Maintenance AI 🔧

An end-to-end machine learning application that predicts industrial equipment failure from real-time sensor telemetry. Built with a Random Forest classifier and deployed via an interactive Streamlit dashboard for live machine health monitoring.

Business Problem & Impact

Unplanned machine downtime costs manufacturing facilities thousands of dollars per hour. This solution shifts maintenance from reactive to predictive by analyzing operational sensor data—identifying potential failures before breakdowns occur.

Key Features

• Failure Prediction Engine: Classifies machine states and calculates failure probabilities using a trained Random Forest model (model.pkl).
• Interactive Health Dashboard: Real-time Streamlit UI allowing operators to input sensor readings (torque, rotational speed, temperature, tool wear) and visualize risk levels.
• Modular ML Pipeline: Clean separation between data preprocessing, model training (train.py), and inference serving (app.py).

Tech Stack

• Machine Learning: Scikit-Learn (Random Forest), Pandas, NumPy
• Frontend & Deployment: Streamlit
• Language: Python 3.12+

Dataset

Trained on the AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository), which simulates industrial milling machine sensor telemetry across 10,000 data points.

 Run Locally

1. Clone the repositorybash
git clone https://github.com/sandeshhavale/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
Use code with caution.
2. Create and activate a virtual environmentbash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
Use code with caution.
3. Install dependenciesbash
pip install -r requirements.txt
Use code with caution.
4. Prepare the dataset
Ensure the dataset file is placed at data/ai4i2021.csv before training.
5. Train the modelbash
python train.py
Use code with caution.
(This trains the Random Forest classifier and serializes it to model.pkl)
6. Launch the dashboardbash
streamlit run app.py
Use code with caution.
Open your browser to http://localhost:8501.

Project Structure

Show Code
Download diagram SVG
