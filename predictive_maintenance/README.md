# Predictive Maintenance Platform

This project is a production-ready educational platform for predictive maintenance built for ENSAM Meknes 4th-year AI coursework (Prof. ZAKI Smail). It combines CMAPSS-based modeling (diagnosis + RUL prognosis) with a live Streamlit dashboard for monitoring, benchmarking, and maintenance decision support.

## Installation

1. Open a terminal in the `predictive_maintenance` folder.
2. Create and activate a Python 3.10+ virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Train Models

Run the training modules independently:

```bash
python models/train_classifier.py
python models/train_regressor.py
```

Use `--force` to retrain if saved artifacts already exist:

```bash
python models/train_classifier.py --force
python models/train_regressor.py --force
```

## Launch Dashboard

```bash
streamlit run app/Main.py
```

## Pages Description

1. **Home (Vue Globale)**: Fleet-level machine health cards with status badges, health index gauges, latest RUL, and simulation start.
2. **Monitoring**: Sequential real-time sensor stream (S2/S3/S4), live RMS/Kurtosis/Peak-to-Peak, FFT spectrum, and threshold-based anomaly visualization.
3. **IA Lab**: Full benchmark table for 5 RUL models (MAE/RMSE/R2), actual-vs-predicted and residual analytics, plus RF/SVM confusion matrices.
4. **Prognosis**: Health Index trajectory, RUL countdown with ±15% confidence display, prescription panel, and active model switching.
5. **Log**: Persistent session event log (anomaly/RUL/maintenance), sortable color-coded table, CSV export, and resolve workflow.
6. **AI Assistant**: Intelligent chatbot powered by Groq — expert in predictive maintenance, CMAPSS data, ML models, and platform analytics. Context-aware with live platform data.

## AI Assistant Setup

1. Get a free Groq API key at https://console.groq.com/keys
2. Launch the dashboard and navigate to the **Assistant** page.
3. Enter your Groq API key in the sidebar configuration panel.
4. Choose your preferred model (Llama 3.3 70B, Llama 3.1 8B, Mixtral 8x7B, or Gemma2 9B).
5. Start chatting with MaintenanceGPT about fleet health, model performance, sensor analysis, and more.

## Dataset Attribution

NASA CMAPSS Turbofan Engine Degradation Simulation Data Set (FD001 subset), commonly distributed as `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt`.