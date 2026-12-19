# LANDSAFE AI
AI-Based Landslide Prediction & Safer Route Recommendation System for the **Shillong → Jowai → Sonapur → Silchar corridor (Meghalaya–Assam, Northeast India).Normal app predicts shorter route but sometimes safety is most important so predict the safer route with shorter path instead

test it yourself once without installation
https://landgo.edgeone.dev/

## Features
- **Random Forest Prediction (`train_model.py`)** evaluated with **F1 Score** (5-Fold Stratified Cross-Validation & 25% Holdout Test Set).
- **Dijkstra Smart Routing (`routing.py` & Web UI)** comparing shortest vs. risk-weighted safer routes while excluding closed road sections (e.g., Sonapur Slope Section).
- **Interactive Leaflet Map (`index.html`)** with multiple tile providers (OpenStreetMap + CartoDB Voyager fallback), route overlays, and landslide risk markers.
- **Flask API (`app.py`)** serving `/api/predict`, `/api/route`, and `/api/metrics`.
- **Input validation** for prediction fields, route nodes, closures, and risk weight; `/api/health` reports service/model availability.
- **Transparent risk estimator** with range checks and explicit screening-index labeling, not presented as a probability.
- **Accessible responsive controls** with visible keyboard focus and mobile map sizing.
- **Route sensitivity colors** on each recommended road segment with a simple low-to-very-high legend and tap/click details.
- **Refreshed dashboard layout** with plain-language route controls, a simplified three-metric summary, and responsive light theme.

## Model Performance (Illustrative Dataset)
- **Dataset:** `data/landsafe_ai_training_set.csv` (40 rows, 21 columns)
- **5-Fold CV F1 Score:** `1.0000` (Accuracy `1.0000`)
- **25% Holdout Test F1 Score:** `0.9231` (Precision `0.8571`, Recall `1.0000`, Accuracy `0.9000`)
- *Important:* These CSVs use illustrative sample values, they are not updated in real time,we need to collect more and more data to improve this project
## Quick Start
### Option 1: Open Web App Directly
Open `index.html` in any modern web browser (works standalone with built-in JS Dijkstra routing and Leaflet map).

### Option 2: Run Full Python Backend
```bash
pip install -r requirements.txt
python train_model.py
python app.py
```
Then visit `http://127.0.0.1:5000`.

The prediction API expects every feature column used during training (excluding IDs, labels, date, and source); a missing-fields response lists the required columns. The web estimator is a separate heuristic screening index, not the model probability. Use verified representative data and validate on independent locations and time periods before relying on model output.

## Project phases
```
1. Phase 1 – Data collection
   Collect landslide records, road networks, rainfall and terrain datasets.
2. Phase 2 – Data preprocessing
   Clean, combine and prepare datasets.
3. Phase 3 – Machine learning
   Train and evaluate the landslide prediction model.
4. Phase 4 – Risk mapping
   Display model predictions on an interactive map.
5. Phase 5 – Route recommendation
   Calculate and compare route risks.
6. Phase 6 – Web application
   Connect the model, map and route system to a user-friendly dashboard.
7. Phase 7 – Testing and improvement
   Validate predictions, check route data and improve reliability.
```
## Project Structure
```
landsafe-ai/
├── index.html          # Fixed interactive web dashboard + Leaflet map + JS Dijkstra
├── app.py              # Flask backend API
├── train_model.py      # Random Forest training & F1 score evaluation
├── routing.py          # Python Dijkstra smart routing
├── model_metrics.json  # Saved F1 score & feature importance results
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
└── data/               # All CSV datasets
```
