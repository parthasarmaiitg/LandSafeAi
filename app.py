"""
LANDSAFE AI - Flask Web Application & API
Serves the interactive dashboard and exposes ML prediction, metrics, and Dijkstra routing APIs.
"""
import json
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from routing import load_graph, dijkstra_smart_route

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=BASE_DIR)
GRAPH = load_graph(os.path.join(BASE_DIR, "data", "road_network_segments.csv"))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
MODEL = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/api/metrics")
def get_metrics():
    with open(os.path.join(BASE_DIR, "model_metrics.json"), encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model_available": MODEL is not None,
                    "data_mode": "illustrative_sample"})


@app.route("/api/route", methods=["POST"])
def get_route():
    data = request.get_json() or {}
    start = data.get("start", "Shillong (Polo Ground)")
    end = data.get("end", "Silchar (ISBT Approach)")
    try:
        risk_weight = float(data.get("risk_weight", 3.0))
        if not 0 <= risk_weight <= 20:
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"error": "risk_weight must be a number between 0 and 20"}), 400
    closed_nodes = data.get("closed_nodes", [])
    if not isinstance(closed_nodes, list) or any(not isinstance(n, str) for n in closed_nodes):
        return jsonify({"error": "closed_nodes must be a list of node names"}), 400
    if start not in GRAPH or end not in GRAPH:
        return jsonify({"error": "Unknown start or end node"}), 400
    result = dijkstra_smart_route(GRAPH, start, end, risk_weight=risk_weight, closed_nodes=closed_nodes)
    if result is None:
        return jsonify({"error": "No available route found"}), 404
    return jsonify(result)


@app.route("/api/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return jsonify({"error": "Run train_model.py first to generate model.pkl"}), 400
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object with the model input fields"}), 400
    expected = list(MODEL.feature_names_in_)
    missing = [name for name in expected if name not in payload]
    if missing:
        return jsonify({"error": "Missing required input fields", "missing_fields": missing}), 400
    df = pd.DataFrame([payload])
    try:
        prob = float(MODEL.predict_proba(df[expected])[0][1])
    except (TypeError, ValueError) as exc:
        return jsonify({"error": "Input values do not match the trained model features", "detail": str(exc)}), 400
    pred = int(prob >= 0.5)
    return jsonify({
        "landslide_prediction": pred,
        "landslide_probability": round(prob, 4),
        "risk_category": (
            "Very High" if prob >= 0.75 else
            "High" if prob >= 0.50 else
            "Moderate" if prob >= 0.25 else
            "Low"
        )
    })


if __name__ == "__main__":
    app.run(debug=False, port=5000)
