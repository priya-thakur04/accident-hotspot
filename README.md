# Machine Learning-Based Accident Hotspot Prediction System

## Run
1. `python -m venv venv` then activate it (Windows: `venv\Scripts\activate`)
2. `pip install -r requirements.txt`
3. Download DfT Road Safety Data **Collisions** CSV file(s) into `data/`
   (source: https://www.gov.uk/government/statistics/road-safety-data). Keep "collision" in the file name.
4. `python prepare_data.py` then `python train_model.py`
5. `streamlit run app.py`

## How it works
- prepare_data.py: cleaning, time features, 0.01 degree grid cells (hotspots), Low/Medium/High label.
  Rule: cell count <= median = Low; <= 90th percentile = Medium; above = High.
- train_model.py: Decision Tree baseline vs Random Forest; metrics saved to models/metrics.json.
  Features exclude coordinates, so the model learns which conditions (time, road, weather) resemble high-risk areas.
- app.py: dashboard (overview, hotspot map, model evaluation, predictor).

## Limitations
Historical concentration is not causation. Output is a relative risk category, not a certainty.
