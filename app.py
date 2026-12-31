"""Streamlit dashboard. Run: streamlit run app.py"""
import json, joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Accident Hotspot Prediction", layout="wide")
st.title("Machine Learning-Based Accident Hotspot Prediction System")

WEATHER = {1: "Fine", 2: "Raining", 3: "Snowing", 4: "Fine + high winds", 5: "Raining + high winds",
           6: "Snowing + high winds", 7: "Fog or mist", 8: "Other", 9: "Unknown", -1: "Unknown"}
LIGHT = {1: "Daylight", 4: "Darkness - lights lit", 5: "Darkness - lights unlit",
         6: "Darkness - no lighting", 7: "Darkness - unknown", -1: "Unknown"}
SURFACE = {1: "Dry", 2: "Wet or damp", 3: "Snow", 4: "Frost or ice", 5: "Flood", 9: "Unknown", -1: "Unknown"}
URBAN = {1: "Urban", 2: "Rural", 3: "Unallocated", -1: "Unknown"}
ROAD = {1: "Roundabout", 2: "One way street", 3: "Dual carriageway", 6: "Single carriageway",
        7: "Slip road", 9: "Unknown", 12: "One way / slip road", -1: "Unknown"}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

@st.cache_data
def load():
    return pd.read_csv("data/clean.csv")

@st.cache_resource
def load_model():
    with open("models/metrics.json") as f_metrics:
        m = json.load(f_metrics)
    b = joblib.load("models/model.joblib")
    return m, b

try:
    df = load()
    metrics, bundle = load_model()
except FileNotFoundError:
    st.error("Run `python prepare_data.py` and then `python train_model.py` first.")
    st.stop()

years = sorted(df["year"].unique())
sel = st.sidebar.multiselect("Year", years, default=years)
sev = st.sidebar.multiselect("Severity (1=Fatal, 2=Serious, 3=Slight)", [1, 2, 3], default=[1, 2, 3])
f = df[df["year"].isin(sel) & df["accident_severity"].isin(sev)]

# Download button in the sidebar so it is always accessible
st.sidebar.divider()
st.sidebar.download_button(
    label="📥 Download Filtered Data (CSV)",
    data=f.to_csv(index=False).encode("utf-8"),
    file_name="filtered_accidents.csv",
    mime="text/csv",
)

t1, t2, t3, t4 = st.tabs(["Overview", "Hotspots", "Model evaluation", "Predict risk"])

with t1:
    a, b, c = st.columns(3)
    a.metric("Accidents", f"{len(f):,}")
    b.metric("Grid cells", f"{f['cell'].nunique():,}")
    c.metric("Busiest hour", f"{int(f['hour'].mode()[0]):02d}:00" if len(f) else "-")
    h = f["hour"].value_counts().sort_index().reset_index()
    h.columns = ["hour", "accidents"]
    st.plotly_chart(px.bar(h, x="hour", y="accidents", title="Accidents by hour of day"), use_container_width=True)
    l, r = st.columns(2)
    w = f["weekday"].map(dict(enumerate(DAYS))).value_counts().reindex(DAYS).reset_index()
    w.columns = ["day", "accidents"]
    l.plotly_chart(px.bar(w, x="day", y="accidents", title="By weekday"), use_container_width=True)
    m = f["month"].value_counts().sort_index().reset_index()
    m.columns = ["month", "accidents"]
    r.plotly_chart(px.line(m, x="month", y="accidents", markers=True, title="By month"), use_container_width=True)

    # New: Accidents by weather condition
    wc = f["weather_conditions"].map(WEATHER).fillna("Unknown").value_counts().reset_index()
    wc.columns = ["weather", "accidents"]
    st.plotly_chart(px.bar(wc, x="accidents", y="weather", orientation="h", title="Accidents by weather condition"),
                    use_container_width=True)

with t2:
    sample = f.sample(min(len(f), 50000), random_state=1)
    fig = px.density_map(sample, lat="latitude", lon="longitude", radius=6, zoom=5,
                         center=dict(lat=sample["latitude"].mean(), lon=sample["longitude"].mean()),
                         map_style="open-street-map", title="Accident density heatmap")
    st.plotly_chart(fig, use_container_width=True)
    top = (f.groupby(["cell", "cell_lat", "cell_lon"]).size().reset_index(name="accidents")
           .sort_values("accidents", ascending=False).head(20))
    st.subheader("Top 20 hotspot cells (about 1 km grid)")
    st.dataframe(top.rename(columns={"cell_lat": "lat", "cell_lon": "lon"}), use_container_width=True)
    st.caption("Hotspots show historical concentration, not causation.")

with t3:
    st.write(f"Best model: **{metrics['best']}**")
    rows = [{"Model": k, "Accuracy": round(v["accuracy"], 3), "Macro F1": round(v["macro_f1"], 3)}
            for k, v in metrics["results"].items()]
    st.table(pd.DataFrame(rows))
    cm = metrics["results"][metrics["best"]]["confusion_matrix"]
    st.plotly_chart(px.imshow(cm, x=metrics["labels"], y=metrics["labels"], text_auto=True,
                              labels=dict(x="Predicted", y="Actual"), title="Confusion matrix"),
                    use_container_width=True)
    imp = pd.Series(metrics["importance"]).sort_values().reset_index()
    imp.columns = ["feature", "importance"]
    st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h", title="Feature importance"),
                    use_container_width=True)

with t4:
    st.write("Choose conditions to estimate the **relative risk category** (Low / Medium / High).")
    def pick(label, mapping, col):
        present = [k for k in sorted(df[col].unique())]
        return st.selectbox(label, present, format_func=lambda k: mapping.get(k, str(k)))
    c1, c2, c3 = st.columns(3)
    hour = c1.slider("Hour", 0, 23, 8)
    day = c1.selectbox("Weekday", range(7), format_func=lambda i: DAYS[i])
    month = c1.slider("Month", 1, 12, 6)
    with c2:
        weather = pick("Weather", WEATHER, "weather_conditions")
        light = pick("Light", LIGHT, "light_conditions")
        surface = pick("Road surface", SURFACE, "road_surface_conditions")
    with c3:
        urban = pick("Area", URBAN, "urban_or_rural_area")
        road = pick("Road type", ROAD, "road_type")
        speed = st.selectbox("Speed limit", sorted(df["speed_limit"].unique()))
    junction = int(df["junction_detail"].mode()[0]); rclass = int(df["first_road_class"].mode()[0])
    if st.button("Predict"):
        row = pd.DataFrame([{"hour": hour, "weekday": day, "month": month, "speed_limit": speed,
                             "road_type": road, "junction_detail": junction, "first_road_class": rclass,
                             "light_conditions": light, "weather_conditions": weather,
                             "road_surface_conditions": surface, "urban_or_rural_area": urban}])[bundle["features"]]
        model = bundle["model"]
        probs = model.predict_proba(row)[0]
        pred = model.predict(row)[0]
        confidence = max(probs) * 100

        # Color-coded prediction + confidence + safety advisory
        if pred == "High":
            st.error(f" Predicted risk category: **{pred}** ({confidence:.1f}% confidence)")
            st.info("**Safety Advisory:** Reduce speed by 20%, maintain extra braking distance, and avoid sudden lane changes under these conditions.")
        elif pred == "Medium":
            st.warning(f" Predicted risk category: **{pred}** ({confidence:.1f}% confidence)")
            st.info("**Safety Advisory:** Stay alert near junctions and ensure proper headlight visibility.")
        else:
            st.success(f" Predicted risk category: **{pred}** ({confidence:.1f}% confidence)")
            st.info("**Safety Advisory:** Conditions are relatively safe. Continue following standard speed limits.")

        st.bar_chart(pd.Series(probs, index=model.classes_))
        st.caption("A risk category is a historical-pattern estimate. It does not mean an accident will or will not happen.")
