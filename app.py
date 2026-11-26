
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

from sensor import load_samples, simulate_sensor_reading
from smell_model import predict_odors


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="AI Smell Recognition",
    page_icon="👃",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent
CLASSIFIER_PATH = PROJECT_DIR / "data" / "smell_classifier.pkl"


# -----------------------------------
# LOAD MODELS AND DATA
# -----------------------------------

@st.cache_resource
def load_classifier():
    return joblib.load(CLASSIFIER_PATH)


@st.cache_data
def get_samples():
    return load_samples()


classifier = load_classifier()
samples = get_samples()


# -----------------------------------
# APPLICATION HEADER
# -----------------------------------

st.title("AI Smell Recognition System")

st.write(
    "Explore molecular odour predictions and a "
    "software-simulated electronic nose."
)

st.divider()


# -----------------------------------
# SAMPLE SELECTION
# -----------------------------------

sample_names = [
    sample["display_name"] for sample in samples
]

selected_name = st.selectbox(
    "Choose a smell sample",
    sample_names
)

selected_sample = next(
    sample for sample in samples
    if sample["display_name"] == selected_name
)


# -----------------------------------
# SIMULATED ELECTRONIC NOSE
# -----------------------------------

st.header("1. Simulated Electronic Nose")

humidity = st.slider(
    "Simulated humidity (%)",
    min_value=30,
    max_value=95,
    value=50
)

if st.button("Analyse smell", type="primary"):

    reading = simulate_sensor_reading(
        selected_sample,
        humidity=humidity
    )

    sensor_columns = [
        f"S{i}" for i in range(1, 9)
    ]

    sensor_data = pd.DataFrame(
        [reading],
        columns=sensor_columns
    )

    prediction = classifier.predict(sensor_data)[0]

    st.subheader("Sensor readings")

    sensor_display = pd.DataFrame({
        "Sensor": sensor_columns,
        "Reading": reading
    })

    st.bar_chart(
        sensor_display.set_index("Sensor")
    )

    st.subheader("Random Forest classification")

    st.success(f"Predicted smell: {prediction}")

    st.dataframe(
        sensor_display,
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------------
    # OPENPOM MOLECULAR PREDICTIONS
    # -----------------------------------

    st.divider()

    st.header("2. OpenPOM Molecular Odour Predictions")

    st.write(
        "OpenPOM analyses each aroma molecule separately "
        "and predicts its associated odour descriptors."
    )

    for molecule in selected_sample["molecules"]:

        st.subheader(molecule["name"])

        st.caption(
            f"SMILES: {molecule['smiles']}"
        )

        with st.spinner(
            f"Predicting odour descriptors for {molecule['name']}..."
        ):

            result = predict_odors(
                molecule["smiles"],
                top_n=5
            )

        st.write("Top predicted odour descriptors:")

        odor_data = pd.DataFrame(
            result["top_odors"]
        )

        st.dataframe(
            odor_data[["odor", "score"]],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Illustrative mixture weight: "
            f"{molecule['simulation_weight']:.0%}"
        )

        st.divider()

