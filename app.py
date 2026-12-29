import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Obesity Risk Prediction", layout="wide")
st.title("Multi-Class Prediction of Obesity Risk (LightGBM)")
st.write("Upload either a preprocessed CSV or raw Kaggle test.csv to run batch predictions.")

MODEL_PATH = "lgbm_obesity_model.joblib"


@st.cache_resource
def load_artifact(path):
    artifact = joblib.load(path)
    model = artifact[0]
    encoder = artifact[1]
    feature_cols = list(artifact[2])
    return model, encoder, feature_cols


def preprocess_for_inference(df_raw, feature_cols):
    df = df_raw.copy()
    has_id = "id" in df.columns
    ids = df["id"] if has_id else None

    if has_id:
        df = df.drop(columns=["id"])

    if "NObeyesdad" in df.columns:
        df = df.drop(columns=["NObeyesdad"])

    # Already preprocessed check
    direct_missing = [c for c in feature_cols if c not in df.columns]
    if len(direct_missing) == 0:
        return df[feature_cols], ids, []

    # Lightweight one-hot / binary alignment for raw Kaggle test.csv
    binary_map = {"yes": 1, "no": 0, "male": 1, "female": 0}
    for col in df.select_dtypes(include=["object", "category"]).columns:
        lowered = df[col].astype(str).str.strip().str.lower()
        unique_vals = set(lowered.dropna().unique())
        if unique_vals.issubset(set(binary_map.keys())):
            df[col] = lowered.map(binary_map)

    obj_cols = list(df.select_dtypes(include=["object", "category"]).columns)
    if len(obj_cols) > 0:
        df = pd.get_dummies(df, columns=obj_cols, dtype=float)

    # Normalize column names to match training one-hot conventions (e.g. MTRANS_Bike)
    rename_map = {}
    for col in df.columns:
        clean = col.replace(" ", "_")
        if clean != col and clean not in df.columns:
            rename_map[col] = clean
    if len(rename_map) > 0:
        df = df.rename(columns=rename_map)

    missing_after = [c for c in feature_cols if c not in df.columns]
    X_aligned = df.reindex(columns=feature_cols, fill_value=0)

    for col in X_aligned.columns:
        if not np.issubdtype(X_aligned[col].dtype, np.number):
            X_aligned[col] = pd.to_numeric(X_aligned[col], errors="coerce").fillna(0)

    return X_aligned, ids, missing_after


try:
    model, encoder, feature_cols = load_artifact(MODEL_PATH)
    st.success("Model artifact loaded: " + MODEL_PATH)
except Exception as exc:
    st.error("Failed to load model artifact: " + str(exc))
    st.stop()

with st.expander("Expected Feature Columns"):
    st.write(feature_cols)

uploaded_file = st.file_uploader("Upload CSV (preprocessed or raw test.csv)", type=["csv"])

if uploaded_file is not None:
    df_input = pd.read_csv(uploaded_file)
    st.write("Uploaded shape:", df_input.shape)

    X_infer, ids, missing_cols = preprocess_for_inference(df_input, feature_cols)

    if len(missing_cols) > 0:
        st.warning(
            "Some expected columns were not found in raw CSV and defaulted to 0: "
            + ", ".join(missing_cols)
        )

    preds_enc = model.predict(X_infer)
    preds_label = encoder.inverse_transform(preds_enc)

    result_df = pd.DataFrame()
    if ids is not None:
        result_df["id"] = ids
    result_df["NObeyesdad"] = preds_label

    st.subheader("Prediction Preview")
    st.dataframe(result_df.head(20), use_container_width=True)

    st.subheader("Class Distribution")
    st.bar_chart(result_df["NObeyesdad"].value_counts())

    csv_bytes = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download predictions.csv",
        data=csv_bytes,
        file_name="predictions.csv",
        mime="text/csv",
    )