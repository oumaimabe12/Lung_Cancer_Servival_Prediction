import pickle
import streamlit as st

from prepare_appdata import prepare_input

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Lung Cancer Survival Prediction",
    page_icon="🫁",
    layout="wide"
)

# =====================================================
# CSS
# =====================================================

st.markdown("""
<style>

.main-title{
    text-align:center;
    font-size:42px;
    font-weight:700;
    color:#0E4C92;
}

.subtitle{
    text-align:center;
    color:#666666;
    font-size:18px;
    margin-bottom:20px;
}

.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
}

div[data-testid="stForm"]{
    border:1px solid #E0E0E0;
    border-radius:18px;
    padding:30px;
    box-shadow:0 3px 10px rgba(0,0,0,0.05);
}

.result-box{
    border-radius:12px;
    padding:20px;
    background:#F8F9FA;
    border:1px solid #DDDDDD;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    with open("best_model.pkl","rb") as f:
        model = pickle.load(f)

    with open("model_columns.pkl","rb") as f:
        model_columns = pickle.load(f)

    with open("best_model_name.txt","r") as f:
        model_name = f.read().strip()

    return model, model_columns, model_name


model, model_columns, model_name = load_model()

# =====================================================
# HEADER
# =====================================================

st.title("🫁 Lung Cancer Survival Prediction")

st.caption(
    "Machine Learning Decision Support System • SEER Database • LightGBM Classifier"
)

c1, c2, c3 = st.columns(3)

with c1:
    st.info("📊 Dataset\n\nSEER")

with c2:
    st.success(f"🤖 Model\n\n{model_name}")

with c3:
    st.warning("🎯 Outcome\n\n1-Year Survival")

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🫁 Lung Cancer Survival")

st.sidebar.markdown("---")

st.sidebar.success(f"Model\n\n{model_name}")

st.sidebar.info("Dataset\n\nSEER")

st.sidebar.markdown("---")

st.sidebar.markdown(
"""
### Author

Oumaima Bejja

Final Year Project
"""
)

st.sidebar.markdown("---")

st.sidebar.caption(
"Educational application only."
)


# =====================================================
# FORM
# =====================================================

with st.form("prediction_form"):

    st.markdown("## 👤 Patient Demographics")

    col1, col2 = st.columns(2)

    with col1:

        age = st.selectbox(
            "Age Group",
            ["0-19", "20-39", "40-59", "60-79", "80+"]
        )

        sex = st.selectbox(
            "Sex",
            ["Female", "Male"]
        )

        race = st.selectbox(
            "Race",
            [
                "White",
                "Black",
                "Asian / Pacific",
                "Native American",
                "Unknown"
            ]
        )

    with col2:

        marital = st.selectbox(
            "Marital Status",
            [
                "Married",
                "Single",
                "Divorced",
                "Widowed",
                "Separated",
                "Unmarried or Domestic Partner",
                "Unknown"
            ]
        )

    st.divider()

    st.markdown("## 🩺 Clinical Characteristics")

    col3, col4 = st.columns(2)

    with col3:

        tumor_size = st.number_input(
            "Tumor Size (mm)",
            min_value=0,
            max_value=900,
            value=30,
            step=1,
            format="%d"
        )

        stage = st.selectbox(
            "Cancer Stage",
            [
                "Stage I",
                "Stage II",
                "Stage III",
                "Stage IV",
                "Unknown"
            ]
        )

        grade = st.selectbox(
            "Clinical Grade",
            [
                "Grade 1",
                "Grade 2",
                "Grade 3",
                "Grade 4",
                "Unknown"
            ]
        )

    with col4:

        histology = st.selectbox(
            "Histology",
            [
                "Adenocarcinoma",
                "Squamous Cell",
                "Complex Epithelial",
                "Epithelial NOS",
                "Acinar Cell",
                "Unspecified",
                "Myomatous",
                "Mixed Stromal",
                "Mucoepidermoid",
                "Mucinous / Cystic",
                "Fibromatous",
                "Soft Tissue Sarcoma",
                "Blood Vessel",
                "Synovial",
                "Nerve Sheath",
                "Germ Cell",
                "Lipomatous",
                "Ductal & Lobular",
                "Transitional Cell",
                "Melanoma",
                "Paraganglioma",
                "Lymphatic Vessel",
                "Miscellaneous",
                "Bone & Cartilaginous",
                "Trophoblastic",
                "Thymic Epithelial",
                "Myxomatous",
                "Miscellaneous Bone"
            ]
        )

    st.divider()

    st.markdown("## 💊 Treatment")

    col5, col6 = st.columns(2)

    with col5:

        chemotherapy = st.selectbox(
            "Chemotherapy",
            [
                "No/Unknown",
                "Yes"
            ]
        )

    with col6:

        radiation = st.selectbox(
            "Radiation Therapy",
            [
                "Beam Radiation",
                "None/Unknown",
                "Other"
            ]
        )

    submitted = st.form_submit_button(
        "🔍 Predict Survival",
        use_container_width=True
    )

    st.caption(
"All fields are required before generating a prediction."
)

    # =====================================================
# RESULTS
# =====================================================

if submitted:

    # ============================
    # Patient Summary
    # ============================

    st.success(
        "Prediction successfully generated."
    )
    st.divider()
    st.markdown("## 📋 Patient Summary")

    colA, colB = st.columns(2)

    with colA:

        st.write(f"👤 **Age Group:** {age}")
        st.write(f"⚧ **Sex:** {sex}")
        st.write(f"🌍 **Race:** {race}")
        st.write(f"📏 **Tumor Size:** {tumor_size} mm")

    with colB:

        st.write(f"🩺 **Stage:** {stage}")
        st.write(f"🎯 **Grade:** {grade}")
        st.write(f"🧬 **Histology:** {histology}")
        st.write(f"💊 **Chemotherapy:** {chemotherapy}")
        st.write(f"☢️ **Radiation:** {radiation}")

    # ============================
    # Prepare input
    # ============================

    X = prepare_input(
        tumor_size=tumor_size,
        age=age,
        sex=sex,
        race=race,
        marital=marital,
        stage=stage,
        grade=grade,
        histology=histology,
        chemotherapy=chemotherapy,
        radiation=radiation,
        model_columns=model_columns
    )

    # ============================
    # Prediction
    # ============================

    prediction = model.predict(X)[0]

    probability = model.predict_proba(X)[0][1]

    st.divider()

    st.markdown("## 🩺 Prediction Result")

    if prediction == 1:

        st.success(
            "### ✅ Predicted Outcome\n\n"
            "The model predicts that the patient is **likely to survive at least one year**."
        )

    else:

        st.error(
            "### ❌ Predicted Outcome\n\n"
            "The model predicts that the patient is **unlikely to survive one year**."
        )

    # ============================
    # Probability
    # ============================

    st.subheader("📊 Prediction")
    st.progress(float(probability))

    st.metric(
        "Probability of 1-Year Survival",
        f"{probability:.1%}"
    )

    st.caption(
    "Estimated probability produced by the trained LightGBM classifier."
)

    if probability >= 0.80:
        st.success("High probability of 1-Year Survival")

    elif probability >= 0.60:
        st.info("Intermediate probability of 1-Year Survival")

    else:
        st.warning("Low probability of 1-Year Survival")


    st.info(
    """
    ### Clinical Interpretation

    • This prediction is generated using a trained LightGBM model.

    • It estimates the probability of surviving at least one year.

    • It is intended for educational and decision-support purposes only.

    • It does not replace clinical judgement.
    """
    )
    # ============================
    # Footer
    # ============================

    st.markdown("---")

    st.caption(
    """
    Developed as part of a Final Year Project.

    This application is intended for educational and research purposes only.
    It must not be used as a substitute for professional medical advice.
    """
    )