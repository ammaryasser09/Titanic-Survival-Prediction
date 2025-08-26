import streamlit as st
import onnxruntime as rt
import numpy as np
import os

st.set_page_config(page_title="Titanic Survival API", layout="centered")

background_image_url = "https://wallpapercave.com/wp/0swzmR9.jpg"

page_bg = f"""
<style>
[data-testid="stAppViewContainer"] {{
    position: relative;
    z-index: 0;
}}

[data-testid="stAppViewContainer"]::before {{
    content: "";
    position: fixed;
    top: 0; left: 0; width: 100%; height: 100%;
    background-image: url("{background_image_url}");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    opacity: 0.15;
    z-index: -1;
    pointer-events: none;
}}

[data-testid="stHeader"] {{
    background: rgba(0,0,0,0.3);
    z-index: 1;
}}

[data-testid="stToolbar"] {{
    right: 2rem;
    z-index: 1;
}}
</style>
"""

st.markdown(page_bg, unsafe_allow_html=True)

# Optional: Show image preview for testing (comment out if not needed)
# st.write("Background image preview:")
# st.image(background_image_url, use_container_width=True)

@st.cache_resource
def load_model(model_path):
    sess = rt.InferenceSession(model_path)
    return sess

st.title("🚢 Titanic Survival Prediction")

st.write("Fill the passenger details below and select the model you want to use.")

model_paths = {
    "Decision Tree": r"C:\Users\User\Titanic\clf.onnx",
    "Logistic Regression": r"C:\Users\User\Titanic\logistic_regression.onnx",
    "Random Forest": r"C:\Users\User\Titanic\random_forest.onnx",
    "KNN": r"C:\Users\User\Titanic\knn_model.onnx"
}

model_choice = st.selectbox(
    "Choose Model",
    ["Decision Tree", "Logistic Regression", "Random Forest", "KNN"]
)

pclass = st.selectbox("Pclass", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=0, max_value=100, value=30)
sibsp = st.number_input("Siblings/Spouses aboard", min_value=0, max_value=10, value=0)
parch = st.number_input("Parents/Children aboard", min_value=0, max_value=10, value=0)
fare = st.number_input("Fare", min_value=0.0, max_value=600.0, value=32.0)
embarked = st.selectbox("Embarked", ["S", "C", "Q"])

# Encode categorical values
sex_val = 1 if sex == "female" else 0
embarked_map = {"S": 0, "C": 1, "Q": 2}
embarked_val = embarked_map[embarked]

# Feature array
features = np.array([[pclass, sex_val, age, sibsp, parch, fare, embarked_val]], dtype=np.float32)

if st.button("Predict Survival"):
    model_path = model_paths[model_choice]
    st.write(f"Loading model from: `{model_path}`")

    if not os.path.exists(model_path):
        st.error(f"❌ Model file does NOT exist at: `{model_path}`")
    else:
        try:
            sess = load_model(model_path)
            input_name = sess.get_inputs()[0].name
            output_name = sess.get_outputs()[0].name
            pred = sess.run([output_name], {input_name: features})[0]

            result = int(pred[0])  # 0 or 1
            if result == 1:
                st.success("✅ Passenger is predicted to SURVIVE!")
            else:
                st.error("❌ Passenger is predicted to NOT survive.")
        except Exception as e:
            st.error(f"❌ Error loading or running the model:\n{e}")
