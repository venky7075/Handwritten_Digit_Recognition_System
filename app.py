import streamlit as st
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from datetime import datetime
from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="AI Handwritten Digit Recognition",
    page_icon="✍️",
    layout="wide"
)

# ==========================================
# LOAD MODEL
# ==========================================
@st.cache_resource
def load_digit_model():
    return load_model("models/digit_cnn.keras")

model = load_digit_model()

# ==========================================
# SESSION STATE
# ==========================================
if "history" not in st.session_state:
    st.session_state.history = []

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# ==========================================
# SIDEBAR NAVIGATION & INFO
# ==========================================
app_mode = st.sidebar.radio(
    "Select Mode:",
    [
        "📤 Upload Image",
        "✏️ Draw Digit",
        "📊 Performance Dashboard",
        "❌ Error Analysis",
        "📜 Prediction History"
    ]
)

st.sidebar.markdown("---")
st.sidebar.success("Model Loaded Successfully")

st.sidebar.markdown("""
### Model Details
- Dataset : MNIST
- Classes : 0 - 9
- Model : CNN
- Framework : TensorFlow/Keras
""")

st.sidebar.markdown("---")
st.sidebar.metric("Accuracy", "98.85%")
st.sidebar.metric("Classes", "10")
st.sidebar.metric("Model Params", "693,962")

st.sidebar.metric(
    "Predictions Made",
    len(st.session_state.history)
)

st.sidebar.metric(
    "Training Samples",
    "60,000"
)

# ==========================================
# TITLE
# ==========================================
st.title("✍️ AI Handwritten Digit Recognition System")

st.markdown("""
This application predicts handwritten digits using
a Convolutional Neural Network (CNN).
""")

# ==========================================
# PREDICTION FUNCTION
# ==========================================
def predict_digit(img):
    prediction = model.predict(img, verbose=0)
    digit = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    return digit, confidence, prediction[0]

# ==========================================
# VIEW 1 : IMAGE UPLOAD
# ==========================================
if app_mode == "📤 Upload Image":
    st.header("Upload Handwritten Digit")

    uploaded_file = st.file_uploader("Choose Image", type=["png", "jpg", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file)
        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Uploaded Image", width=250)

        img = np.array(image)

        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        img = 255 - img
        _, img = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY)
        img = cv2.resize(img, (28, 28))
        img = img / 255.0
        img_input = img.reshape(1, 28, 28, 1)

        digit, confidence, probs = predict_digit(img_input)

        with col2:
            st.success(f"Predicted Digit : {digit}")
            
            if confidence > 95:
                st.success(f"Confidence : {confidence:.2f}%")
            elif confidence > 75:
                st.warning(f"Confidence : {confidence:.2f}%")
            else:
                st.error(f"Confidence : {confidence:.2f}%")

            st.progress(int(confidence))

            st.subheader("🏆 Top 3 Predictions")
            top3 = np.argsort(probs)[::-1][:3]
            top_df = pd.DataFrame({
                "Digit": top3,
                "Probability (%)": [round(probs[i] * 100, 2) for i in top3]
            })
            st.table(top_df)

            st.subheader("📊 Prediction Probabilities")

            df = pd.DataFrame({
                "Digit": list(range(10)),
                "Probability": probs
            })
            st.bar_chart(df.set_index("Digit"))

        # Save History (Standardized & Duplicate Prevented)
        current_prediction = (int(digit), round(confidence, 2))

        if st.session_state.last_prediction != current_prediction:
            st.session_state.history.append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Method": "Upload",
                "Prediction": int(digit),
                "Confidence": round(confidence, 2)
            })
            st.session_state.last_prediction = current_prediction

# ==========================================
# VIEW 2 : DRAW DIGIT
# ==========================================
elif app_mode == "✏️ Draw Digit":
    st.header("✏️ Draw Digit Below")
    st.write("Draw a digit inside the black box and click Predict.")

    # Canvas
    canvas_result = st_canvas(
        fill_color="rgba(255,255,255,1)",
        stroke_width=15,
        stroke_color="#FFFFFF",
        background_color="#000000",
        width=280,
        height=280,
        drawing_mode="freedraw",
        key=f"canvas_{st.session_state.canvas_key}"
    )

    # Buttons BELOW canvas
    col1, col2 = st.columns(2)

    with col1:
        predict_btn = st.button("🚀 Predict")

    with col2:
        clear_btn = st.button("🗑 Clear Canvas")

    if clear_btn:
        st.session_state.canvas_key += 1
        st.rerun()

    if predict_btn:
        if canvas_result.image_data is not None:

            # Extract grayscale
            img = canvas_result.image_data[:, :, 0]

            # Threshold
            _, img = cv2.threshold(
                img.astype(np.uint8),
                50,
                255,
                cv2.THRESH_BINARY
            )

            # Find digit
            coords = cv2.findNonZero(img)

            if coords is not None:
                x, y, w, h = cv2.boundingRect(coords)
                digit_crop = img[y:y+h, x:x+w]

                # Preserve aspect ratio
                h_crop, w_crop = digit_crop.shape

                if h_crop > w_crop:
                    new_h = 20
                    new_w = max(1, int(w_crop * 20 / h_crop))
                else:
                    new_w = 20
                    new_h = max(1, int(h_crop * 20 / w_crop))

                digit_crop = cv2.resize(
                    digit_crop,
                    (new_w, new_h)
                )

                # Create MNIST style image
                processed_img = np.zeros((28, 28), dtype=np.uint8)

                x_offset = (28 - new_w) // 2
                y_offset = (28 - new_h) // 2

                processed_img[
                    y_offset:y_offset+new_h,
                    x_offset:x_offset+new_w
                ] = digit_crop

            else:
                processed_img = np.zeros((28, 28), dtype=np.uint8)

            # Debug image
            st.subheader("🔍 Image Seen By Model")
            st.image(
                processed_img,
                width=220,
                caption="28x28 MNIST-style Image"
            )

            # Normalize
            processed_img = processed_img / 255.0
            img_input = processed_img.reshape(1, 28, 28, 1)

            # Prediction
            digit, confidence, probs = predict_digit(img_input)

            # Results
            col1, col2 = st.columns(2)

            with col1:
                st.success(f"Predicted Digit : {digit}")

            with col2:
                if confidence > 95:
                    st.success(f"Confidence : {confidence:.2f}%")
                elif confidence > 75:
                    st.warning(f"Confidence : {confidence:.2f}%")
                else:
                    st.error(f"Confidence : {confidence:.2f}%")

                st.progress(int(confidence))

            # Top 3 Predictions
            st.subheader("🏆 Top 3 Predictions")

            top3 = np.argsort(probs)[::-1][:3]

            top_df = pd.DataFrame({
                "Digit": top3,
                "Probability (%)": [round(probs[i] * 100, 2) for i in top3]
            })

            st.table(top_df)

            # Probability Graph
            st.subheader("📊 Prediction Probabilities")

            df = pd.DataFrame({
                "Digit": list(range(10)),
                "Probability": probs
            })

            st.bar_chart(df.set_index("Digit"))

            # Save History
            current_prediction = (int(digit), round(confidence, 2))

            if st.session_state.last_prediction != current_prediction:
                st.session_state.history.append({
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Method": "Canvas",
                    "Prediction": int(digit),
                    "Confidence": round(confidence, 2)
                })

                st.session_state.last_prediction = current_prediction

        else:
            st.warning("Please draw a digit first.")

# ==========================================
# VIEW 3 : PERFORMANCE DASHBOARD
# ==========================================
elif app_mode == "📊 Performance Dashboard":

    st.header("📊 Model Performance Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Accuracy", "98.85%")
    with col2:
        st.metric("Classes", "10")
    with col3:
        st.metric("Training Images", "60,000")
    with col4:
        st.metric("Parameters", "693,962")

    st.markdown("---")
    st.subheader("📈 Accuracy Curve")

    try:
        st.image("outputs/accuracy_curve.png")
    except:
        st.warning("accuracy_curve.png not found")

    st.subheader("📉 Loss Curve")

    try:
        st.image("outputs/loss_curve.png")
    except:
        st.warning("loss_curve.png not found")

    st.subheader("🔥 Confusion Matrix")

    try:
        st.image("outputs/confusion_matrix.png")
    except:
        st.warning("confusion_matrix.png not found")

    st.subheader("🧠 CNN Architecture")

    st.code("""
Input (28x28x1)
↓ Conv2D(32)
↓ MaxPooling2D(2x2)
↓ Flatten
↓ Dense(128)
↓ Dense(10)
Output Digit
""")

# ==========================================
# VIEW 4 : ERROR ANALYSIS
# ==========================================
elif app_mode == "❌ Error Analysis":

    st.header("❌ Misclassified Digits")

    st.write("""
    These are examples where the CNN predicted the wrong digit.
    """)

    try:
        st.image("outputs/error_analysis.png")
    except:
        st.warning("error_analysis.png not found")

# ==========================================
# VIEW 5 : PREDICTION HISTORY
# ==========================================
elif app_mode == "📜 Prediction History":
    st.header("Prediction History")

    if len(st.session_state.history) > 0:
        history_df = pd.DataFrame(st.session_state.history)
        
        # Display the dataframe
        st.dataframe(history_df, use_container_width=True)
        
        # Add a download button for the CSV
        csv = history_df.to_csv(index=False)
        st.download_button(
            label="Download History CSV",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )
    else:
        st.warning("No predictions available yet. Try uploading or drawing a digit!")

# ==========================================
# FOOTER
# ==========================================
st.markdown("---")
st.markdown("""
### Features Included
✅ CNN Model
✅ Upload Image Prediction
✅ Draw Digit Prediction
✅ Confidence Score
✅ Probability Chart
✅ Prediction History
✅ Professional Dashboard UI
""")