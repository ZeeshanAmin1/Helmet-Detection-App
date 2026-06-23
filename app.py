import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO


# --- Page Config ---
st.set_page_config(
    page_title="Helmet Detection App",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS for professional look ---
st.markdown("""
    <style>
    .stApp {
        background-color: #f8f9fa;
        color: #212529;
        font-family: 'Segoe UI', sans-serif;
    }
    .main-title {
        text-align: center;
        color: #0d6efd;
        font-size: 2.3rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        text-align: center;
        font-size: 1rem;
        color: #6c757d;
        margin-bottom: 2rem;
    }
    .footer {
        text-align: center;
        color: #adb5bd;
        margin-top: 3rem;
        font-size: 0.9rem;
    }
    </style>
""", unsafe_allow_html=True)

# --- Title Section ---
st.markdown('<p class="main-title">🪖 Helmet Detection using YOLOv8</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Detect whether a person is wearing a helmet or not — built by Zeeshan</p>', unsafe_allow_html=True)

# --- Sidebar ---
st.sidebar.title("⚙️ Settings")
st.sidebar.markdown("Upload an image or video to test helmet detection.")

# Upload option
option = st.sidebar.radio("Select Input Type:", ["Image", "Video"])

# --- Load YOLOv8 Model ---
@st.cache_resource
def load_model():
    model = YOLO("Helmet_detection.pt")   # apne model ka naam
    return model

model = load_model()


# --- Image Upload ---
if option == "Image":
    uploaded_image = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
    if uploaded_image:
        img = Image.open(uploaded_image)
        st.image(img, caption="Uploaded Image")

        if st.button("🔍 Detect Helmet"):
            with st.spinner("Detecting..."):
                results = model(img)
                res_img = results[0].plot()
                st.image(res_img, caption="Detection Result")

# --- Video Upload ---
elif option == "Video":
    uploaded_video = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])
    if uploaded_video:
        st.video(uploaded_video)
        if st.button("🎥 Run Detection on Video"):
            st.warning("Video detection is resource-heavy — use small clips only.")
            # (Optional) Add your video inference logic here

# --- Footer ---
st.markdown('<p class="footer">© 2025 Helmet Detection Project | Powered by Streamlit & YOLOv8</p>', unsafe_allow_html=True)
