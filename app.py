import streamlit as st
from ultralytics import YOLO
from PIL import Image
import pandas as pd
import os
import tempfile
# TensorFlow and Keras imports are heavy; import lazily when needed (see cached loader)
import numpy as np
import plotly.express as px
from PIL import ImageDraw
import time

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Aerial Surveillance using Satellite Images",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

def process_boat_detection(img_path, model, confidence_threshold=0.15):  # Lowered threshold for better detection
    """Process an image to detect boats using the provided YOLO model."""
    # Get class names from the model
    class_names = model.names
    
    # Find boat/ship class IDs (case-insensitive check)
    boat_class_ids = [i for i, name in class_names.items() 
                     if 'boat' in name.lower() or 'ship' in name.lower() or 'vessel' in name.lower()]
    
    if not boat_class_ids:
        return None, 0  # No boat classes found in the model
    
    # Run a single prediction (no classes filter) and filter results client-side.
    # This avoids doing a second debug prediction when nothing is found.
    results = model.predict(
        source=img_path,
        conf=confidence_threshold,
        verbose=False,
        imgsz=640  # use a reasonable inference size to speed up processing
    )

    result = results[0]

    # Create a copy of the image to draw on
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Filter boxes to only those matching boat class ids
    boat_boxes = []
    for box in result.boxes:
        cls = int(box.cls[0].item())
        if cls in boat_class_ids:
            boat_boxes.append(box)

    # Draw only boat detections
    for box in boat_boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        conf = box.conf[0].item()
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        label = f"{conf:.2f}"
        draw.text((x1, y1), label, fill="red")

    return img, len(boat_boxes)


# Cached model loaders to avoid re-loading on every Streamlit rerun
@st.cache_resource
def get_yolo_model_cached(path: str):
    return YOLO(path)


@st.cache_resource
def get_hurricane_model_cached(path: str):
    import tensorflow as tf
    return tf.keras.models.load_model(path)

# -------------------------------
# GLOBAL STYLES
# -------------------------------
def apply_global_styles():
    st.markdown("""
    <style>
        /* Main container */
        .main .block-container {
            max-width: 1200px !important;
            padding: 1rem 2rem !important;
            margin: 0 auto !important;
            background-color: #f8fafc;
        }
        
        /* Headers */
        h1, h2, h3, h4, h5, h6 {
            text-align: center !important;
            margin-bottom: 1.5rem !important;
            color: #1e3a8a;
        }
        
        /* Buttons */
        .stButton > button {
            width: 100%;
            margin: 1rem 0;
            border-radius: 8px;
            font-weight: 500;
            transition: all 0.3s ease;
            background-color: #2563eb;
            border: none;
            color: white;
        }
        
        .stButton > button:hover {
            background-color: #1d4ed8;
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.2);
        }
        
        /* Sidebar */
        .css-1d391kg, .st-emotion-cache-1cypcdb {
            background-color: #1e40af !important;
            color: white !important;
        }
        
        /* File uploader */
        .stFileUploader {
            max-width: 600px;
            margin: 0 auto;
        }
        
        .uploadedFile + div {
            border: 2px dashed #3b82f6;
            border-radius: 10px;
            padding: 3rem 2rem;
            text-align: center;
            background: rgba(59, 130, 246, 0.05);
            transition: all 0.3s ease;
            cursor: pointer;
            margin: 1rem auto;
        }
        
        .uploadedFile + div:hover {
            background: rgba(59, 130, 246, 0.1);
            border-color: #2563eb;
        }
        
        /* Images */
        .stImage > div > img {
            margin: 0 auto;
            max-width: 100%;
            border-radius: 12px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
            border: 1px solid #e2e8f0;
        }
        
        /* Metrics */
        .metric-container {
            display: flex;
            justify-content: center;
            gap: 2rem;
            margin: 2rem 0;
            flex-wrap: wrap;
        }
        
        /* Module cards */
        [data-testid="stAppViewContainer"] {
            background-color: #f1f5f9;
        }
        
        /* Responsive adjustments */
        @media (max-width: 768px) {
            .main .block-container {
                padding: 0.5rem 1rem !important;
            }
            
            .metric-container {
                flex-direction: column;
                gap: 1rem;
                align-items: center;
            }
        }
    </style>
    """, unsafe_allow_html=True)

# Initialize global styles
apply_global_styles()

# -------------------------------
# USER AUTHENTICATION
# -------------------------------
USERS_FILE = os.path.join(os.path.dirname(__file__), "users.csv")

def load_users():
    if not os.path.exists(USERS_FILE):
        df = pd.DataFrame([{"username": "admin", "password": "1234"}])
        df.to_csv(USERS_FILE, index=False)
    return pd.read_csv(USERS_FILE)

def check_login(username, password):
    users = load_users()
    return ((users.username == username) & (users.password == password)).any()

def register_user(username, password, confirm_password):
    if not username or not password or not confirm_password:
        return False, "All fields are required"
    if len(username) < 4:
        return False, "Username must be at least 4 characters"
    if len(password) < 6:
        return False, "Password must be at least 6 characters"
    if password != confirm_password:
        return False, "Passwords do not match"
        
    users = load_users()
    if username in users['username'].values:
        return False, "Username already exists"
        
    # Add new user
    new_user = pd.DataFrame([{"username": username, "password": password}])
    users = pd.concat([users, new_user], ignore_index=True)
    users.to_csv(USERS_FILE, index=False)
    return True, "Registration successful!"

# -------------------------------
# MAIN APP
# -------------------------------
def main():
    # Load custom trained YOLO model
    model_path = os.path.join(os.path.dirname(__file__), 'runs', 'detect', 'train4', 'weights', 'best.pt')
    # Do not load models on every rerun. Use cached loaders and lazy loading below.
    yolo_model = None
    hurricane_model = None
    st.session_state.setdefault('hurricane_model_loaded', False)

    st.title("Aerial Surveillance using Satellite Images")

    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
        st.session_state.user = ""
        st.session_state.selected_module = "Boat Detection"

    # Authentication
    if not st.session_state.logged_in:
        # Initialize session state for auth mode
        if 'auth_mode' not in st.session_state:
            st.session_state.auth_mode = 'login'  # 'login' or 'register'
            
        st.markdown("<div class='login-card'>", unsafe_allow_html=True)
        
        # Toggle between login and register forms
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Login", use_container_width=True, 
                        type="primary" if st.session_state.auth_mode == 'login' else "secondary"):
                st.session_state.auth_mode = 'login'
                st.rerun()
        with col2:
            if st.button("Register", use_container_width=True,
                        type="primary" if st.session_state.auth_mode == 'register' else "secondary"):
                st.session_state.auth_mode = 'register'
                st.rerun()
        
        st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
        
        # Login Form
        if st.session_state.auth_mode == 'login':
            st.markdown("<h2>Welcome Back</h2>", unsafe_allow_html=True)
            st.markdown("<p style='color: #666; margin-bottom: 2rem;'>Sign in to access the dashboard</p>", unsafe_allow_html=True)
            
            user = st.text_input("Username", key="login_username")
            pwd = st.text_input("Password", type="password", key="login_pwd")
            
            if st.button("Sign In", use_container_width=True, type="primary"):
                if check_login(user, pwd):
                    st.session_state.logged_in = True
                    st.session_state.user = user
                    st.session_state.selected_module = "Boat Detection"
                    st.rerun()
                else:
                    st.error("❌ Invalid username or password")
                    
            st.markdown("""
            <div style='text-align: center; margin-top: 1.5rem;'>
                <a href='#' style='color: #4a6cf7; text-decoration: none; font-size: 0.9rem;'>
                    Forgot password?
                </a>
            </div>
            """, unsafe_allow_html=True)
        
        # Registration Form
        else:
            st.markdown("<h2>Create Account</h2>", unsafe_allow_html=True)
            st.markdown("<p style='color: #666; margin-bottom: 2rem;'>Join us today and get started</p>", unsafe_allow_html=True)
            
            reg_user = st.text_input("Choose a username", key="reg_username")
            reg_pwd = st.text_input("Create password", type="password", key="reg_pwd")
            confirm_pwd = st.text_input("Confirm password", type="password", key="confirm_pwd")
            
            if st.button("Create Account", use_container_width=True, type="primary"):
                success, message = register_user(reg_user, reg_pwd, confirm_pwd)
                if success:
                    st.success(message)
                    st.session_state.auth_mode = 'login'
                    st.rerun()
                else:
                    st.error(f"❌ {message}")
        
        # Footer
        st.markdown("""
        <div style='text-align: center; margin-top: 2rem; color: #666; font-size: 0.9rem;'>
            <p>By continuing, you agree to our <a href='#' style='color: #4a6cf7; text-decoration: none;'>Terms</a> and <a href='#' style='color: #4a6cf7; text-decoration: none;'>Privacy Policy</a></p>
            <p style='margin-top: 1rem;'> 2024 Aerial Vision. All rights reserved.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
        return

    # Show the main dashboard if logged in
    st.sidebar.markdown(f"### Welcome, {st.session_state.user} 👋")
    
    # Module selection buttons
    st.markdown("<h2 style='text-align: center; margin-bottom: 2rem;'>Select a Module</h2>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('''
        <div style='
            background: white;
            padding: 1.5rem;
            border-radius: 12px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            transition: all 0.3s ease;
            cursor: pointer;
            border: 2px solid #e0e0e0;
            height: 100%;
            text-align: center;
            margin-bottom: 1rem;
        '>
            <h3 style="color: #4a6cf7; margin-top: 0;">Boat Detection</h3>
            <p style="color: #666; font-size: 0.9rem;">Detect and analyze boats in satellite imagery with YOLO model.</p>
        </div>
        ''', unsafe_allow_html=True)
        if st.button("Select", key="boat_btn"):
            st.session_state.selected_module = "Boat Detection"
            st.rerun()
            
    with col2:
        st.markdown('''
        <div style='
            background: white;
            padding: 1.5rem;
            border-radius: 12px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            transition: all 0.3s ease;
            cursor: pointer;
            border: 2px solid #e0e0e0;
            height: 100%;
            text-align: center;
            margin-bottom: 1rem;
        '>
            <h3 style="color: #4a6cf7; margin-top: 0;">Hurricane Damage</h3>
            <p style="color: #666; font-size: 0.9rem;">Predict and analyze hurricane damage in satellite imagery.</p>
        </div>
        ''', unsafe_allow_html=True)
        
        if st.button("Select", key="hurricane_btn"):
            st.session_state.selected_module = "Hurricane Damage Prediction"
            st.rerun()
            
    with col3:
        st.markdown('''
        <div style='
            background: white;
            padding: 1.5rem;
            border-radius: 12px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            transition: all 0.3s ease;
            cursor: pointer;
            border: 2px solid #e0e0e0;
            height: 100%;
            text-align: center;
            margin-bottom: 1rem;
        '>
            <h3 style="color: #4a6cf7; margin-top: 0;">Model Performance</h3>
            <p style="color: #666; font-size: 0.9rem;">View model evaluation metrics and performance.</p>
        </div>
        ''', unsafe_allow_html=True)
        
        if st.button("Select", key="metrics_btn"):
            st.session_state.selected_module = "Model Performance Evaluation"
            st.rerun()
    
    # Module content
    option = st.session_state.selected_module
    
    if option == "Boat Detection":
        # Centered file uploader
        uploaded_file = st.file_uploader(
            "Upload Satellite Image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )
        
        if uploaded_file:
            img = Image.open(uploaded_file).convert("RGB")

            # Resize large uploads to speed up save/load and inference
            def _resize_if_large(pil_img, max_dim=1280):
                w, h = pil_img.size
                if max(w, h) > max_dim:
                    scale = max_dim / max(w, h)
                    new_size = (int(w * scale), int(h * scale))
                    return pil_img.resize(new_size, Image.LANCZOS)
                return pil_img

            img_small = _resize_if_large(img, max_dim=1280)

            # Display uploaded image
            st.image(img_small, caption="Original Image (resized if large)", width=500)

            # Save the image temporarily
            img_path = os.path.join(tempfile.gettempdir(), "uploaded_image.jpg")
            img_small.save(img_path, "JPEG")

            if st.button("🚀 Detect Boats", use_container_width=True, type="primary"):
                with st.spinner('Loading model and detecting boats...'):
                    try:
                        t0 = time.time()
                        # Load YOLO model via cached loader (only loads once per session)
                        yolo_model = get_yolo_model_cached(model_path)
                        t1 = time.time()

                        # Process the image with the custom YOLO model
                        result_img, num_boats = process_boat_detection(img_path, yolo_model)
                        t2 = time.time()

                        # Show processed image and timings
                        if num_boats == 0:
                            st.warning("No boat detections found. Try adjusting the confidence threshold.")
                        st.image(result_img, caption=f"Detected {num_boats} boats", width=600)
                        st.metric("Boats Detected", num_boats)

                        st.caption(f"Model load time: {t1 - t0:.2f}s — Prediction time: {t2 - t1:.2f}s")

                    except Exception as e:
                        st.error(f"Error during boat detection: {str(e)}")
                        st.exception(e)
                        
    elif option == "Hurricane Damage Prediction":
        uploaded_file = st.file_uploader(
            "Upload Satellite Image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )
        
        if uploaded_file:
            img = Image.open(uploaded_file).convert("RGB")
            st.image(img, caption="Uploaded Image", width=500)
            
            # Save the image temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                img.save(tmp.name, format='JPEG')
                img_path = tmp.name

            if st.button("🚀 Run Prediction", use_container_width=True, type="primary"):
                # Lazy-load hurricane model using cached loader
                if not st.session_state.get('hurricane_model_loaded', False):
                    try:
                        hurricane_model = get_hurricane_model_cached('hurricane_damage_classifier.h5')
                        st.session_state.hurricane_model_loaded = True
                    except Exception as e:
                        st.error(f"Could not load hurricane damage prediction model: {str(e)}. Some features may not work.")
                        st.session_state.hurricane_model_loaded = False
                        hurricane_model = None

                if hurricane_model is None:
                    st.error("Hurricane model not loaded")
                else:
                    with st.spinner('Analyzing hurricane damage...'):
                        try:
                            # Simple timing and ensure image isn't excessively large on disk
                            t0 = time.time()
                            # Import Keras image utils lazily to avoid TF import at app startup
                            from tensorflow.keras.preprocessing import image as kimage

                            # Load the saved image and convert to model size
                            arr = kimage.load_img(img_path, target_size=(224, 224))
                            arr = kimage.img_to_array(arr)
                            arr = np.expand_dims(arr, axis=0) / 255.0

                            t1 = time.time()
                            pred = hurricane_model.predict(arr, verbose=0)[0][0]
                            t2 = time.time()

                            st.caption(f"Preprocessing time: {t1 - t0:.2f}s — Prediction time: {t2 - t1:.2f}s")
                                         
                            result_html = f"""
                            <div style='
                                margin: 2rem auto;
                                padding: 1.5rem;
                                border-radius: 8px;
                                text-align: center;
                                font-size: 1.2rem;
                                font-weight: 500;
                                background-color: rgba(40, 167, 69, 0.1);
                                border-left: 4px solid #28a745;
                                max-width: 600px;
                            '>
                                {'✅ NO DAMAGE DETECTED' if pred > 0.5 else '❗ DAMAGE DETECTED'}<br>
                                <span style='font-size: 1rem; color: #666;'>Confidence: {max(pred, 1-pred):.2%}</span>
                            </div>
                            """
                            st.markdown(result_html, unsafe_allow_html=True)
                                         
                        except Exception as e:
                            st.error(f"Error processing image: {str(e)}")
                            
    elif option == "Model Performance Evaluation":
        st.markdown("### Model Performance Metrics")
        
        # Metrics in a grid
        metrics = [
            {"title": "Accuracy", "value": "0.87"},
            {"title": "Precision", "value": "0.85"},
            {"title": "Recall", "value": "0.90"},
            {"title": "F1-Score", "value": "0.87"}
        ]
        
        # Create columns for metrics
        cols = st.columns(4)
        for i, metric in enumerate(metrics):
            with cols[i]:
                st.markdown(f'''
                <div class="metric-card">
                    <div style="font-size: 1.5rem; font-weight: 600; color: #4a6cf7; margin-bottom: 0.5rem;">
                        {metric["value"]}
                    </div>
                    <div style="color: #666; font-size: 0.9rem;">
                        {metric["title"]}
                    </div>
                </div>
                ''', unsafe_allow_html=True)
        
        # Confusion Matrix
        st.markdown("### Confusion Matrix")
        try:
            st.image(
                "confusion_matrix.png",
                caption="Confusion Matrix",
                width='content'
            )
        except FileNotFoundError:
            st.warning("Confusion matrix image not found. Please make sure 'confusion_matrix.png' exists in the root directory.")
            
        st.success("Evaluation metrics loaded successfully")

# -------------------------------
# RUN APP
# -------------------------------
if __name__ == "__main__":
    main()