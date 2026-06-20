import streamlit as st
from PIL import Image
import pandas as pd
import plotly.express as px
import os
import sys

# Add project root to path so we can import model logic
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from idc.app.model import predict_image

# Page Config
st.set_page_config(
    page_title="Industrial Defect Classifier",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stApp {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
    }
    .css-1d391kg {
        background-color: rgba(255, 255, 255, 0.1) !important;
        backdrop-filter: blur(10px);
    }
    h1, h2, h3 {
        color: #ffffff !important;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
    }
    .stMarkdown {
        color: #e0e0e0;
    }
    .prediction-card {
        background: rgba(255, 255, 255, 0.1);
        padding: 2rem;
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        backdrop-filter: blur(5px);
        margin-top: 1rem;
    }
    .defect-label {
        font-size: 2.5rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 0.5rem;
    }
    .confidence-value {
        font-size: 1.5rem;
        color: #4ade80;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/wired/256/ffffff/factory.png", width=100)
    st.title("ISDC Pro")
    st.markdown("---")
    st.markdown("""
    ### System Status
    - **Model:** ResNet18
    - **Classes:** 6
    - **Engine:** PyTorch
    """)
    st.markdown("---")
    st.info("Upload a surface image to detect manufacturing defects in real-time.")

# Main Header
col1, col2 = st.columns([3, 1])
with col1:
    st.title("🏭 Industrial Surface Defect Classifier")
    st.write("Professional vision intelligence for quality assurance.")

with col2:
    st.image("https://img.icons8.com/fluency/256/artificial-intelligence.png", width=80)

st.markdown("---")

# Layout
upload_col, result_col = st.columns([1, 1], gap="large")

with upload_col:
    st.subheader("📸 Image Upload")
    uploaded_file = st.file_uploader("Drop image here...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        if st.button("🚀 Analyze Surface", use_container_width=True):
            with st.spinner("Analyzing textures and patterns..."):
                result = predict_image(image)
                
                if "error" in result:
                    st.error(f"Analysis failed: {result['error']}")
                else:
                    st.session_state['prediction'] = result
    else:
        st.warning("Please upload an image to begin.")

with result_col:
    st.subheader("📊 Analysis Results")
    
    if 'prediction' in st.session_state:
        res = st.session_state['prediction']
        
        # Prediction Card
        st.markdown(f"""
        <div class="prediction-card">
            <div class="defect-label">{res['prediction']}</div>
            <div class="confidence-value">Confidence: {res['confidence']}%</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.write("---")
        
        # Probabilities Chart
        st.write("### Probability Distribution")
        df = pd.DataFrame({
            'Class': list(res['probabilities'].keys()),
            'Probability': list(res['probabilities'].values())
        }).sort_values('Probability', ascending=True)
        
        fig = px.bar(
            df, 
            y='Class', 
            x='Probability', 
            orientation='h',
            color='Probability',
            color_continuous_scale='Viridis',
            template="plotly_dark"
        )
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.info("Results will appear here after analysis.")

st.markdown("---")
st.caption("© 2026 Industrial Surface Defect Classifier | Powered by Advanced AI")
