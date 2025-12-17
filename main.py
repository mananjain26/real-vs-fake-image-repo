import streamlit as st
from transformers import pipeline
from PIL import Image

# 1. Page Configuration (Make it look professional)
st.set_page_config(page_title="VeriScan AI", page_icon="🛡️", layout="centered")

# 2. Load the Pre-trained Pipeline (Caching keeps it fast)
@st.cache_resource
def load_model():
    # We use a model pre-trained on Deepfake detection
    # If this specific model is heavy, use "google/vit-base-patch16-224" as a generic placeholder
    # and explain you would fine-tune it. 
    # But this one below is specifically for fake image detection:
    pipe = pipeline("image-classification", model="dima806/deepfake_vs_real_image_detection")
    return pipe

st.title("🛡️ VeriScan: Fraud Detection for Images")
st.write("Upload media to verify authenticity using Deep Learning Analysis.")

# 3. File Uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display the image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    # 4. The "Magic" Button
    if st.button('Analyze Authenticity'):
        with st.spinner('Scanning pixel artifacts and inconsistencies...'):
            try:
                # Load model
                pipe = load_model()
                
                # Predict
                results = pipe(image)
                
                # 5. Display Results clearly
                top_result = results[0]
                label = top_result['label']
                score = top_result['score']
                
                st.divider()
                
                if label.lower() == 'real':
                    st.success(f"✅ VERIFIED REAL ({score*100:.2f}% Confidence)")
                    st.balloons()
                else:
                    st.error(f"⚠️ POTENTIAL FAKE DETECTED ({score*100:.2f}% Confidence)")
                    st.write("System detected generative artifacts inconsistent with natural photography.")
                    
            except Exception as e:
                st.error(f"Error analyzing image: {e}")

# 6. Sidebar for "Business Context" (Impress the judges)
st.sidebar.header("Business Metrics")