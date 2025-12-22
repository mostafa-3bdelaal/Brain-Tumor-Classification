import os
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import requests

MODEL_PATH = "brain_tumor_vgg16.h5"

# تحميل الموديل تلقائيًا فقط لو مش موجود
if not os.path.exists(MODEL_PATH):
    # هتحتاج تنزله من هنا streamlit cloud  لما تيجي ترفع الموديل علي
    MODEL_URL = "https://huggingface.co/mostafa-3bdelaal/brain-tumor-vgg16/resolve/main/brain_tumor_vgg16.h5"
    with st.spinner("Downloading model..."):
        r = requests.get(MODEL_URL)
        with open(MODEL_PATH, "wb") as f:
            f.write(r.content)

@st.cache_resource
def load_cached_model():
    return load_model(MODEL_PATH)

model = load_cached_model()
classes = ['no', 'yes']

# واجهة Streamlit
st.set_page_config(page_title="Brain Tumor Prediction", layout="wide")
st.write("Upload an MRI image and the model will predict if there is a brain tumor.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='Uploaded Image')
    
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    
    prediction = model.predict(img_array)
    pred_class = classes[np.argmax(prediction)]
    confidence = np.max(prediction)
    
    st.write(f"Prediction: **{pred_class}**")
    st.write(f"Confidence: **{confidence*100:.2f}%**")
