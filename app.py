import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

model = load_model("brain_tumor_vgg16.h5")
classes = ['no','yes']  

st.set_page_config(page_title="PDF Question Answering", layout="wide")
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
