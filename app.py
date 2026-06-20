import os
import urllib.request
import numpy as np
import streamlit as st
import onnxruntime as ort

# ---- Basic Structures ----

st.title("Whatisit?")
st.write("Take a photo and I'll guess what it is.")

# ---- Get the AI brain (model) ----

MODEL_PATH = "mobilenetv2.onnx"
MODEL_URL = "https://huggingface.co/onnxmodelzoo/mobilenetv2-12/resolve/main/mobilenetv2-12.onnx"

if not os.path.exists(MODEL_PATH):
    st.write("Downloading the AI model for the first time, please wait...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    st.write("Model downloaded!")
else:
    st.write("Model already downloaded, ready to go.")

# ---- Get the answer key (the model outputs are in numbers, this key is to convert numbers to texts)----

LABELS_PATH = "imagenet_classes.txt"
LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"

if not os.path.exists(LABELS_PATH):
    st.write("Downloading the label list...")
    urllib.request.urlretrieve(LABELS_URL, LABELS_PATH)
    st.write("Labels downloaded!")
else:
    st.write("Labels already downloaded, ready to go.")

# ---- Processing the photo to match specifications to the trained images ----

from PIL import Image

def prepare_photo(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))
    array = np.array(image).astype("float32") / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    array = (array - mean) / std
    array = array.transpose(2, 0, 1)
    array = np.expand_dims(array, axis=0)
    return array.astype("float32")

# ---- Caching: load model/labels once, reuse every time (faster) ----
@st.cache_resource
def load_model():
    return ort.InferenceSession(MODEL_PATH)

@st.cache_resource
def load_labels():
    with open(LABELS_PATH, "r") as f:
        return [line.strip() for line in f.readlines()]

# ---- camera part ----

photo = st.camera_input("Take a picture")

if photo is not None:
    image = Image.open(photo)
    st.image(image, caption="Your photo")

    labels = load_labels()
    session = load_model()

    input_data = prepare_photo(image)
    input_name = session.get_inputs()[0].name
    results = session.run(None, {input_name: input_data})

    # Turn raw scores into percentages that add up to 100%
    scores = results[0][0]
    exp_scores = np.exp(scores - np.max(scores))
    probabilities = exp_scores / np.sum(exp_scores)

    # Get the top 3 guesses, ranked highest to lowest
    top_3_indices = np.argsort(probabilities)[::-1][:3]

    st.write("### Top guesses:")
    for index in top_3_indices:
        label = labels[index]
        confidence = probabilities[index] * 100
        st.write(f"**{label}** — {confidence:.1f}% confident")
        st.progress(float(probabilities[index]))