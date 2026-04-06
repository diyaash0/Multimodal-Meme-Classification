import numpy as np
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing import image
import pickle

# ------------------ Load trained model ------------------
model = load_model("meme_model.h5")

# ------------------ Load tokenizer ------------------
with open("data/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# ------------------ Preprocess text ------------------
def preprocess_text(text, max_len=50):
    seq = tokenizer.texts_to_sequences([text])
    seq_pad = pad_sequences(seq, maxlen=max_len, padding='post')
    return seq_pad

# ------------------ Preprocess image ------------------
def preprocess_img(img_path, target_size=(224, 224)):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0  # normalize
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ------------------ Get branch outputs for debugging ------------------
def get_branch_outputs(model, img_data, text_data):
    # Use the same inputs for both branches (fix KeyError)
    img_branch = Model(inputs=model.inputs, outputs=model.get_layer(index=8).output)
    text_branch = Model(inputs=model.inputs, outputs=model.get_layer(index=7).output)
    merged_output = Model(inputs=model.inputs, outputs=model.get_layer(index=9).output)

    img_feat = img_branch.predict([img_data, text_data])
    text_feat = text_branch.predict([img_data, text_data])
    merged_feat = merged_output.predict([img_data, text_data])
    
    return img_feat, text_feat, merged_feat

# ------------------ Predict meme ------------------
def predict_meme(img_path, text):
    img_data = preprocess_img(img_path)
    text_data = preprocess_text(text)

    # ---------- Debug branch outputs ----------
    img_feat, text_feat, merged_feat = get_branch_outputs(model, img_data, text_data)
    print("Image branch shape:", img_feat.shape)
    print("Text branch shape:", text_feat.shape)
    print("Merged features shape:", merged_feat.shape)
    print("Merged features values (first 10):", merged_feat[0][:10])

    # ---------- Normal prediction ----------
    pred = model.predict([img_data, text_data])[0][0]
    label = "Offensive" if pred >= 0.5 else "Non-Offensive"
    return label, pred

# ------------------ Example usage ------------------
if __name__ == "__main__":
    img_path = "data/images/uDbb5Gk.png"  # replace with your image
    text = "This is a test meme"           # replace with your text
    
    label, confidence = predict_meme(img_path, text)
    print(f"Prediction: {label}, Confidence: {confidence:.2f}")
