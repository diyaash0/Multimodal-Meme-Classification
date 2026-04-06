import os
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing import image
from sklearn.preprocessing import LabelEncoder

# -------------------- Paths and constants --------------------
DATA_DIR = "data"
IMG_DIR = os.path.join(DATA_DIR, "images")
IMG_SIZE = (224, 224)
TEXT_COL = "sentence"
IMG_COL = "image_name"
LABEL_COL = "label"

# -------------------- Load CSV --------------------
train_df = pd.read_csv(os.path.join(DATA_DIR, "Training_meme_dataset.csv"))
val_df = pd.read_csv(os.path.join(DATA_DIR, "Validation_meme_dataset.csv"))
test_df = pd.read_csv(os.path.join(DATA_DIR, "Testing_meme_dataset.csv"))

print("Train CSV columns:", train_df.columns)

# -------------------- Encode labels --------------------
label_encoder = LabelEncoder()
train_df[LABEL_COL] = label_encoder.fit_transform(train_df[LABEL_COL])
val_df[LABEL_COL] = label_encoder.transform(val_df[LABEL_COL])
test_df[LABEL_COL] = label_encoder.transform(test_df[LABEL_COL])

# -------------------- Merge all texts for tokenizer --------------------
all_texts = train_df[TEXT_COL].astype(str).tolist() + \
            val_df[TEXT_COL].astype(str).tolist() + \
            test_df[TEXT_COL].astype(str).tolist()

# -------------------- Tokenizer --------------------
tokenizer = Tokenizer(num_words=10000)
tokenizer.fit_on_texts(all_texts)

# -------------------- Functions --------------------
def preprocess_text(df):
    seq = tokenizer.texts_to_sequences(df[TEXT_COL].astype(str))
    seq = pad_sequences(seq, maxlen=50, padding='post')
    return seq

def preprocess_img(img_name):
    img_path = os.path.join(IMG_DIR, img_name)
    if not os.path.exists(img_path):
        print(f"Warning: Image not found, skipping {img_path}")
        return None
    img_obj = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img_obj) / 255.0
    return img_array

def process_dataset(df):
    X_text = preprocess_text(df)
    X_img_list = [preprocess_img(p) for p in df[IMG_COL]]
    # Remove None images
    X_img = np.array([x for x in X_img_list if x is not None])
    y = df[LABEL_COL].astype(np.float32).values[:len(X_img)]  # match shapes
    return X_text[:len(X_img)], X_img, y

# -------------------- Process datasets --------------------
X_train_text, X_train_img, y_train = process_dataset(train_df)
X_val_text, X_val_img, y_val = process_dataset(val_df)
X_test_text, X_test_img, y_test = process_dataset(test_df)

# -------------------- Save processed data --------------------
np.save(os.path.join(DATA_DIR, "train_text.npy"), X_train_text)
np.save(os.path.join(DATA_DIR, "train_img.npy"), X_train_img)
np.save(os.path.join(DATA_DIR, "train_labels.npy"), y_train)

np.save(os.path.join(DATA_DIR, "val_text.npy"), X_val_text)
np.save(os.path.join(DATA_DIR, "val_img.npy"), X_val_img)
np.save(os.path.join(DATA_DIR, "val_labels.npy"), y_val)

np.save(os.path.join(DATA_DIR, "test_text.npy"), X_test_text)
np.save(os.path.join(DATA_DIR, "test_img.npy"), X_test_img)
np.save(os.path.join(DATA_DIR, "test_labels.npy"), y_test)

print("\nAll data processed and saved as .npy files.")