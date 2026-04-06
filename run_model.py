import os
import numpy as np
import pickle
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Flatten, Conv2D, MaxPooling2D, concatenate, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.text import Tokenizer
from sklearn.utils import class_weight

# -------------------- Paths --------------------
DATA_DIR = "data"

# -------------------- Load processed data --------------------
X_train_text = np.load(os.path.join(DATA_DIR, "train_text.npy"), allow_pickle=True)
X_train_img = np.load(os.path.join(DATA_DIR, "train_img.npy"), allow_pickle=True)
y_train = np.load(os.path.join(DATA_DIR, "train_labels.npy"), allow_pickle=True)

X_val_text = np.load(os.path.join(DATA_DIR, "val_text.npy"), allow_pickle=True)
X_val_img = np.load(os.path.join(DATA_DIR, "val_img.npy"), allow_pickle=True)
y_val = np.load(os.path.join(DATA_DIR, "val_labels.npy"), allow_pickle=True)

X_test_text = np.load(os.path.join(DATA_DIR, "test_text.npy"), allow_pickle=True)
X_test_img = np.load(os.path.join(DATA_DIR, "test_img.npy"), allow_pickle=True)
y_test = np.load(os.path.join(DATA_DIR, "test_labels.npy"), allow_pickle=True)

# -------------------- Tokenizer --------------------
MAX_WORDS = 10000
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")

# Convert all text elements to string
X_train_text_list = [str(t) for t in X_train_text]
tokenizer.fit_on_texts(X_train_text_list)

# Save tokenizer
with open(os.path.join(DATA_DIR, "tokenizer.pkl"), "wb") as f:
    pickle.dump(tokenizer, f)

print("Tokenizer saved!")

# -------------------- Model --------------------
# Text branch
text_input = Input(shape=(50,), name="text_input")  # matches pad_sequences length
x = Embedding(input_dim=MAX_WORDS, output_dim=128, input_length=50)(text_input)
text_branch = LSTM(64)(x)

# Image branch
img_input = Input(shape=(224, 224, 3), name="img_input")
y = Conv2D(32, (3,3), activation='relu')(img_input)
y = MaxPooling2D((2,2))(y)
y = Conv2D(64, (3,3), activation='relu')(y)
y = MaxPooling2D((2,2))(y)
image_branch = Flatten()(y)

# Merge
merged = concatenate([image_branch, text_branch])
merged = Dropout(0.3)(merged)
output = Dense(1, activation='sigmoid')(merged)

model = Model(inputs=[img_input, text_input], outputs=output)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# -------------------- Compute class weights --------------------
class_weights = class_weight.compute_class_weight(
    'balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = dict(enumerate(class_weights))
print("Class weights:", class_weight_dict)

# -------------------- Training --------------------
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

history = model.fit(
    [X_train_img, X_train_text],
    y_train,
    epochs=15,
    batch_size=16,  # adjust as needed
    validation_data=([X_val_img, X_val_text], y_val),
    class_weight=class_weight_dict,
    callbacks=[early_stop],
    shuffle=True
)

# -------------------- Save model --------------------
save_path = os.path.join(os.getcwd(), "meme_model.h5")
model.save(save_path)
print(f"Model saved at {save_path}")

# -------------------- Evaluate --------------------
loss, acc = model.evaluate([X_test_img, X_test_text], y_test)
print(f"Test Loss: {loss:.4f}, Test Accuracy: {acc:.4f}")
