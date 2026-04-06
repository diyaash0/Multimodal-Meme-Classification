import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.applications import VGG16

# -------------------- Load Data --------------------
def load_data(data_dir):
    train_text = np.load(os.path.join(data_dir, 'train_text.npy'), allow_pickle=True)
    train_img = np.load(os.path.join(data_dir, 'train_img.npy'))
    train_labels = np.load(os.path.join(data_dir, 'train_labels.npy'))

    test_text = np.load(os.path.join(data_dir, 'test_text.npy'), allow_pickle=True)
    test_img = np.load(os.path.join(data_dir, 'test_img.npy'))
    test_labels = np.load(os.path.join(data_dir, 'test_labels.npy'))

    return (train_text, train_img, train_labels), (test_text, test_img, test_labels)

# -------------------- GloVe Embedding Layer --------------------
def create_embedding_layer(embedding_path, tokenizer, max_len, embed_dim=50):
    embeddings_index = {}
    with open(embedding_path, encoding="utf8") as f:
        for line in f:
            values = line.split()
            word = values[0]
            coefs = np.asarray(values[1:], dtype='float32')
            embeddings_index[word] = coefs

    word_index = tokenizer.word_index
    embedding_matrix = np.zeros((len(word_index) + 1, embed_dim))
    for word, i in word_index.items():
        embedding_vector = embeddings_index.get(word)
        if embedding_vector is not None:
            embedding_matrix[i] = embedding_vector

    embedding_layer = layers.Embedding(
        len(word_index) + 1,
        embed_dim,
        weights=[embedding_matrix],
        input_length=max_len,
        trainable=False
    )
    return embedding_layer

# -------------------- Build Multimodal Model --------------------
def build_multimodal_model(vocab_size, max_len, embedding_matrix):
    # Text branch
    text_input = Input(shape=(max_len,))
    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=50,
        weights=[embedding_matrix],
        input_length=max_len,
        trainable=False
    )(text_input)
    x = layers.Bidirectional(layers.LSTM(64))(x)
    x = layers.Dense(64, activation='relu')(x)

    # Image branch
    img_input = Input(shape=(224, 224, 3))
    base_model = VGG16(weights='imagenet', include_top=False, input_tensor=img_input)
    for layer in base_model.layers[:-4]:   # fine-tune last 4 layers
        layer.trainable = False
    y = layers.Flatten()(base_model.output)
    y = layers.Dense(128, activation='relu')(y)

    # Fusion
    combined = layers.concatenate([x, y])
    z = layers.Dense(128, activation='relu')(combined)
    z = layers.Dropout(0.4)(z)
    output = layers.Dense(1, activation='sigmoid')(z)

    model = Model(inputs=[text_input, img_input], outputs=output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model
