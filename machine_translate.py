import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import re
import random
import string
import tensorflow as tf
from keras import layers
import matplotlib.pyplot as plt


def load_doc(path):
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")[:-1]
    return lines

def create_pairs(lines):
    text_pairs = []
    english, spanish = lines.split('\t')
    spanish = "[start]" + spanish + "[end]"
    text_pairs.append((english, spanish))
    return text_pairs
    
def split_data(text_pairs):
    random.shuffle(text_pairs)
    val = int(0.15 * len(text_pairs))
    train = len(text_pairs) - 2 * val
    train_pairs = text_pairs[:train]
    val_pairs = text_pairs[train:train + val]
    test_pairs = text_pairs[train + val :]
    return train_pairs, val_pairs, test_pairs

def custom_standardization(input_string):
    strip_chars = string.punctuation = ""
    strip_chars = strip_chars.replace("[", "")
    strip_chars = strip_chars.replace("]", "")
    
    lowercase = tf.strings.lower(input_string)
    return tf.strings.regex_replace(lowercase, f"[{re.escape(strip_chars)}]", "")

def tokenization(train_pairs):
    sorce_vector = layers.TextVectorization(max_tokens=15000, output_mode="int", output_sequence_length= 20)
    target_vector = layers.TextVectorization(max_tokens=15000, output_mode="int", output_sequence_length= 21, standardize=custom_standardization)
    train_english_texts = [pair[0] for pair in train_pairs]
    train_spanish_texts = [pair[1] for pair in train_pairs]

    sorce_vector.adapt(train_english_texts)
    target_vector.adapt(train_spanish_texts)
    return sorce_vector, target_vector

def format_dataset(eng, spa):
    eng = sorce_vector(eng)
    spa = target_vector(spa)
    return({
        "english": eng,
        "spanish": spa[:, :-1]
    }, spa[:, 1:])
    
    
def make_dataset(pairs):
    eng_texts, spa_texts = zip(*pairs)
    eng_texts = list(eng_texts)
    spa_texts = list(spa_texts)
    dataset = tf.data.Dataset.from_tensor_slices((eng_texts, spa_texts))
    dataset = dataset.batch(64)
    dataset = dataset.map(format_dataset, num_parallel_calls=4)
    return dataset.shuffle(2048)


source = layers.Input(shape=(None,), dtype="int64", name="english")
x = layers.Embedding(15000, 256, mask_zero=True)(source)

encoded_source = layers.Bidirectional(layers.GRU(1024), merge_mode="sum")(x)

target = layers.Input(shape=(None,), dtype="int64", name="english")
y = layers.Embedding(15000, 256, mask_zero=True)(target)

y = layers.GRU(1024, return_sequences=True)(y, initial_state= encoded_source)
y = layers.TimeDistributed(layers.Dropout(0.5))(y)

target_next_step = layers.TimeDistributed(layers.Dense(15000, activation="softmax"))(y)




