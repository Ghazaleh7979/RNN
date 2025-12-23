import keras
from keras import Sequential
from keras.layers import SimpleRNN
import tensorflow as tf


x = tf.random.normal((1, 3, 2))

layer = SimpleRNN(4 , Input_shape = (None, 2), return_sequences=True)

output = layer(x)


