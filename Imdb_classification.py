from keras.datasets import imdb
from keras.utils import pad_sequences
from keras.layers import Dense, SimpleRNN, Embedding
from keras.models import Sequential

max_feature = 20000
max_len = 80
batch_size = 32

(train_data, train_label), (test_data, test_label) = imdb.load_data(num_words=10000)

train_data = pad_sequences(train_data, maxlen=max_len)
test_data = pad_sequences(test_data, maxlen=max_len)

model = Sequential()
model.add(Embedding(max_feature, 128))
model.add(SimpleRNN(128))
model.add(Dense(1, activation='sigmoid'))

model.compile(loss= 'binary_crossentropy',
              optimizer= 'adam',
              metrics=['accuracy'])

model.fit(train_data, train_label, batch_size=batch_size, epochs=15, validation_data=(test_data, test_label))

loss, acc = model.evaluate(test_data, test_label, batch_size= batch_size)

print(loss)