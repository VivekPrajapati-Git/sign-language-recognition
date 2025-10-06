import tensorflow as tf
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D,MaxPool2D,Flatten,Dense,Dropout,BatchNormalization
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
import numpy as np

train_path = "/kaggle/input/sign-language-mnist/sign_mnist_train.csv"
test_path = "/kaggle/input/sign-language-mnist/sign_mnist_test.csv"

train = pd.read_csv(train_path)

x = train.drop('label',axis=1).values
y = train['label'].values

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

# Train for CNN input
x_train = x_train.reshape(x_train.shape[0],28,28,1) /255.0
x_test = x_test.reshape(x_test.shape[0],28,28,1) / 255.0

# One Hot Encoding
y_train = to_categorical(y_train,26)
y_test = to_categorical(y_test,26)

# Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
)

# Build CNN
model = Sequential([
    Conv2D(32,(3,3),activation='relu',input_shape=(28,28,1)),
    BatchNormalization(),
    MaxPool2D((2,2)),
    Conv2D(64,(3,3),activation='relu'),
    BatchNormalization(),
    MaxPool2D((2,2)),
    Flatten(),
    Dense(128,activation='relu'),
    Dropout(0.2),
    Dense(26,activation='softmax')
])

EarlyStopping = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    datagen.flow(x_train,y_train,batch_size=128),
    epochs=70,
    validation_data=(x_test,y_test),
    callbacks=[EarlyStopping],
)

#model.save("sign-language-recognition.h5")
