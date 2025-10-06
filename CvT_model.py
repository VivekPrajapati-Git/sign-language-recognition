import tensorflow as tf
from tensorflow.keras.layers import DepthwiseConv2D, BatchNormalization, Dense, Activation, Conv2D, LayerNormalization
from tensorflow.keras.layers import Add, Input, GlobalAveragePooling2D, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

# 1. Load Dataset
train_path = "/kaggle/input/sign-language-mnist/sign_mnist_train.csv"
test_path = "/kaggle/input/sign-language-mnist/sign_mnist_test.csv"

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

x_train = train.drop('label', axis=1).values.reshape(-1,28,28,1) / 255.0
y_train = to_categorical(train['label'].values, 26)

x_test = test.drop('label', axis=1).values.reshape(-1,28,28,1) / 255.0
y_test = to_categorical(test['label'].values, 26)

# Split train into train + val
x_train, x_val, y_train, y_val = train_test_split(
    x_train, y_train, test_size=0.2, random_state=42
)

# 2. Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=5,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1
)

# 3. ConvAttention Layer
class ConvAttention(tf.keras.layers.Layer):
    def __init__(self, num_heads, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.scale = self.embed_dim ** -0.5

        self.query = DepthwiseConv2D(kernel_size=3, padding='same')
        self.key = DepthwiseConv2D(kernel_size=3, padding='same')
        self.value = DepthwiseConv2D(kernel_size=3, padding='same')
        self.projection = Dense(embed_dim)

    def call(self, x):
        batch_size = tf.shape(x)[0]
        height = tf.shape(x)[1]
        width = tf.shape(x)[2]
        channels = x.shape[-1]

        query = self.query(x)
        key = self.key(x)
        values = self.value(x)

        query = tf.reshape(query, (batch_size, -1, channels))
        key = tf.reshape(key, (batch_size, -1, channels))
        values = tf.reshape(values, (batch_size, -1, channels))

        attention_weights = tf.matmul(query, key, transpose_b=True) / self.scale
        att_weight = tf.nn.softmax(attention_weights, axis=-1)

        context = tf.matmul(att_weight, values)
        output = tf.reshape(context, [batch_size, height, width, channels])
        return self.projection(output)

# 4. Transformer Block
def transformerBlock(x, embed_dim, num_heads, mlp_ratio=4):
    shortcut = x
    x = LayerNormalization()(x)
    x = ConvAttention(num_heads, embed_dim)(x)
    x = Dropout(0.1)(x)
    x = Add()([x, shortcut])

    shortcut = x
    x = LayerNormalization()(x)
    x = Conv2D(embed_dim * mlp_ratio, 1, activation='relu')(x)
    x = Dropout(0.1)(x)
    x = Conv2D(embed_dim, 1)(x)
    x = Add()([x, shortcut])
    return x

# 5. Convolutional Embedding
def convolutional_embedding(x, filters, stride=1, kernel_size=3):
    x = Conv2D(filters, kernel_size, strides=stride, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return x

# 6. Build CvT Model
def build_cvt(input_shape=(28,28,1), num_classes=26):
    input = Input(input_shape)

    x = convolutional_embedding(input, 32, stride=1)
    for _ in range(1):
        x = transformerBlock(x, 32, num_heads=1)

    x = convolutional_embedding(x, 64, stride=2)
    for _ in range(2):
        x = transformerBlock(x, 64, num_heads=2)

    x = convolutional_embedding(x, 128, stride=2)
    for _ in range(4):
        x = transformerBlock(x, 128, num_heads=4)

    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(num_classes, activation='softmax')(x)

    model = tf.keras.Model(input, x)
    return model

# 7. Compile Model
model = build_cvt()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# 8. Train Model
history = model.fit(
    datagen.flow(x_train, y_train, batch_size=128),
    epochs=50,
    validation_data=(x_val, y_val),
    callbacks=[early_stopping]
)

#model.save("sign_language_cvt.h5")
