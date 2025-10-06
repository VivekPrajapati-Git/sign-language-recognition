import requests
import numpy as np
import cv2
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras.layers import DepthwiseConv2D , Dense

# Defining the convolution Attention layer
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

# Load the model
model_path = "C:\\Users\\sandhya\\Downloads\\sign_language_cvt.h5"
model = tf.keras.models.load_model(model_path,custom_objects={'ConvAttention': ConvAttention})

# Labels map (Sign Language MNIST has 24 classes, skips J & Z)
labels_map = {i: chr(65+i) for i in range(26) if i not in [9, 25]}  # Skip J(9), Z(25)
labels_map = dict(enumerate(labels_map.values()))  # reindex 0–23

# Mediapipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Ret is not recognised")
        break

    # Process with mediapipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    sign = "?"  # default when no hand detected

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]

        # Get bounding box
        h, w, _ = frame.shape
        x_min = int(min([lm.x for lm in hand_landmarks.landmark]) * w) - 20
        y_min = int(min([lm.y for lm in hand_landmarks.landmark]) * h) - 20
        x_max = int(max([lm.x for lm in hand_landmarks.landmark]) * w) + 20
        y_max = int(max([lm.y for lm in hand_landmarks.landmark]) * h) + 20

        # Keep inside frame
        x_min, y_min = max(0, x_min), max(0, y_min)
        x_max, y_max = min(w, x_max), min(h, y_max)

        # Crop hand
        hand_img = frame[y_min:y_max, x_min:x_max]
        if hand_img.size > 0:
            gray_hand = cv2.cvtColor(hand_img, cv2.COLOR_BGR2GRAY)
            roi = cv2.resize(gray_hand, (28,28)) / 255.0
            roi = roi.reshape(1,28,28,1).astype("float32")

            try:
                preds = model.predict(roi,verbose=0)
                pred_class = int(np.argmax(preds[0]))  # pick highest prob
                sign = labels_map[pred_class]
            except Exception as e:
                print("Prediction error")

        # Draw landmarks
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Draw bounding box
        cv2.rectangle(frame, (x_min,y_min), (x_max,y_max), (255,0,0), 2)

    # Show prediction
    cv2.putText(frame, f"Sign: {sign}", (50,100), cv2.FONT_HERSHEY_SIMPLEX,
                2, (0,255,0), 3)

    cv2.imshow("Sign Language Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
