import os
import random
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.utils import class_weight
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_DIR = "dataset"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR  = os.path.join(DATA_DIR, "test")

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30
MODEL_SAVE_PATH = "best_brain_tumor_model.h5"

def cv_preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    eq = clahe.apply(gray)
    eq_3c = cv2.cvtColor(eq, cv2.COLOR_GRAY2RGB)
    resized = cv2.resize(eq_3c, IMG_SIZE[::-1])
    out = resized.astype("float32") / 255.0
    return out

def preprocessing_fn(x):
    x_uint8 = np.clip(x, 0, 255).astype(np.uint8)
    return cv_preprocess(x_uint8)

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocessing_fn,
    rotation_range=15,
    width_shift_range=0.06,
    height_shift_range=0.06,
    shear_range=0.05,
    zoom_range=0.08,
    horizontal_flip=True,
    fill_mode="nearest",
    validation_split=0.15
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocessing_fn
)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=True,
    subset="training",
    seed=SEED
)

val_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False,
    subset="validation",
    seed=SEED
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    color_mode="rgb",
    batch_size=1,
    class_mode="binary",
    shuffle=False
)

print("Class indices:", train_generator.class_indices)
classes_list = list(train_generator.class_indices.keys())

y_train_labels = train_generator.classes
cw = class_weight.compute_class_weight(class_weight='balanced', classes=np.unique(y_train_labels), y=y_train_labels)
class_weights = {i: cw[i] for i in range(len(cw))}
print("Class weights:", class_weights)

def build_model(input_shape=(*IMG_SIZE, 3)):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.3)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    model = models.Model(inputs=inp, outputs=out)
    return model

model = build_model()
optimizer = optimizers.Adam(learning_rate=1e-4)
model.compile(optimizer=optimizer,
              loss='binary_crossentropy',
              metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()])

es = callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)
rlrop = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
mckpt = callbacks.ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_loss', save_best_only=True)

steps_per_epoch = train_generator.samples // BATCH_SIZE
val_steps = max(1, val_generator.samples // BATCH_SIZE)

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    steps_per_epoch=steps_per_epoch,
    validation_data=val_generator,
    validation_steps=val_steps,
    class_weight=class_weights,
    callbacks=[es, rlrop, mckpt]
)

model.save("final_" + MODEL_SAVE_PATH)

test_steps = test_generator.samples
pred_probs = model.predict(test_generator, steps=test_steps)
preds = (pred_probs.flatten() >= 0.5).astype(int)
y_true = test_generator.classes

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
acc = accuracy_score(y_true, preds)
prec = precision_score(y_true, preds)
rec = recall_score(y_true, preds)
f1 = f1_score(y_true, preds)

print(acc, prec, rec, f1)
print(classification_report(y_true, preds, target_names=classes_list))

cm = confusion_matrix(y_true, preds)
print(cm)

fpr, tpr, _ = roc_curve(y_true, pred_probs)
roc_auc = auc(fpr, tpr)

metrics = {"accuracy":[acc], "precision":[prec], "recall":[rec], "f1_score":[f1], "roc_auc":[roc_auc]}
pd.DataFrame(metrics).to_csv("test_metrics.csv", index=False)

filenames = test_generator.filenames
outdf = pd.DataFrame({"filename": filenames, "true": y_true, "pred_prob": pred_probs.flatten(), "pred": preds})
outdf.to_csv("test_predictions.csv", index=False)
