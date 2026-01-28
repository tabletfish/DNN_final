#%%초반 SETTING
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from generations import *
import numpy as np
import scipy.io as sio
import os, time


#ERR생성

def bit_err(y_true, y_pred):
    # 비교 전에 float로 통일
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    y_true_bin = tf.cast(y_true > 0.5, tf.float32)
    y_pred_bin = tf.cast(y_pred > 0.5, tf.float32)

    per_sample_err = 1.0 - tf.reduce_mean(
        tf.cast(tf.equal(y_pred_bin, y_true_bin), tf.float32),
        axis=1
    )
    return tf.reduce_mean(per_sample_err)



#%%model def
input_bits = keras.Input(shape=(payloadBits_per_OFDM * 2,), name="input_bits")
print(payloadBits_per_OFDM * 2)

x = layers.BatchNormalization()(input_bits)
x = layers.Dense(n_hidden_1, activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(n_hidden_2, activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(n_hidden_3, activation='relu')(x)
x = layers.BatchNormalization()(x)

output = layers.Dense(n_output, activation='sigmoid')(x)
model = keras.Model(inputs=input_bits, outputs=output)

#%%model compile

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=[bit_err]
)

model.summary()
#로그
run_id = time.strftime("run_%Y%m%d-%H%M%S")
log_dir = os.path.join("logs", run_id)

tb = keras.callbacks.TensorBoard(
    log_dir=log_dir,
    histogram_freq=1,         # 가중치/활성값 히스토그램(느려질 수 있음)
    write_graph=True,
    update_freq="epoch"
)


#%%model checkpoint

checkpoint = keras.callbacks.ModelCheckpoint(
    filepath="./temp_trained_25.weights.h5",
    monitor="val_bit_err",
    save_best_only=True,
    save_weights_only=True,
    mode="min",
    verbose=1
)

#%%학습
model.fit(
    training_gen(1000, 25),
    steps_per_epoch=50,
    epochs=10000,
    validation_data=validation_gen(1000, 25),
    validation_steps=1,
    callbacks=[checkpoint, tb],   # ✅ tb 추가
    verbose=2,
)


#%%평가
model.load_weights("./temp_trained_25.weights.h5")

BER = []
for SNR in range(5, 30, 5):
    results = model.evaluate(
        validation_gen(10000, SNR),
        steps=1,
        verbose=0
    )
    BER.append(results[1])
    print(f"SNR={SNR}, BER={results[1]}")



#%%save in matlab



BER_matlab = np.array(BER)
sio.savemat("BER.mat", {"BER": BER_matlab})
