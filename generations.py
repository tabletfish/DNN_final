from Global_parameters import *
import numpy as np

channel_train = np.load('channel_train.npy')
train_size = channel_train.shape[0]

channel_test = np.load('channel_test.npy')
test_size = channel_test.shape[0]


def training_gen(bs, SNRdb=20):
    while True:
        index = np.random.choice(np.arange(train_size), size=bs)
        H_total = channel_train[index]
        input_samples = []
        input_labels = []
        for H in H_total:
            bits = np.random.binomial(n=1, p=0.5, size=(payloadBits_per_OFDM,)).astype(np.float32)
            signal_output, _ = ofdm_simulate(bits, H, SNRdb)

            input_labels.append(bits[0:16])  # 이미 float32
            input_samples.append(np.asarray(signal_output, dtype=np.float32))

        yield (np.asarray(input_samples, dtype=np.float32),
               np.asarray(input_labels, dtype=np.float32))


def validation_gen(bs, SNRdb=20):
    while True:
        index = np.random.choice(np.arange(test_size), size=bs)
        H_total = channel_test[index]
        input_samples = []
        input_labels = []
        for H in H_total:
            bits = np.random.binomial(n=1, p=0.5, size=(payloadBits_per_OFDM,)).astype(np.float32)
            signal_output, _ = ofdm_simulate(bits, H, SNRdb)

            input_labels.append(bits[0:16])
            input_samples.append(np.asarray(signal_output, dtype=np.float32))

        yield (np.asarray(input_samples, dtype=np.float32),
               np.asarray(input_labels, dtype=np.float32))
