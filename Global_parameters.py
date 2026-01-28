import os
import numpy as np

# OFDM Parameters
K = 64 #서브캐리어 개수
CP = K // 4 #cyclic prefix길이. 여기서는 16개의 sample

# Pilot count (P==K이면 pilot-only, dataCarrier 없음)
P = 64 #파일럿 서브캐리어수

allCarriers = np.arange(K) #0~63까지의 인덱스

if P < K:
    pilotCarriers = allCarriers[:: K // P]
    dataCarriers = np.delete(allCarriers, pilotCarriers)
else:  # P == K
    pilotCarriers = allCarriers
    dataCarriers = np.array([], dtype=int)

mu = 2  # QPSK (2 bits per symbol)
payloadBits_per_OFDM = K * mu  # 128 bits

# Default SNR used in training script (main에서 별도로 씀)
SNRdb = 25

# Network params
n_hidden_1 = 500
n_hidden_2 = 250
n_hidden_3 = 120
n_output = 16  # predict first 16 bits

def Modulation(bits: np.ndarray) -> np.ndarray:
    """
    QPSK modulation:
      bits: shape (N*mu,)
      returns complex symbols shape (N,)
    """
    bits = np.asarray(bits)
    bit_r = bits.reshape((int(len(bits) / mu), mu))
    return (2 * bit_r[:, 0] - 1) + 1j * (2 * bit_r[:, 1] - 1)

def IDFT(OFDM_data):
    return np.fft.ifft(OFDM_data)

def addCP(OFDM_time):
    cp = OFDM_time[-CP:]
    return np.hstack([cp, OFDM_time])

def channel(signal, channelResponse, SNRdb):
    convolved = np.convolve(signal, channelResponse)
    signal_power = np.mean(np.abs(convolved) ** 2)
    sigma2 = signal_power * 10 ** (-SNRdb / 10)

    noise = np.sqrt(sigma2 / 2) * (
        np.random.randn(*convolved.shape) + 1j * np.random.randn(*convolved.shape)
    )
    return convolved + noise

def removeCP(signal):
    return signal[CP:(CP + K)]

def DFT(OFDM_RX):
    return np.fft.fft(OFDM_RX)

def ofdm_simulate(codeword, channelResponse, SNRdb):
    """
    Returns:
      features: float vector length 4*K (=256) [Re/Im of two received OFDMs]
      |H|: abs(channelResponse)
    """

    # (A) A "random OFDM" with pilots + (optional) data
    bits_data = np.random.binomial(n=1, p=0.5, size=(2 * (K - P),)).astype(np.int32)
    if bits_data.size > 0:
        QAM = Modulation(bits_data)
    else:
        QAM = np.array([], dtype=np.complex64)

    OFDM_data = np.zeros(K, dtype=complex)
    OFDM_data[pilotCarriers] = pilotValue
    if QAM.size > 0:
        OFDM_data[dataCarriers] = QAM

    OFDM_time = IDFT(OFDM_data)
    OFDM_withCP = addCP(OFDM_time)
    OFDM_RX = channel(OFDM_withCP, channelResponse, SNRdb)
    OFDM_RX_noCP = DFT(removeCP(OFDM_RX))

    # (B) A "codeword-mapped OFDM" (target-related)
    codeword = np.asarray(codeword).astype(np.int32)
    codeword_qam = Modulation(codeword)  # length K

    OFDM_data_codeword = np.zeros(K, dtype=complex)
    OFDM_data_codeword[np.arange(K)] = codeword_qam

    OFDM_time_codeword = IDFT(OFDM_data_codeword)
    OFDM_withCP_codeword = addCP(OFDM_time_codeword)
    OFDM_RX_codeword = channel(OFDM_withCP_codeword, channelResponse, SNRdb)
    OFDM_RX_noCP_codeword = DFT(removeCP(OFDM_RX_codeword))

    feat = np.concatenate([
        np.real(OFDM_RX_noCP), np.imag(OFDM_RX_noCP),
        np.real(OFDM_RX_noCP_codeword), np.imag(OFDM_RX_noCP_codeword),
    ])

    return feat.astype(np.float32), np.abs(channelResponse)

# Pilot file
Pilot_file_name = "Pilot_" + str(P)

if os.path.isfile(Pilot_file_name):
    print("Load Training Pilots txt:", Pilot_file_name)
    bits = np.loadtxt(Pilot_file_name, delimiter=",").astype(np.int32)
else:
    bits = np.random.binomial(n=1, p=0.5, size=(K * mu,)).astype(np.int32)
    np.savetxt(Pilot_file_name, bits, delimiter=",")

pilotValue = Modulation(bits)
