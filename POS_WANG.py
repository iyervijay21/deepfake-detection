import math
import numpy as np
from scipy import signal
from .. import utils

def _process_video(frames):
    """Calculates the average value of each frame."""
    RGB = []
    for frame in frames:
        summation = np.sum(np.sum(frame, axis=0), axis=0)
        RGB.append(summation / (frame.shape[0] * frame.shape[1]))
    return np.asarray(RGB)

def POS_WANG(frames, fs):
    WinSec = 1.6
    RGB = _process_video(frames)
    N = RGB.shape[0]
    H = np.zeros((1, N))
    l = math.ceil(WinSec * fs)

    for n in range(N):
        m = n - l
        if m >= 0:
            Cn = np.true_divide(RGB[m:n, :], np.mean(RGB[m:n, :], axis=0))
            Cn = np.mat(Cn).H
            S = np.matmul(np.array([[0, 1, -1], [-2, 1, 1]]), Cn)
            h = S[0, :] + (np.std(S[0, :]) / np.std(S[1, :])) * S[1, :]
            mean_h = np.mean(h)
            for temp in range(h.shape[1]):
                h[0, temp] = h[0, temp] - mean_h
            H[0, m:n] = H[0, m:n] + (h[0])
    BVP = H[0, :]  # Convert to a 1D array

    # Apply sliding-window detrending: split the signal into 15 segments and subtract the segment mean.
    num_windows = 15
    N = len(BVP)
    window_size = int(np.ceil(N / num_windows))
    detrended = np.zeros_like(BVP)
    for i in range(num_windows):
        start = i * window_size
        end = min((i+1) * window_size, N)
        seg = BVP[start:end]
        detrended[start:end] = seg - np.mean(seg)

    # Apply a 4th-order Butterworth bandpass filter with cutoff frequencies 0.8 and 3 Hz.
    nyq = 0.5 * fs
    low = 0.8 / nyq
    high = 3.0 / nyq
    b, a = signal.butter(4, [low, high], btype='band')
    filtered = signal.filtfilt(b, a, detrended.astype(np.double))
    return filtered 