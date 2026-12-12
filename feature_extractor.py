
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, peak_widths
from scipy.fft import rfft, rfftfreq

def ekstrak_fitur_100hz(sinyal, fs=100):
    # 1. Bandpass Filter 0.5 - 8.0 Hz
    nyq = 0.5 * fs
    lowcut = max(0.5, 0.1) / nyq  
    highcut = min(8.0, nyq - 0.1) / nyq
    b, a = butter(3, [lowcut, highcut], btype='band')
    s = filtfilt(b, a, sinyal)
    s = (s - np.min(s)) / (np.max(s) - np.min(s) + 1e-8)
    
    # 2. Deteksi Puncak & Lembah
    puncak, _ = find_peaks(s, distance=int(0.4 * fs), prominence=0.2)
    lembah, _ = find_peaks(-s, distance=int(0.4 * fs), prominence=0.15)
    
    # 3. VPG & APG
    vpg = np.gradient(s, 1/fs)
    apg = np.gradient(vpg, 1/fs)
    
    # 4. Fitur Frekuensi (FFT)
    spektrum = np.abs(rfft(s - np.mean(s)))
    freqs = rfftfreq(len(s), d=1/fs)
    energi_total = np.sum(spektrum**2) + 1e-8
    energi_rendah = np.sum(spektrum[freqs <= 8.0]**2)
    rasio_energi_rendah = energi_rendah / energi_total
    
    # 5. Lebar Pulsa
    if len(puncak) > 0:
        pw_50 = peak_widths(s, puncak, rel_height=0.5)[0] / fs
        pw_25 = peak_widths(s, puncak, rel_height=0.75)[0] / fs
        pw_75 = peak_widths(s, puncak, rel_height=0.25)[0] / fs
    else:
        pw_50 = pw_25 = pw_75 = [np.nan]
    
    # 6. Rise Time & Decay Time
    rise_times, decay_times, rasio_waktu = [], [], []
    for p in puncak:
        l_kiri = lembah[lembah < p]
        l_kanan = lembah[lembah > p]
        if len(l_kiri) > 0:
            rt = (p - l_kiri[-1]) / fs
            if 0.05 < rt < 0.5: rise_times.append(rt)
        if len(l_kanan) > 0:
            dt = (l_kanan[0] - p) / fs
            if 0.1 < dt < 1.0: decay_times.append(dt)
        if len(l_kiri) > 0 and len(l_kanan) > 0:
            rt = (p - l_kiri[-1]) / fs
            dt = (l_kanan[0] - p) / fs
            if 0.05 < rt < 0.5 and 0.1 < dt < 1.0:
                rasio_waktu.append(rt / dt)

    return {
        'rata2_sinyal': np.mean(s), 'std_sinyal': np.std(s),
        'skewness': pd.Series(s).skew(), 'kurtosis': pd.Series(s).kurt(),
        'vpg_max': np.max(vpg), 'vpg_min': np.min(vpg),
        'rasio_vpg': np.min(vpg) / (np.max(vpg) + 1e-8),
        'apg_max': np.max(apg), 'apg_min': np.min(apg),
        'rasio_apg': np.min(apg) / (np.max(apg) + 1e-8),
        'energi_fft': rasio_energi_rendah,
        'pw_25': np.median(pw_25), 'pw_50': np.median(pw_50), 'pw_75': np.median(pw_75),
        'rise_time': np.median(rise_times) if rise_times else np.nan,
        'decay_time': np.median(decay_times) if decay_times else np.nan,
        'rasio_waktu': np.median(rasio_waktu) if rasio_waktu else np.nan,
    }
