import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, peak_widths
from scipy.fft import rfft, rfftfreq
from scipy.stats import skew, kurtosis

def ekstrak_fitur_100hz(sinyal, fs=100):
    nyq = 0.5 * fs
    lowcut = max(0.5, 0.1) / nyq
    highcut = min(8.0, nyq - 0.1) / nyq
    b, a = butter(3, [lowcut, highcut], btype='band')
    s = filtfilt(b, a, sinyal)
    s = (s - np.min(s)) / (np.max(s) - np.min(s) + 1e-8)

    puncak, _ = find_peaks(s, distance=int(0.4 * fs), prominence=0.2)
    lembah, _ = find_peaks(-s, distance=int(0.4 * fs), prominence=0.15)

    vpg = np.gradient(s, 1/fs)
    apg = np.gradient(vpg, 1/fs)

    spektrum = np.abs(rfft(s - np.mean(s)))
    freqs = rfftfreq(len(s), d=1/fs)
    energi_total = np.sum(spektrum**2) + 1e-8
    energi_rendah = np.sum(spektrum[freqs <= 8.0]**2)
    rasio_energi_rendah = energi_rendah / energi_total

    if len(puncak) > 0:
        pw_50 = peak_widths(s, puncak, rel_height=0.5)[0] / fs
        pw_25 = peak_widths(s, puncak, rel_height=0.75)[0] / fs
        pw_75 = peak_widths(s, puncak, rel_height=0.25)[0] / fs
    else:
        pw_50 = pw_25 = pw_75 = [np.nan]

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
        'rata2_sinyal': float(np.mean(s)), 'std_sinyal': float(np.std(s)),
        'skewness': float(skew(s)), 'kurtosis': float(kurtosis(s, fisher=True)),
        'vpg_max': float(np.max(vpg)), 'vpg_min': float(np.min(vpg)),
        'rasio_vpg': float(np.min(vpg) / (np.max(vpg) + 1e-8)),
        'apg_max': float(np.max(apg)), 'apg_min': float(np.min(apg)),
        'rasio_apg': float(np.min(apg) / (np.max(apg) + 1e-8)),
        'energi_fft': float(rasio_energi_rendah),
        'pw_25': float(np.median(pw_25)), 'pw_50': float(np.median(pw_50)), 'pw_75': float(np.median(pw_75)),
        'rise_time': float(np.median(rise_times)) if rise_times else 0.0,
        'decay_time': float(np.median(decay_times)) if decay_times else 0.0,
        'rasio_waktu': float(np.median(rasio_waktu)) if rasio_waktu else 0.0,
    }
