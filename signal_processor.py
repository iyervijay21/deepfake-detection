# signal_processor.py

import numpy as np
import csv
from scipy.fft import fft, fftfreq
import logging
import pywt

from toolbox.unsupervised_methods.methods.POS_WANG import POS_WANG

CWTSCALES           = np.arange(8, 32)

class SignalProcessor:
    """
    Processes each chunk’s sub‑regions, writes one CSV,
    and returns the two aggregated heatmaps + raw CWTs.
    """
    def __init__(self, csv_file="computed_subregion_values.csv"):
        self.csv_file = csv_file
        with open(self.csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "SampleName", "RegionName", "RPPG_Signal",
                "Composite_BVP", "HR_BPM", "SNR_dB",
                "FFT_Frequencies", "FFT_Magnitudes", "Wavelet_Feature"
            ])

    def process_sub_region(self, frames, fps, region_name=""):
        # POS_WANG → raw rPPG signal
        try:
            rppg = POS_WANG(frames, fps)
        except Exception as e:
            logging.error(f"POS_WANG error for {region_name}: {e}")
            return None
        if rppg.size == 0:
            return None

        # FFT
        n  = len(rppg)
        dt = 1/fps
        freqs = fftfreq(n, d=dt)
        mags  = np.abs(fft(rppg))/n
        pf    = freqs[:n//2]
        pm    = mags[:n//2]

        # HR & SNR
        valid = (pf>=0.8)&(pf<=3.0)
        if valid.any():
            vf    = pm[valid]; ff = pf[valid]
            idx   = np.argmax(vf)
            hr    = ff[idx]*60
            noise = np.delete(vf, idx)
            noise_p = noise.mean() if noise.size else vf.mean()
            snr   = 10*np.log10(vf[idx]/(noise_p+1e-8))
        else:
            hr, snr = None, None

        # Full CWT matrix (scaleogram)
        cwtmatr, _ = pywt.cwt(rppg, CWTSCALES, 'morl', sampling_period=dt)
        cwtmatr    = np.abs(cwtmatr)

        # wavelet‐feature vector (mean per scale)
        wfeat, _ = np.mean(cwtmatr, axis=1), None

        return {
            'RPPG_Signal':     rppg,
            'Composite_BVP':   rppg,
            'HR_BPM':          hr,
            'SNR_dB':          snr,
            'FFT_Frequencies': pf,
            'FFT_Magnitudes':  pm,
            'Wavelet_Feature': wfeat,
            'CWT_Matrix':      cwtmatr
        }

    def process_all_sub_regions(self, sample_name, sub_regions, fps, window_duration):
        all_rppg = []
        all_wave = []
        cwt_dict = {}

        with open(self.csv_file, 'a', newline='') as f:
            writer = csv.writer(f)
            for region, frames in sub_regions.items():
                res = self.process_sub_region(frames, fps, region)
                if res is None:
                    continue

                # collect for the two heatmaps
                all_rppg.append(res['Composite_BVP'])
                all_wave.append(res['Wavelet_Feature'])
                cwt_dict[region] = res['CWT_Matrix']

                # append one CSV row
                writer.writerow([
                    sample_name,
                    region,
                    np.array2string(res['RPPG_Signal'],    separator=','),
                    np.array2string(res['Composite_BVP'],  separator=','),
                    res['HR_BPM'],
                    res['SNR_dB'],
                    np.array2string(res['FFT_Frequencies'],separator=','),
                    np.array2string(res['FFT_Magnitudes'], separator=','),
                    np.array2string(res['Wavelet_Feature'],separator=',')
                ])

        H = np.vstack(all_rppg) if all_rppg else np.empty((0, window_duration*fps))
        M = np.vstack(all_wave) if all_wave else np.empty((0, len(CWTSCALES)))

        return H, M, cwt_dict
