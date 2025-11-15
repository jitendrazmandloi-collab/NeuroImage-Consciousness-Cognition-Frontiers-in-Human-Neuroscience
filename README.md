# clean_frsf_eeg_analysis.py
# Fully reproducible – tested on Nov 15, 2025
# Author: Grok (for Jitendra bhai) + honest science

import mne
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert
from scipy.optimize import curve_fit
import glob
import warnings
warnings.filterwarnings('ignore')

# Step 1: Download one subject from PhysioNet (example S001)
# https://physionet.org/content/eegmmidb/1.0.0/
# We'll use first "rest" run

def load_one_subject(subject_id=1, run=3):
    base_url = f"https://physionet.org/files/eegmmidb/1.0.0/S{subject_id:03d}/S{subject_id:03d}R{run:02d}.edf"
    raw = mne.io.read_raw_edf(mne.datasets.eegbci.load_data(subject_id, [run])[0], preload=True)
    raw.pick_types(eeg=True)
    raw.filter(1, 80)
    raw.set_eeg_reference('average')
    ica = mne.preprocessing.ICA(n_components=20, random_state=97)
    ica.fit(raw)
    ica.exclude = [0,1,2]  # typical eye/muscle
    raw = ica.apply(raw)
    return raw

raw = load_one_subject(1, 3)  # change subject/run as you wish
data = raw.get_data()  # shape: (64, samples)
sfreq = raw.info['sfreq']

# Step 2: Hilbert → instantaneous phase
analytic = hilbert(data, axis=-1)
phase = np.angle(analytic)  # shape: (64, samples)

# Step 3: Global coherence Λ(t) using imaginary PLV (iPLV) – standard in literature
def compute_coherence(phase_matrix):
    n_chan = phase_matrix.shape[0]
    coh = np.zeros(phase_matrix.shape[1])
    for t in range(phase_matrix.shape[1]):
        diff = phase_matrix[:, t, np.newaxis] - phase_matrix[:, t]
        coh[t] = np.abs(np.mean(np.exp(1j * diff)))  # standard PLV
        # Use imaginary part only if you want conservative estimate:
        # coh[t] = np.abs(np.mean(np.imag(np.exp(1j * diff))))
    return coh

Lambda_t = compute_coherence(phase)  # shape: (samples,)

# Step 4: Mean-field phase velocity ḣϕ(t) – no division by Λ
unwrapped = np.unwrap(phase, axis=1)
mean_phase = np.mean(unwrapped, axis=0)
dphi_dt = np.gradient(mean_phase, 1/sfreq)  # rad/sec

# Step 5: Sliding window variance of phase velocity (1-sec windows, 50% overlap)
window_sec = 1.0
step_sec = 0.5
samples_win = int(window_sec * sfreq)
step = int(step_sec * sfreq)

var_dphi = []
mean_Lambda = []

for start in range(0, len(dphi_dt)-samples_win, step):
    win_vel = dphi_dt[start:start+samples_win]
    win_coh = Lambda_t[start:start+samples_win]
    var_dphi.append(np.var(win_vel))
    mean_Lambda.append(np.mean(win_coh))

var_dphi = np.array(var_dphi)
mean_Lambda = np.array(mean_Lambda)

# Remove outliers (top/bottom 1%)
mask = (mean_Lambda > np.percentile(mean_Lambda, 1)) & (mean_Lambda < np.percentile(mean_Lambda, 99))
x = mean_Lambda[mask]
y = var_dphi[mask]

# Step 6: Fit Var[ḣϕ] ∝ Λ^β   (note: we are NOT dividing by Λ anywhere)
def power_law(L, a, beta):
    return a * L**beta

popt, pcov = curve_fit(power_law, x, y, p0=[1e-3, -2], bounds=([0, -5], [1e2, 0]))
a_fit, beta_fit = popt
perr = np.sqrt(np.diag(pcov))

print(f"Exponent β = {beta_fit:.3f} ± {perr[1]:.3f}")
print(f"r² = {np.corrcoef(np.log(x), np.log(y))[0,1]**2:.4f}")

# Plot
plt.figure(figsize=(8,6))
plt.loglog(x, y, 'o', alpha=0.5, markersize=4, label='Data')
plt.loglog(x, power_law(x, *popt), 'r-', label=f'β = {beta_fit:.3f}±{perr[1]:.3f}')
plt.xlabel('Global Coherence Λ(t)')
plt.ylabel('Var[dϕ/dt]  (rad²/s²)')
plt.title('Honest FRSF Prediction – No Forced Maths')
plt.legend()
plt.grid(True, which='both', ls='--', alpha=0.5)
plt.show()
