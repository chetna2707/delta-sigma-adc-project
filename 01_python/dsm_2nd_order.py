import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. System Parameters (matching specs.txt)
# ==========================================
fB = 1000.0          # Signal bandwidth = 1 kHz
OSR = 64             # Oversampling ratio
fs = 2 * fB * OSR    # Sampling frequency = 128 kHz
Vref = 1.0           # Reference voltage (+1.0 V / -1.0 V)
Ain = 0.5 * Vref     # Input amplitude (0.5 V keeps 2nd-order loop stable)

# Coherent sampling: choose N as a power of 2 and an odd prime number of cycles
N = 2**15            # 32,768 samples (~0.256 s duration)
M = 65               # 65 cycles -> fin = 65 * 128000 / 32768 = 253.91 Hz
fin = M * fs / N

t = np.arange(N) / fs
x = Ain * np.sin(2 * np.pi * fin * t)

# ==========================================
# 2. 2nd-Order Delta-Sigma Modulator Loop
#    (Discrete-time CIFB equivalent)
# ==========================================
y1 = 0.0   # Integrator 1 state
y2 = 0.0   # Integrator 2 state
y_prev = 0.0  # Previous 1-bit DAC output (-1 or +1)

bs_bits = np.zeros(N, dtype=int)      # 0 or 1 (for Verilog $readmemb)
bs_analog = np.zeros(N, dtype=float)  # -Vref or +Vref (for FFT)

for n in range(N):
    # Integrator 1: integrates input minus feedback
    y1 = y1 + 0.5 * (x[n] - y_prev)
    # Integrator 2: integrates y1 minus feedback
    y2 = y2 + 0.5 * (y1 - y_prev)
    
    # 1-bit Quantizer (Comparator)
    if y2 >= 0.0:
        bs_bits[n] = 1
        y_prev = Vref
    else:
        bs_bits[n] = 0
        y_prev = -Vref
        
    bs_analog[n] = y_prev

# Save 1-bit bitstream to project root & 01_python folder for Verilog testbench
np.savetxt("bs_out_ideal.txt", bs_bits, fmt="%d")
print(f"Saved {N} samples to bs_out_ideal.txt (fin = {fin:.2f} Hz)")

# ==========================================
# 3. FFT / PSD & Dynamic Metrics
# ==========================================
def calc_metrics(signal, fs, fB, fin):
    N_pts = len(signal)
    # Hann window reduces spectral leakage
    window = np.hanning(N_pts)
    sig_w = (signal - np.mean(signal)) * window
    
    # One-sided FFT normalized by window sum
    X = np.fft.rfft(sig_w)
    freqs = np.fft.rfftfreq(N_pts, d=1.0/fs)
    psd = (np.abs(X) ** 2)
    psd_norm = psd / np.max(psd)
    psd_db = 10 * np.log10(psd_norm + 1e-20)
    
    # Find signal bin and integrate signal vs. in-band noise power
    sig_bin = int(round(fin * N_pts / fs))
    bw_bin = int(np.floor(fB * N_pts / fs))
    
    # Hann window main lobe spans roughly +/- 3 bins
    sig_bins = np.arange(max(1, sig_bin - 3), min(len(psd), sig_bin + 4))
    sig_power = np.sum(psd[sig_bins])
    
    inband_mask = np.zeros(len(psd), dtype=bool)
    inband_mask[1:bw_bin + 1] = True
    inband_mask[sig_bins] = False
    
    noise_power = np.sum(psd[inband_mask])
    sndr_db = 10 * np.log10(sig_power / (noise_power + 1e-20))
    enob = (sndr_db - 1.76) / 6.02
    
    # Spurious-Free Dynamic Range (SFDR)
    max_spur = np.max(psd[inband_mask])
    sfdr_db = 10 * np.log10(sig_power / (max_spur + 1e-20))
    
    return freqs, psd_db, sndr_db, sfdr_db, enob

freqs, psd_db, sndr, sfdr, enob = calc_metrics(bs_analog, fs, fB, fin)

print(f"--- 2nd-Order Modulator (Raw 1-bit Stream) ---")
print(f"SNDR (in-band 0-{fB:.0f} Hz): {sndr:.2f} dB")
print(f"SFDR (in-band)          : {sfdr:.2f} dB")
print(f"ENOB                    : {enob:.2f} bits")

# ==========================================
# 4. Plot Time Domain & PSD Noise Shaping
# ==========================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

# Time-domain snippet
samples_show = 400
ax1.plot(t[:samples_show] * 1e3, x[:samples_show], label="Analog Input x(t)", linewidth=2)
ax1.step(t[:samples_show] * 1e3, bs_analog[:samples_show], where="post", alpha=0.45, label="1-bit Output (±Vref)")
ax1.set_title("2nd-Order ΔΣ Modulator — Time Domain (First 400 Samples)")
ax1.set_xlabel("Time (ms)")
ax1.set_ylabel("Amplitude (V)")
ax1.legend(loc="upper right")
ax1.grid(True, alpha=0.3)

# Frequency-domain PSD (Log frequency axis to show +40 dB/dec slope)
ax2.semilogx(freqs[1:], psd_db[1:], linewidth=0.8, color="#1B365D", label="1-bit Output PSD")
ax2.axvline(fB, color="red", linestyle="--", label=f"Signal Bandwidth fB = {fB/1e3:.1f} kHz")

# Reference +40 dB/decade slope line
f_ref = np.array([2e3, 20e3])
y_ref = -95 + 40 * np.log10(f_ref / f_ref[0])
ax2.semilogx(f_ref, y_ref, "g--", linewidth=2, label="+40 dB/decade Noise Shaping")

ax2.set_title(f"Power Spectral Density (SNDR = {sndr:.1f} dB, ENOB = {enob:.2f} bits)")
ax2.set_xlabel("Frequency (Hz)")
ax2.set_ylabel("Normalized Magnitude (dB)")
ax2.set_xlim([100, fs / 2])
ax2.set_ylim([-140, 5])
ax2.legend(loc="lower right")
ax2.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.savefig("01_python/dsm_2nd_order_psd.png", dpi=150)
plt.show()