"""
Projet Mathématiques & Signal — Strasbourg-Entzheim (1950–2024)
"""

import csv
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.signal import find_peaks
import matplotlib.ticker as ticker
import contextlib
import sys


OUTPUT_DIR = "output"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)

    def flush(self):
        for f in self.files:
            f.flush()

class Signal:
    def __init__(self, function, sampling_frequency):
        self.function = function
        self.sampling_frequency = float(sampling_frequency)

    def evaluate(self, t):
        return self.function(t)

    def samples(self, start_time, end_time):
        step = 1.0 / self.sampling_frequency
        t = np.arange(start_time, end_time, step)
        y = np.array([self.evaluate(ti) for ti in t], dtype=float)
        return t, y

    def plot(self, start_time, end_time, sampled=False, filename=None):
        t, y = self.samples(start_time, end_time)
        plt.figure(figsize=(10, 4))
        if sampled:
            plt.plot(t, y, "b+")
        else:
            plt.plot(t, y)
        plt.xlabel("Temps (jours)")
        plt.ylabel("Amplitude")
        plt.title("Représentation du signal")
        plt.grid(True)
        plt.tight_layout()
        if filename:
            plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300, bbox_inches='tight')
            print(f"Sauvegardé : {OUTPUT_DIR}/{filename}")
        plt.close()

    def spectrum(self, end_freq, acquisition_duration, unilateral=True, fourier_transform=False, filename=None):
        n = int(acquisition_duration * self.sampling_frequency)
        t = np.linspace(0, acquisition_duration, n, endpoint=False)
        y = np.array([self.evaluate(ti) for ti in t], dtype=float)

        freqs = np.fft.fftfreq(n, d=1.0 / self.sampling_frequency)
        Y = np.fft.fft(y)

        if fourier_transform:
            spec = np.abs(Y) * acquisition_duration * 2
        else:
            spec = np.abs(Y)
        spec /= n

        if unilateral:
            spec = spec.copy()
            spec[1:] *= 2
            mask = (freqs >= 0) & (freqs <= end_freq)
            freqs = freqs[mask]
            spec = spec[mask]
        else:
            mask = (np.abs(freqs) <= end_freq)
            freqs = freqs[mask]
            spec = spec[mask]

        plt.figure(figsize=(10, 4))
        plt.plot(freqs, spec)
        plt.xlabel("Fréquence (cycles/jour)")
        plt.ylabel("Amplitude du spectre")
        plt.title("Spectre du signal" + (" (unilatéral)" if unilateral else " (bilatéral)"))
        plt.grid(True)
        plt.tight_layout()
        if filename:
            plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300, bbox_inches='tight')
            print(f"Sauvegardé : {OUTPUT_DIR}/{filename}")
        plt.close()

    def autocorrelation(self, start_time, end_time):
        t, y = self.samples(start_time, end_time)
        N = len(y)

        ac_full = np.correlate(y, y, mode="full") / N
        ac = ac_full[N - 1:]

        lag_t = np.arange(0, len(ac)) * (1.0 / self.sampling_frequency)

        return Signal(lambda x: float(np.interp(x, lag_t, ac)), self.sampling_frequency)

# ---------------------------
# Lecture CSV + interpolation
# ---------------------------

def to_float(s):
    if s is None:
        return np.nan
    s = s.strip()
    if s == "" or s.lower() == "nan":
        return np.nan
    try:
        return float(s)
    except Exception:
        return np.nan

def read_csv_series(csv_path, var):
    dates = []
    y = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "time" not in reader.fieldnames or var not in reader.fieldnames:
            raise ValueError("Colonnes nécessaires absentes (time ou variable).")

        for row in reader:
            d = datetime.strptime(row["time"], "%Y-%m-%d")
            dates.append(d)
            y.append(to_float(row[var]))

    if not dates:
        raise ValueError("CSV vide.")

    d0 = dates[0]
    t_days = np.array([(d - d0).days for d in dates], dtype=float)
    y = np.array(y, dtype=float)
    return t_days, y, dates

def fill_nan_linear(t, y):
    y = y.copy()
    valid = np.where(~np.isnan(y))[0]
    if len(valid) == 0:
        raise ValueError("Toutes les valeurs sont manquantes.")

    nan_idx = np.where(np.isnan(y))[0]
    if len(nan_idx) > 0:
        y[nan_idx] = np.interp(t[nan_idx], t[valid], y[valid])

    return y

def signal_from_samples(t_days, y_filled, fs=1.0):
    t = np.array(t_days, dtype=float)
    y = np.array(y_filled, dtype=float)
    return Signal(lambda x: float(np.interp(x, t, y)), fs)

# ============================
# PROGRAMME PRINCIPAL
# ============================

def analyze_variable(csv_path, var_name, fs=1.0):
    output_dir = os.path.join("output", var_name)
    os.makedirs(output_dir, exist_ok=True)
    global OUTPUT_DIR
    OUTPUT_DIR = output_dir

    log_path = os.path.join(output_dir, "terminal_output.txt")
    with open(log_path, "w", encoding="utf-8") as log_file:
        tee = Tee(sys.stdout, log_file)
        with contextlib.redirect_stdout(tee):
            t, y_raw, dates = read_csv_series(csv_path, var_name)
            missing = int(np.isnan(y_raw).sum())
            if missing == len(y_raw):
                print(f"variable analysee: {var_name}")
                print("Toutes les valeurs sont manquantes, analyse ignoree.")
                return
            y = fill_nan_linear(t, y_raw)
            if len(y) < 2:
                print(f"variable analysee: {var_name}")
                print("Serie trop courte pour l'analyse.")
                return

            print(f"variable analysee: {var_name}")
            print("Periode:", dates[0].date(), "->", dates[-1].date())
            print("N =", len(y), "| manquants (brut) =", missing)
            print("mean =", round(float(np.mean(y)), 3),
                  "| std =", round(float(np.std(y, ddof=1)), 3))
            sig = signal_from_samples(t, y, fs=fs)

            # --------------------------
            # Analyse temporelle
            # --------------------------
            sig.plot(0, 365 * 5, filename="signal_5ans.png")
            sig.plot(0, 365, filename="signal_1an.png")

            # --------------------------
            # Spectre
            # --------------------------
            sig.spectrum(end_freq=0.02, acquisition_duration=365 * 20, unilateral=True, filename="spectrum_20ans.png")

            # ==================================================
            # PARTIE CYCLES
            # ==================================================
            print("===== ANALYSE DES CYCLES =====")

            # 1) Cycle annuel via FFT
            n = len(y)
            Y = np.fft.fft(y)
            freqs = np.fft.fftfreq(n, d=1.0)
            Y_positive = np.abs(Y[:n//2])
            freqs_positive = freqs[:n//2]
            Y_positive[0] = 0  # ignorer la frequence 0
            freq_annuelle = None
            periode_annuelle = None
            if np.all(Y_positive == 0):
                print("Cycle annuel FFT : spectre nul, aucun cycle detecte.")
            else:
                idx_peak = np.argmax(Y_positive)
                freq_annuelle = freqs_positive[idx_peak]
                if freq_annuelle == 0:
                    print("Cycle annuel FFT : frequence nulle, periode indeterminee.")
                else:
                    periode_annuelle = 1 / freq_annuelle
                    print(f"Cycle annuel detecte via FFT : {periode_annuelle:.1f} jours ~ {periode_annuelle/365:.2f} an(s)")

            # 2) Cycles synoptiques (<1 an) via autocorrelation
            ac_syno = sig.autocorrelation(0, 365)
            t_lag, ac_vals = ac_syno.samples(0, 365)
            peaks, _ = find_peaks(ac_vals, height=0)
            synoptiques = t_lag[peaks]
            syno_mask = synoptiques > 1
            synoptiques = synoptiques[syno_mask]
            peaks = peaks[syno_mask]

            if synoptiques.size == 0:
                print("Cycles synoptiques : aucun pic detecte.")
            else:
                T_syno_min = synoptiques.min()
                T_syno_max = synoptiques.max()
                print("Cycles synoptiques :")
                print(f"Periode minimale = {T_syno_min:.1f} jours")
                print(f"Periode maximale = {T_syno_max:.1f} jours")

            plt.figure(figsize=(10,4))
            plt.plot(t_lag, ac_vals, label="Autocorrelation")
            plt.plot(synoptiques, ac_vals[peaks], "ro", label="Cycles synoptiques")
            plt.xlabel("Duree du cycle (jours)")
            plt.ylabel("Autocorrelation")
            plt.title("Cycles synoptiques detectes via autocorrelation")
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            ax = plt.gca()
            ax.xaxis.set_major_locator(ticker.MultipleLocator(50))
            ax.xaxis.set_minor_locator(ticker.MultipleLocator(10))
            ax.tick_params(which='both', width=1)
            ax.tick_params(which='major', length=7)
            ax.tick_params(which='minor', length=4, color='gray')
            plt.savefig(os.path.join(OUTPUT_DIR, "cycles_synoptiques.png"), dpi=300)

            # ==================================================
            # 3) Cycles pluriannuels (>1 an) via autocorrelation sur toute la serie
            # ==================================================

            sig_long = signal_from_samples(t, y, fs=fs)

            ac_long = sig_long.autocorrelation(0, t[-1])
            t_lag_long, ac_vals_long = ac_long.samples(0, t[-1])

            peaks_long, _ = find_peaks(ac_vals_long, height=0, distance=365)
            pluriannuels = t_lag_long[peaks_long]
            pluri_mask = pluriannuels > 365
            pluriannuels = pluriannuels[pluri_mask]
            peaks_long = peaks_long[pluri_mask]

            if pluriannuels.size == 0:
                print("Cycles pluriannuels : aucun pic detecte.")
            else:
                T_pluri_min = pluriannuels.min()
                T_pluri_max = pluriannuels.max()
                print("Cycles pluriannuels :")
                print(f"Periode minimale = {T_pluri_min/365:.2f} ans")
                print(f"Periode maximale = {T_pluri_max/365:.2f} ans")

            # Affichage
            plt.figure(figsize=(12, 4))
            plt.plot(t_lag_long, ac_vals_long, label="Autocorrelation")
            plt.plot(pluriannuels, ac_vals_long[peaks_long], "ro", label="Cycles pluriannuels")
            plt.xlabel("Duree du cycle (jours)")
            plt.ylabel("Autocorrelation")
            plt.title("Cycles pluriannuels detectes via autocorrelation sur toute la serie")
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "cycles_pluriannuels_long.png"), dpi=300)
            plt.close()

            # ==================================================
            # PARTIE ESTIMATION DU BRUIT
            # ==================================================
            mu = np.mean(y)
            amp_guess = 0.5 * (np.max(y) - np.min(y))
            A = amp_guess if amp_guess > 0 else np.std(y)
            if not np.isfinite(A) or A <= 0:
                print("Modele sinusoidal : amplitude nulle ou invalide, modele ignore.")
                return
            phases = np.linspace(0, 2*np.pi, 100)
            errors = []
            period_days = 365.0
            if periode_annuelle is not None and np.isfinite(periode_annuelle) and periode_annuelle > 0:
                period_days = periode_annuelle
            for phi in phases:
                model_test = mu + A * np.sin(2 * np.pi * t / period_days + phi)
                errors.append(np.sum((y - model_test)**2))
            phi_opt = phases[np.argmin(errors)]
            model = mu + A * np.sin(2 * np.pi * t / period_days + phi_opt)

            plt.figure(figsize=(10, 4))
            plt.plot(t[:1825], y[:1825], label="Signal reel", alpha=0.7)
            plt.plot(t[:1825], model[:1825], label="Modele sinusoidal", linewidth=2)
            plt.xlabel("Temps (jours)")
            plt.ylabel("Amplitude")
            plt.title("Signal reel vs modele sinusoidal")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "modele_vs_signal.png"), dpi=300, bbox_inches='tight')
            print(f"Sauvegarde : {OUTPUT_DIR}/modele_vs_signal.png")

            residual = y - model
            noise_std = np.std(residual)
            print("Amplitude A =", round(A, 2))
            print("Moyenne mu =", round(mu, 2))
            print("Ecart-type du bruit =", round(noise_std, 2))

            plt.figure(figsize=(10, 4))
            plt.plot(t[:730], residual[:730])
            plt.xlabel("Temps (jours)")
            plt.ylabel("Residuel")
            plt.title("Bruit residuel sur 2 ans")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "bruit.png"), dpi=300, bbox_inches='tight')
            print(f"Sauvegarde : {OUTPUT_DIR}/bruit.png")

            var_signal = np.var(y)
            var_residual = np.var(residual)
            noise_ratio = (var_residual / var_signal) * 100
            print(f"Proportion de bruit : {round(noise_ratio, 1)} %")


def process_all_variables(csv_path, fs=1.0):
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, [])

    if not header or "time" not in header:
        raise ValueError("Colonne 'time' absente dans le CSV.")

    vars_to_process = [h for h in header if h != "time"]

    for var_name in vars_to_process:
        try:
            analyze_variable(csv_path, var_name, fs=fs)
        except Exception as exc:
            output_dir = os.path.join("output", var_name)
            os.makedirs(output_dir, exist_ok=True)
            log_path = os.path.join(output_dir, "terminal_output.txt")
            with open(log_path, "a", encoding="utf-8") as log_file:
                print(f"Erreur pour {var_name}: {exc}", file=log_file)


def main():
    CSV_PATH = "strasbourg_entzheim.csv"
    FS = 1.0
    process_all_variables(CSV_PATH, fs=FS)

if __name__ == "__main__":
    main()
