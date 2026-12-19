#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pemodelan dan Peramalan Deret Waktu Alamat IP Sumber Serangan Siber
SANS ISC Tiga Tahun (Des 2023 - Nov 2026) Menggunakan Model AR(1)+c,
ARIMA, SARIMA, dan Exponential Smoothing.

Lampiran Project UAS - Probabilitas dan Statistika (Kelas B)
Program Studi S2 Teknik Informatika, Fakultas Teknik, Universitas Negeri Surabaya
Dosen Pengampu : Dr. Wiyli Yustanti, S.Si., M.Kom
Penulis        : Ilmi Akbar Dien Yahya (26051905002) & Oky Dwi Prasetyo (26051905034)
Surel          : 26051905002@mhs.unesa.ac.id; 26051905034@mhs.unesa.ac.id

Cara menjalankan:
    python analisis_deret_waktu_sans_isc_3y.py

Input wajib di folder yang sama:
    sans_isc_daily_attacks_3y.csv  (1.096 baris, 1 Des 2023 - 30 Nov 2026)

Output:
    - fig1_alur_prosedur.png               (PNG 300 dpi - Gambar 1)
    - fig2_deret_waktu_3tahun.png          (PNG 300 dpi - Gambar 2)
    - fig3_acf_pacf_mingguan.png           (PNG 300 dpi - Gambar 3)
    - fig4_perbandingan_model_mape.png     (PNG 300 dpi - Gambar 4)
    - fig5_diagnostik_residual_ar1.png     (PNG 300 dpi - Gambar 5)
    - fig6_peramalan_ar1_mingguan.png      (PNG 300 dpi - Gambar 6)
    - hasil_analisis_sans_isc_3y.json      (ringkasan seluruh metrik terverifikasi)
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import seaborn as sns
import sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error
import statsmodels
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# KONFIGURASI GLOBAL & PALET WARNA AKADEMIK
# ---------------------------------------------------------------------------
DATA_PATH = Path("sans_isc_daily_attacks_3y.csv")
OUT_DIR = Path(".")
DPI = 300
ALPHA = 0.05

NAVY = "#1B365D"
TEAL = "#2C6E7A"
CORAL = "#C04848"
AMBER = "#C97A10"
SLATE = "#5B6770"
LIGHT_GRID = "#E5E7EB"
SOFT_BG = "#F4F6F9"
GREEN = "#2E7D5B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#9CA3AF",
    "axes.linewidth": 0.6,
    "grid.color": LIGHT_GRID,
    "grid.linewidth": 0.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def compute_metrics(y_true, y_pred):
    """Hitung MAE, RMSE, dan MAPE (%) pada skala asli."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
    return mae, rmse, mape


def stationarity_row(series, label, level_name):
    """Uji stasioneritas ADF dan KPSS (konstanta)."""
    s = series.dropna()
    adf_stat, adf_p, adf_lags, adf_nobs, _, _ = adfuller(s, regression="c", autolag="AIC")
    kp_stat, kp_p, kp_lags, _ = kpss(s, regression="c", nlags="auto")
    if adf_p < ALPHA and kp_p >= ALPHA:
        status = "Stasioner"
    elif adf_p >= ALPHA and kp_p < ALPHA:
        status = "Tidak stasioner"
    elif adf_p < ALPHA and kp_p < ALPHA:
        status = "Tidak stasioner (KPSS)"
    else:
        status = "Ambigu"
    return {
        "series": label,
        "level": level_name,
        "n": int(len(s)),
        "adf_stat": float(adf_stat),
        "adf_p": float(adf_p),
        "adf_lags": int(adf_lags),
        "kpss_stat": float(kp_stat),
        "kpss_p": float(kp_p),
        "kpss_lags": int(kp_lags),
        "status": status,
    }


def make_fig1_flowchart(out_path):
    """Gambar 1: Alur prosedur analisis data (lebar kolom 6,85 cm = 2,70 inci)."""
    fig, ax = plt.subplots(figsize=(2.70, 4.35), dpi=DPI)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 16)
    ax.axis("off")

    steps = [
        ("1. Akuisisi Data (REST API SANS ISC)", "1.096 hari (1 Des 2023 - 30 Nov 2026)", NAVY, "white"),
        ("2. Audit Kualitas & Prapemrosesan", "0 missing, 0 duplikat, frekuensi 'D'", "#274C77", "white"),
        ("3. EDA & Uji Musiman Hari", "Statistik deskriptif, anomali, KW & ANOVA", TEAL, "white"),
        ("4. Split Kronologis 80:20", "Harian (876/220) & Mingguan (124/32)", TEAL, "white"),
        ("5. Transformasi Log & Uji Stasioner", "ADF, KPSS (Level & d=1), ACF & PACF", "#3A6B7C", "white"),
        ("6. Estimasi Kandidat Model", "AR/ARMA/ARIMA/SARIMA, ETS, Naive", NAVY, "white"),
        ("7. Diagnostik Residual", "Ljung-Box, JB/Shapiro, ARCH-LM", "#274C77", "white"),
        ("8. Evaluasi & Pemilihan Model", "AIC, BIC, MAE, RMSE, MAPE, PI 95%", GREEN, "white"),
    ]

    n = len(steps)
    box_w = 8.8
    box_h = 1.42
    x0 = (10 - box_w) / 2
    y_positions = np.linspace(14.3, 0.4, n)

    for i, ((title, sub, fc, tc), y) in enumerate(zip(steps, y_positions)):
        box = FancyBboxPatch(
            (x0, y), box_w, box_h,
            boxstyle="round,pad=0.06,rounding_size=0.22",
            linewidth=0.6, edgecolor=fc, facecolor=fc
        )
        ax.add_patch(box)
        ax.text(5.0, y + 0.90, title, ha="center", va="center",
                fontsize=6.3, fontweight="bold", color=tc)
        ax.text(5.0, y + 0.40, sub, ha="center", va="center",
                fontsize=5.5, color="#E6EEF5")
        if i < n - 1:
            y_next_top = y_positions[i + 1] + box_h + 0.06
            ax.annotate(
                "", xy=(5.0, y_next_top + 0.01), xytext=(5.0, y - 0.06),
                arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.26",
                                lw=0.9, color=SLATE, shrinkA=0, shrinkB=0)
            )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def make_fig2_timeseries(df, split_date, out_path):
    """Gambar 2: Deret waktu harian 3 tahun (3 panel vertikal, 14 cm = 5,51 inci)."""
    fig, axes = plt.subplots(3, 1, figsize=(5.51, 4.30), dpi=DPI, sharex=True)

    # Panel A: sources
    ax = axes[0]
    ax.plot(df.index, df["sources"] / 1e3, color=NAVY, lw=0.72, label="Harian")
    ax.plot(df.index, df["sources"].rolling(30, center=True).mean() / 1e3,
            color=CORAL, lw=1.05, label="Rata-rata bergerak 30 hari")
    ax.axhline(300, color=AMBER, ls="--", lw=0.65, alpha=0.85, label="Ambang lonjakan (300 rb)")
    ax.axvspan(pd.Timestamp("2024-08-01"), pd.Timestamp("2024-10-31"),
               color=AMBER, alpha=0.12, lw=0)
    ax.axvspan(pd.Timestamp("2025-08-01"), pd.Timestamp("2025-08-31"),
               color=AMBER, alpha=0.16, lw=0)
    ax.axvline(split_date, color=GREEN, ls=":", lw=0.95, label="Batas 80:20 (25 Apr 2026)")
    ax.annotate("Puncak: 1.659 rb\n(20 Agu 2025)",
                xy=(pd.Timestamp("2025-08-20"), 1659.4),
                xytext=(pd.Timestamp("2025-10-01"), 1320),
                fontsize=5.5, color=CORAL,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.65))
    ax.set_ylabel("IP Sumber (ribu)")
    ax.set_title("(a) Jumlah Alamat IP Sumber Serangan Harian (sources)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.88, fontsize=5.6)

    # Panel B: records
    ax = axes[1]
    ax.plot(df.index, df["records"] / 1e6, color=TEAL, lw=0.72, label="Harian")
    ax.plot(df.index, df["records"].rolling(30, center=True).mean() / 1e6,
            color=NAVY, lw=1.0, label="MA-30 hari")
    ax.axvline(split_date, color=GREEN, ls=":", lw=0.95)
    ax.annotate("Minimum: 0,91 jt\n(25 Agu 2025)",
                xy=(pd.Timestamp("2025-08-25"), 0.912),
                xytext=(pd.Timestamp("2024-11-15"), 2.0),
                fontsize=5.6, color=CORAL,
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.65))
    ax.set_ylabel("Laporan (juta)")
    ax.set_title("(b) Total Laporan Paket Anomali Harian (records)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.88, fontsize=5.6)

    # Panel C: targets
    ax = axes[2]
    ax.plot(df.index, df["targets"] / 1e3, color="#5C6B8A", lw=0.72, label="Harian")
    ax.plot(df.index, df["targets"].rolling(30, center=True).mean() / 1e3,
            color=AMBER, lw=1.0, label="MA-30 hari")
    ax.axvline(split_date, color=GREEN, ls=":", lw=0.95)
    ax.axvline(pd.Timestamp("2025-06-01"), color=CORAL, ls="--", lw=0.70, alpha=0.85,
               label="Pergeseran level (Jun 2025)")
    ax.set_ylabel("IP Sasaran (ribu)")
    ax.set_title("(c) Jumlah Alamat IP Sasaran Harian (targets)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.88, fontsize=5.6)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    fig.tight_layout(h_pad=0.75)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_fig3_acf_pacf(w_df, w_split, out_path):
    """Gambar 3: Agregasi mingguan log(sources) + ACF/PACF level (14 cm = 5,51 inci)."""
    w_tr_raw = w_df["sources"].iloc[:w_split]
    w_tr_log = np.log(w_tr_raw)
    nlags = 16
    acf_vals = acf(w_tr_log, nlags=nlags)
    pacf_vals = pacf(w_tr_log, nlags=nlags, method="ywm")
    ci_bound = 1.96 / np.sqrt(len(w_tr_log))

    fig = plt.figure(figsize=(5.51, 3.70), dpi=DPI)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.50, wspace=0.34)

    # Top spanning: Weekly series (raw & log twin axis)
    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(w_df.index, w_df["sources"] / 1e3, color=SLATE, lw=0.75, alpha=0.55,
             label="Skala asli (ribu IP/hari)")
    ax0.set_ylabel("Asli (ribu IP/hari)", color=SLATE)
    ax0.tick_params(axis="y", labelcolor=SLATE)
    ax0.axvline(w_df.index[w_split], color=GREEN, ls=":", lw=1.0,
                label="Batas latih/uji (26 Apr 2026)")
    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    ax0_r.spines["right"].set_color(NAVY)
    ax0_r.spines["right"].set_linewidth(0.6)
    ax0_r.plot(w_df.index, np.log(w_df["sources"]), color=NAVY, lw=1.05,
               label="Transformasi ln(sources)")
    ax0_r.set_ylabel("ln(sources)", color=NAVY)
    ax0_r.tick_params(axis="y", labelcolor=NAVY)
    ax0.set_title("(a) Deret Mingguan Penuh (n = 156 minggu): Skala Asli vs. Transformasi Logaritma")
    ax0.grid(True, axis="y")
    ax0.xaxis.set_major_locator(mdates.MonthLocator(interval=5))
    ax0.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, loc="upper left", ncol=3, frameon=True,
               facecolor="white", edgecolor="none", framealpha=0.9, fontsize=5.6)

    # Bottom left: ACF
    lags = np.arange(1, nlags + 1)
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.axhline(0, color="#6B7280", lw=0.6)
    ax1.axhspan(-ci_bound, ci_bound, color=TEAL, alpha=0.12, lw=0, label=f"Pita ±95% (±{ci_bound:.2f})")
    markerline, stemlines, _ = ax1.stem(lags, acf_vals[1:], basefmt=" ")
    plt.setp(stemlines, color=NAVY, lw=1.0)
    plt.setp(markerline, color=NAVY, markersize=3.2)
    ax1.set_xticks(range(0, nlags + 1, 2))
    ax1.set_ylim(-0.35, 0.90)
    ax1.set_xlabel("Lag (minggu)")
    ax1.set_ylabel("Autokorelasi")
    ax1.set_title("(b) ACF Level ln(sources) (n = 124)", fontsize=7.2)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", fontsize=5.5, frameon=False)

    # Bottom right: PACF
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.axhline(0, color="#6B7280", lw=0.6)
    ax2.axhspan(-ci_bound, ci_bound, color=TEAL, alpha=0.12, lw=0, label=f"Pita ±95% (±{ci_bound:.2f})")
    markerline, stemlines, _ = ax2.stem(lags, pacf_vals[1:], basefmt=" ")
    plt.setp(stemlines, color=CORAL, lw=1.0)
    plt.setp(markerline, color=CORAL, markersize=3.2)
    ax2.annotate(f"Lag 1 = {pacf_vals[1]:.3f}\n(cut-off -> AR(1))".replace(".", ","),
                 xy=(1, pacf_vals[1]), xytext=(3.8, 0.62),
                 fontsize=5.6, color=CORAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.65))
    ax2.set_xticks(range(0, nlags + 1, 2))
    ax2.set_ylim(-0.35, 0.90)
    ax2.set_xlabel("Lag (minggu)")
    ax2.set_ylabel("Autokorelasi Parsial")
    ax2.set_title("(c) PACF Level ln(sources) (n = 124)", fontsize=7.2)
    ax2.grid(True, axis="y")

    fig.subplots_adjust(left=0.09, right=0.91, top=0.92, bottom=0.11)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_fig4_diagnostics(resid, out_path):
    """Gambar 4: Diagnostik residual AR(1)+c (2x2 grid, 14 cm = 5,51 inci)."""
    z = (resid - resid.mean()) / resid.std(ddof=1)
    outliers = z[z.abs() > 2.5]
    nlags = 16
    acf_r = acf(resid, nlags=nlags)
    ci_b = 1.96 / np.sqrt(len(resid))

    fig, axes = plt.subplots(2, 2, figsize=(5.51, 3.95), dpi=DPI)

    # (a) Standardized residuals over time
    ax = axes[0, 0]
    ax.plot(resid.index, z, color=NAVY, lw=0.75)
    ax.axhline(0, color="#6B7280", lw=0.6)
    ax.axhline(2.5, color=CORAL, ls="--", lw=0.65, alpha=0.8)
    ax.axhline(-2.5, color=CORAL, ls="--", lw=0.65, alpha=0.8)
    ax.scatter(outliers.index, outliers.values, color=CORAL, s=16, zorder=5,
               label=f"Pencilan |z| > 2,5 (n={len(outliers)})")
    ax.set_title("(a) Residual Terstandar vs. Waktu", fontsize=7.2)
    ax.set_ylabel("Residual z")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=5.5, frameon=False)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right")

    # (b) Residual ACF
    ax = axes[0, 1]
    lags = np.arange(1, nlags + 1)
    ax.axhline(0, color="#6B7280", lw=0.6)
    ax.axhspan(-ci_b, ci_b, color=TEAL, alpha=0.14, lw=0, label=f"±95% (±{ci_b:.2f})")
    ml, sl, _ = ax.stem(lags, acf_r[1:], basefmt=" ")
    plt.setp(sl, color=TEAL, lw=1.0)
    plt.setp(ml, color=TEAL, markersize=3.2)
    ax.set_ylim(-0.35, 0.35)
    ax.set_xticks(range(0, nlags + 1, 4))
    ax.set_xlabel("Lag (minggu)")
    ax.set_ylabel("ACF Residual")
    ax.set_title("(b) ACF Residual (LB df=m-1: p = 0,083-0,785)", fontsize=6.9)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=5.5, frameon=False)

    # (c) Histogram vs Normal curve
    ax = axes[1, 0]
    ax.hist(resid, bins=26, density=True, color=TEAL, alpha=0.65, edgecolor="white", lw=0.4,
            label="Distribusi residual")
    xs = np.linspace(resid.min(), resid.max(), 200)
    ax.plot(xs, stats.norm.pdf(xs, resid.mean(), resid.std(ddof=1)),
            color=CORAL, lw=1.1, label="Kurva Normal teoritis")
    ax.set_xlabel("Nilai residual (skala log)")
    ax.set_ylabel("Densitas")
    ax.set_title("(c) Histogram Residual (Ekor Berat)", fontsize=7.2)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=5.4, frameon=False)

    # (d) Q-Q plot
    ax = axes[1, 1]
    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
    ax.scatter(osm, osr, s=11, color=NAVY, alpha=0.78, edgecolors="none", label="Kuantil residual")
    x_line = np.array([osm.min(), osm.max()])
    ax.plot(x_line, slope * x_line + intercept, color=CORAL, lw=1.0, ls="--", label="Garis normal")
    ax.set_xlabel("Kuantil Teoritis Normal")
    ax.set_ylabel("Kuantil Residual Terurut")
    ax.set_title("(d) Normal Q-Q Plot Residual", fontsize=7.2)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=5.5, frameon=False)

    fig.tight_layout(h_pad=1.05, w_pad=1.35)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_fig5_forecast(w_df, w_split, fc_multi, ci_multi, fc_1step, hw_fc, snaive_fc, out_path):
    """Gambar 5: Peramalan out-of-sample 32 minggu uji AR(1)+c (14 cm = 5,51 inci)."""
    w_te = w_df["sources"].iloc[w_split:]
    w_hist = w_df["sources"].iloc[w_split - 40:w_split]  # 40 minggu terakhir latih

    fig, axes = plt.subplots(2, 1, figsize=(5.51, 4.10), dpi=DPI,
                             gridspec_kw={"height_ratios": [1.15, 1.0]})

    # Panel A: context (last 40 train weeks + 32 test weeks) + 95% PI
    ax = axes[0]
    ax.plot(w_hist.index, w_hist / 1e3, color=SLATE, lw=0.9, label="Aktual latih (40 mgg terakhir)")
    ax.plot(w_te.index, w_te / 1e3, color=NAVY, lw=1.15, marker="o", markersize=2.2,
            label="Aktual uji (32 mgg)")
    ax.plot(w_te.index, fc_multi / 1e3, color=CORAL, lw=1.25, ls="--",
            label="AR(1)+c multi-step (MAPE 11,51%)")
    ax.fill_between(w_te.index, ci_multi.iloc[:, 0] / 1e3, ci_multi.iloc[:, 1] / 1e3,
                    color=CORAL, alpha=0.14, lw=0, label="Interval prediksi 95% (cakupan 100%)")
    ax.axvline(w_te.index[0], color=GREEN, ls=":", lw=0.95)
    ax.set_ylabel("IP Sumber (ribu/hari)")
    ax.set_title("(a) Proyeksi Multi-Step AR(1)+c dengan Interval Prediksi 95% (Skala Asli)")
    ax.set_ylim(0, 1200)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.9, fontsize=5.5)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    # Panel B: Zoom on 32 test weeks comparing multi-step, 1-step-ahead, HW-DampAdd, Seasonal Naive
    ax = axes[1]
    ax.plot(w_te.index, w_te / 1e3, color=NAVY, lw=1.25, marker="o", markersize=2.6,
            label="Aktual uji")
    ax.plot(w_te.index, fc_1step / 1e3, color=GREEN, lw=1.15,
            label="AR(1)+c 1-step-ahead (MAPE 5,81%)")
    ax.plot(w_te.index, fc_multi / 1e3, color=CORAL, lw=1.15, ls="--",
            label="AR(1)+c multi-step (MAPE 11,51%)")
    ax.plot(w_te.index, hw_fc / 1e3, color=AMBER, lw=0.9, ls="-.",
            label="HW-DampAdd s=4 (MAPE 13,57%)")
    ax.plot(w_te.index, snaive_fc / 1e3, color=SLATE, lw=0.85, ls=":",
            label="Seasonal Naive s=4 (MAPE 14,62%)")
    ax.set_ylabel("IP Sumber (ribu/hari)")
    ax.set_ylim(112, 224)
    ax.set_title("(b) Perbandingan Akurasi pada 32 Minggu Uji (26 Apr - 29 Nov 2026)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.92, fontsize=5.3)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    fig.tight_layout(h_pad=0.9)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_fig6_model_comparison(comp_rows, out_path):
    """Gambar 6: Perbandingan MAPE multi-step model mingguan (14 cm = 5,51 inci)."""
    selected = [
        "AR(1) + c (Terpilih)",
        "ARMA(1,2) + c",
        "SARMA(1,0,0)(1,0,0)52 + c",
        "SARIMA(1,1,1)(1,0,0)4",
        "ARIMA(1,1,1)",
        "AR(2) + c",
        "ARMA(1,1) + c",
        "HW-DampAdd (s=4, log)",
        "Naive (Baseline)",
        "ARIMA(2,1,0)",
        "ARIMA(0,1,1)",
        "Seasonal Naive (s=4)",
        "Holt-Linear (log)",
    ]
    sub = pd.DataFrame(comp_rows)
    sub = sub[sub["label"].isin(selected)].sort_values("mape_ms", ascending=True).reset_index(drop=True)

    colors = []
    for _, r in sub.iterrows():
        if "Terpilih" in r["label"]:
            colors.append(GREEN)
        elif r["all_sig"]:
            colors.append(TEAL)
        elif r["lb_pass"]:
            colors.append("#7FA0B8")
        else:
            colors.append("#B0B7BF")

    fig, ax = plt.subplots(figsize=(5.51, 3.55), dpi=DPI)
    y = np.arange(len(sub))
    bars = ax.barh(y, sub["mape_ms"], color=colors, height=0.68, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"], fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlabel("MAPE Out-of-Sample Multi-Step (%) — Lebih Kecil Lebih Baik")
    ax.set_title("Perbandingan Akurasi Model Mingguan Penuh ln(sources) (32 Minggu Uji)")
    ax.set_xlim(0, 19.6)
    ax.grid(True, axis="x")

    for bar, (_, r) in zip(bars, sub.iterrows()):
        tag = f"{r['mape_ms']:.2f}%"
        if pd.notna(r["bic"]) and r["family"] == "SARIMAX":
            tag += f"  (BIC {r['bic']:.1f})"
        ax.text(bar.get_width() + 0.18, bar.get_y() + bar.get_height() / 2,
                tag, va="center", ha="left", fontsize=5.6,
                fontweight="bold" if "Terpilih" in r["label"] else "normal",
                color=GREEN if "Terpilih" in r["label"] else "#374151")

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=GREEN, label="Terpilih: AR(1)+c (BIC min, semua param p<0,001, LB lolos)"),
        Patch(facecolor=TEAL, label="Semua parameter p<0,05 & Ljung-Box lolos"),
        Patch(facecolor="#7FA0B8", label="Ljung-Box lolos (ada param p≥0,05)"),
        Patch(facecolor="#B0B7BF", label="Baseline pembanding / ETS"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.45, -0.17),
              ncol=2, frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=5.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main():
    print("=" * 72)
    print("ANALISIS DERET WAKTU SANS ISC 3 TAHUN (AR(1)+c FINAL)")
    print("=" * 72)
    versions = {
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "seaborn": sns.__version__,
    }
    print("Versi perangkat lunak:", versions)

    # 1. Baca dan validasi data harian
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.drop_duplicates(subset=["date"]).sort_values("date").set_index("date").asfreq("D")
    n_missing = int(df.isna().sum().sum())
    assert n_missing == 0, f"Ditemukan {n_missing} nilai hilang!"

    print(f"Observasi harian: {len(df)} ({df.index.min().date()} s.d. {df.index.max().date()})")
    print(f"Missing: {n_missing} | Nol: {int((df == 0).sum().sum())} | Negatif: {int((df < 0).sum().sum())}")

    # 2. Statistik deskriptif harian
    desc = {}
    for col in ["sources", "records", "targets"]:
        s = df[col]
        desc[col] = {
            "count": int(s.count()),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)),
            "min": float(s.min()),
            "q1": float(s.quantile(0.25)),
            "median": float(s.median()),
            "q3": float(s.quantile(0.75)),
            "max": float(s.max()),
            "skew": float(s.skew()),
            "kurt": float(s.kurt()),
        }

    # Anomali & ringkasan tahunan
    surge_days = df[df["sources"] > 300_000]
    low_days = df[df["records"] < 5_000_000]
    yearly = {}
    for yr, grp in df.groupby(df.index.year):
        yearly[int(yr)] = {
            "n_days": int(len(grp)),
            "sources_mean": float(grp["sources"].mean()),
            "sources_median": float(grp["sources"].median()),
            "sources_std": float(grp["sources"].std(ddof=1)),
            "sources_min": int(grp["sources"].min()),
            "sources_max": int(grp["sources"].max()),
            "records_mean": float(grp["records"].mean()),
            "targets_mean": float(grp["targets"].mean()),
        }

    # 3. Uji musiman hari-dalam-seminggu
    dow_tests = []
    for label, s in [("sources (asli)", df["sources"]),
                     ("sources (log)", np.log(df["sources"])),
                     ("records (asli)", df["records"])]:
        groups = [s[s.index.dayofweek == d].values for d in range(7)]
        kw_h, kw_p = stats.kruskal(*groups)
        f_stat, f_p = stats.f_oneway(*groups)
        dow_tests.append({
            "series": label, "kw_h": float(kw_h), "kw_p": float(kw_p),
            "anova_f": float(f_stat), "anova_p": float(f_p),
        })

    # 4. Split harian 80:20 & agregasi mingguan penuh (W-SUN, 7 hari penuh)
    d_split = int(len(df) * 0.80)  # 876 latih / 220 uji
    d_split_date = df.index[d_split]

    w_cnt = df["sources"].resample("W-SUN").count()
    w_df = df[["records", "targets", "sources"]].resample("W-SUN").mean()[w_cnt == 7]
    w_split = int(len(w_df) * 0.80)  # 124 latih / 32 uji
    w_tr_raw = w_df["sources"].iloc[:w_split]
    w_te_raw = w_df["sources"].iloc[w_split:]
    w_tr_log = np.log(w_tr_raw)
    w_full_log = np.log(w_df["sources"])

    # 5. Uji stasioneritas ADF & KPSS
    stationarity = [
        stationarity_row(df["sources"].iloc[:d_split], "sources harian", "Level"),
        stationarity_row(df["sources"].iloc[:d_split].diff(), "sources harian", "d = 1"),
        stationarity_row(np.log(df["sources"].iloc[:d_split]), "ln(sources) harian", "Level"),
        stationarity_row(np.log(df["sources"].iloc[:d_split]).diff(), "ln(sources) harian", "d = 1"),
        stationarity_row(df["targets"].iloc[:d_split], "targets harian", "Level"),
        stationarity_row(df["targets"].iloc[:d_split].diff(), "targets harian", "d = 1"),
        stationarity_row(w_tr_raw, "sources mingguan", "Level"),
        stationarity_row(w_tr_raw.diff(), "sources mingguan", "d = 1"),
        stationarity_row(w_tr_log, "ln(sources) mingguan", "Level"),
        stationarity_row(w_tr_log.diff(), "ln(sources) mingguan", "d = 1"),
    ]

    # 6. Estimasi kandidat model mingguan penuh ln(sources)
    w_specs = [
        ("AR(1) + c (Terpilih)", (1, 0, 0), (0, 0, 0, 0), "c"),
        ("AR(2) + c", (2, 0, 0), (0, 0, 0, 0), "c"),
        ("ARMA(1,1) + c", (1, 0, 1), (0, 0, 0, 0), "c"),
        ("ARMA(2,1) + c", (2, 0, 1), (0, 0, 0, 0), "c"),
        ("ARMA(1,2) + c", (1, 0, 2), (0, 0, 0, 0), "c"),
        ("ARMA(2,2) + c", (2, 0, 2), (0, 0, 0, 0), "c"),
        ("SARMA(1,0,0)(1,0,0)52 + c", (1, 0, 0), (1, 0, 0, 52), "c"),
        ("ARIMA(1,1,1)", (1, 1, 1), (0, 0, 0, 0), "n"),
        ("ARIMA(2,1,0)", (2, 1, 0), (0, 0, 0, 0), "n"),
        ("ARIMA(0,1,1)", (0, 1, 1), (0, 0, 0, 0), "n"),
        ("ARIMA(1,1,0)", (1, 1, 0), (0, 0, 0, 0), "n"),
        ("SARIMA(1,1,1)(1,0,0)4", (1, 1, 1), (1, 0, 0, 4), "n"),
        ("SARIMA(1,0,0)(0,1,1)4", (1, 0, 0), (0, 1, 1, 4), "n"),
    ]

    weekly_models = []
    best_model = None
    for label, o, so, trd in w_specs:
        m = SARIMAX(w_tr_log, order=o, seasonal_order=so, trend=trd,
                    enforce_stationarity=True, enforce_invertibility=True).fit(disp=False)
        fc_ms = np.exp(m.forecast(len(w_te_raw)))
        m_full = m.apply(w_full_log)
        fc_1s = np.exp(m_full.fittedvalues.iloc[w_split:])
        mae_ms, rmse_ms, mape_ms = compute_metrics(w_te_raw, fc_ms)
        mae_1s, rmse_1s, mape_1s = compute_metrics(w_te_raw, fc_1s)
        burn = o[1] + so[1] * so[3]
        mdf = o[0] + o[2] + so[0] + so[2]
        resid_lb = m.resid.iloc[burn:]
        lb = acorr_ljungbox(resid_lb, lags=[8, 12, 16], model_df=mdf, return_df=True)
        _, arch_p, _, _ = het_arch(resid_lb, nlags=4)
        pmax = float(m.pvalues.drop("sigma2", errors="ignore").max())
        lb_pass = bool((lb["lb_pvalue"] > ALPHA).all())
        weekly_models.append({
            "label": label, "family": "SARIMAX", "aic": float(m.aic), "bic": float(m.bic),
            "mae_ms": mae_ms, "rmse_ms": rmse_ms, "mape_ms": mape_ms,
            "mae_1s": mae_1s, "rmse_1s": rmse_1s, "mape_1s": mape_1s,
            "lb8_p": float(lb.loc[8, "lb_pvalue"]),
            "lb12_p": float(lb.loc[12, "lb_pvalue"]),
            "lb16_p": float(lb.loc[16, "lb_pvalue"]),
            "arch_p": float(arch_p), "max_p": pmax,
            "lb_pass": lb_pass, "all_sig": bool(lb_pass and pmax < ALPHA),
        })
        if label.startswith("AR(1) + c"):
            best_model = m

    # Exponential Smoothing pembanding pada mingguan log(sources)
    hw_damp_fc_saved = None
    for label, kw in [
        ("SES (log)", dict(trend=None, seasonal=None)),
        ("Holt-Linear (log)", dict(trend="add", seasonal=None)),
        ("Holt-Damped (log)", dict(trend="add", damped_trend=True, seasonal=None)),
        ("HW-Add (s=4, log)", dict(trend="add", seasonal="add", seasonal_periods=4)),
        ("HW-DampAdd (s=4, log)", dict(trend="add", damped_trend=True, seasonal="add", seasonal_periods=4)),
    ]:
        m_ets = ExponentialSmoothing(w_tr_log, **kw).fit(optimized=True)
        fc_ets = np.exp(m_ets.forecast(len(w_te_raw)))
        if label == "HW-DampAdd (s=4, log)":
            hw_damp_fc_saved = fc_ets
        mae_ms, rmse_ms, mape_ms = compute_metrics(w_te_raw, fc_ets)
        lb = acorr_ljungbox(m_ets.resid.dropna(), lags=[8, 12, 16], return_df=True)
        lb_pass = bool((lb["lb_pvalue"] > ALPHA).all())
        weekly_models.append({
            "label": label, "family": "ETS", "aic": float(m_ets.aic), "bic": float(m_ets.bic),
            "mae_ms": mae_ms, "rmse_ms": rmse_ms, "mape_ms": mape_ms,
            "mae_1s": np.nan, "rmse_1s": np.nan, "mape_1s": np.nan,
            "lb8_p": float(lb.loc[8, "lb_pvalue"]),
            "lb12_p": float(lb.loc[12, "lb_pvalue"]),
            "lb16_p": float(lb.loc[16, "lb_pvalue"]),
            "arch_p": np.nan, "max_p": np.nan,
            "lb_pass": lb_pass, "all_sig": False,
        })

    # Naive & Seasonal Naive baselines
    naive_fc = np.repeat(w_tr_raw.iloc[-1], len(w_te_raw))
    mae_n, rmse_n, mape_n = compute_metrics(w_te_raw, naive_fc)
    weekly_models.append({
        "label": "Naive (Baseline)", "family": "Baseline", "aic": np.nan, "bic": np.nan,
        "mae_ms": mae_n, "rmse_ms": rmse_n, "mape_ms": mape_n,
        "mae_1s": np.nan, "rmse_1s": np.nan, "mape_1s": np.nan,
        "lb8_p": np.nan, "lb12_p": np.nan, "lb16_p": np.nan,
        "arch_p": np.nan, "max_p": np.nan, "lb_pass": False, "all_sig": False,
    })
    snaive_fc = np.tile(w_tr_raw.iloc[-4:].values, int(np.ceil(len(w_te_raw) / 4)))[:len(w_te_raw)]
    mae_s, rmse_s, mape_s = compute_metrics(w_te_raw, snaive_fc)
    weekly_models.append({
        "label": "Seasonal Naive (s=4)", "family": "Baseline", "aic": np.nan, "bic": np.nan,
        "mae_ms": mae_s, "rmse_ms": rmse_s, "mape_ms": mape_s,
        "mae_1s": np.nan, "rmse_1s": np.nan, "mape_1s": np.nan,
        "lb8_p": np.nan, "lb12_p": np.nan, "lb16_p": np.nan,
        "arch_p": np.nan, "max_p": np.nan, "lb_pass": False, "all_sig": False,
    })

    # 7. Diagnostik detail model terpilih AR(1)+c (koreksi df = m - p - q, model_df = 1)
    resid_all = best_model.resid
    lb_all = acorr_ljungbox(resid_all, lags=[4, 8, 12, 16, 20], model_df=1, return_df=True)
    jb_stat, jb_p = stats.jarque_bera(resid_all)
    sw_stat, sw_p = stats.shapiro(resid_all)
    arch_stat, arch_p, _, _ = het_arch(resid_all, nlags=4)
    arch10_stat, arch10_p, _, _ = het_arch(resid_all, nlags=10)

    # Transformasi balik logaritma: median bersyarat exp(z_hat) vs mean bias-corrected
    fc_obj = best_model.get_forecast(len(w_te_raw))
    fc_multi = np.exp(fc_obj.predicted_mean)
    fc_multi_mean_bc = np.exp(fc_obj.predicted_mean + 0.5 * fc_obj.var_pred_mean)
    _, _, mape_ms_mean_bc = compute_metrics(w_te_raw, fc_multi_mean_bc)
    ci_multi = np.exp(fc_obj.conf_int(alpha=ALPHA))
    cov_ms = float(((w_te_raw >= ci_multi.iloc[:, 0]) & (w_te_raw <= ci_multi.iloc[:, 1])).mean() * 100.0)

    m_best_full = best_model.apply(w_full_log)
    p1_obj = m_best_full.get_prediction(start=w_split, end=len(w_df) - 1)
    fc_1step = np.exp(p1_obj.predicted_mean)
    ci_1step = np.exp(p1_obj.conf_int(alpha=ALPHA))
    cov_1s = float(((w_te_raw >= ci_1step.iloc[:, 0]) & (w_te_raw <= ci_1step.iloc[:, 1])).mean() * 100.0)

    z_res = (resid_all - resid_all.mean()) / resid_all.std(ddof=1)
    outliers_df = pd.DataFrame({"sources": w_tr_raw, "resid": resid_all, "z": z_res})[z_res.abs() > 2.5]

    # Sensitivitas split 90:10
    w_sp90 = int(len(w_df) * 0.90)
    m_w90 = SARIMAX(w_full_log.iloc[:w_sp90], order=(1, 0, 0), trend="c").fit(disp=False)
    fc_w90 = np.exp(m_w90.forecast(len(w_df) - w_sp90))
    mae_w90, rmse_w90, mape_w90 = compute_metrics(w_df["sources"].iloc[w_sp90:], fc_w90)

    # 8. Pembanding model harian (80:20)
    daily_specs = [
        ("sources (asli)", df["sources"], "AR(1) + c", (1, 0, 0), (0, 0, 0, 0), "c"),
        ("sources (asli)", df["sources"], "ARIMA(1,1,2)", (1, 1, 2), (0, 0, 0, 0), "n"),
        ("sources (asli)", df["sources"], "SARIMA(1,1,1)(1,0,1)7", (1, 1, 1), (1, 0, 1, 7), "n"),
        ("sources (log)", np.log(df["sources"]), "ARMA(2,1) + c", (2, 0, 1), (0, 0, 0, 0), "c"),
        ("sources (log)", np.log(df["sources"]), "ARIMA(1,1,1)", (1, 1, 1), (0, 0, 0, 0), "n"),
        ("targets (asli)", df["targets"], "ARIMA(2,1,1)", (2, 1, 1), (0, 0, 0, 0), "n"),
        ("records (asli)", df["records"], "SARIMA(1,1,1)(1,0,1)7", (1, 1, 1), (1, 0, 1, 7), "n"),
    ]
    daily_models = []
    for sname, s, mname, o, so, trd in daily_specs:
        is_log = "log" in sname
        tr_s = s.iloc[:d_split]
        te_orig = df["sources"].iloc[d_split:] if "sources" in sname else s.iloc[d_split:]
        md = SARIMAX(tr_s, order=o, seasonal_order=so, trend=trd,
                     enforce_stationarity=True, enforce_invertibility=True).fit(disp=False)
        fc_m = np.exp(md.forecast(len(te_orig))) if is_log else md.forecast(len(te_orig))
        fc_1 = np.exp(md.apply(s).fittedvalues.iloc[d_split:]) if is_log else md.apply(s).fittedvalues.iloc[d_split:]
        mae_m, rmse_m, mape_m = compute_metrics(te_orig, fc_m)
        mae_1, rmse_1, mape_1 = compute_metrics(te_orig, fc_1)
        burn = max(o[1] + so[1] * so[3], 1)
        lb = acorr_ljungbox(md.resid.iloc[burn:], lags=[7, 14, 21], return_df=True)
        pmax = float(md.pvalues.drop("sigma2", errors="ignore").max())
        daily_models.append({
            "series": sname, "model": mname, "aic": float(md.aic), "bic": float(md.bic),
            "mae_ms": mae_m, "rmse_ms": rmse_m, "mape_ms": mape_m,
            "mae_1s": mae_1, "rmse_1s": rmse_1, "mape_1s": mape_1,
            "lb7_p": float(lb.loc[7, "lb_pvalue"]),
            "lb14_p": float(lb.loc[14, "lb_pvalue"]),
            "lb21_p": float(lb.loc[21, "lb_pvalue"]),
            "max_p": pmax,
        })

    # Sensitivitas harian 90:10
    d_sp90 = int(len(df) * 0.90)
    m_d90 = SARIMAX(np.log(df["sources"]).iloc[:d_sp90], order=(1, 0, 0), trend="c").fit(disp=False)
    fc_d90_ms = np.exp(m_d90.forecast(len(df) - d_sp90))
    fc_d90_1s = np.exp(m_d90.apply(np.log(df["sources"])).fittedvalues.iloc[d_sp90:])
    _, _, mape_d90_ms = compute_metrics(df["sources"].iloc[d_sp90:], fc_d90_ms)
    _, _, mape_d90_1s = compute_metrics(df["sources"].iloc[d_sp90:], fc_d90_1s)

    # 9. Simpan seluruh grafik 300 dpi
    make_fig1_flowchart(OUT_DIR / "fig1_alur_prosedur.png")
    make_fig2_timeseries(df, d_split_date, OUT_DIR / "fig2_deret_waktu_3tahun.png")
    make_fig3_acf_pacf(w_df, w_split, OUT_DIR / "fig3_acf_pacf_mingguan.png")
    make_fig6_model_comparison(weekly_models, OUT_DIR / "fig4_perbandingan_model_mape.png")
    make_fig4_diagnostics(resid_all, OUT_DIR / "fig5_diagnostik_residual_ar1.png")
    make_fig5_forecast(w_df, w_split, fc_multi, ci_multi, fc_1step,
                       hw_damp_fc_saved, pd.Series(snaive_fc, index=w_te_raw.index),
                       OUT_DIR / "fig6_peramalan_ar1_mingguan.png")

    # 10. Simpan JSON hasil terverifikasi
    summary = {
        "versions": versions,
        "daily_n": int(len(df)),
        "daily_range": [str(df.index.min().date()), str(df.index.max().date())],
        "daily_split": {"train_n": d_split, "test_n": len(df) - d_split,
                        "train_end": str(df.index[d_split - 1].date()),
                        "test_start": str(d_split_date.date())},
        "weekly_n": int(len(w_df)),
        "weekly_range": [str(w_df.index.min().date()), str(w_df.index.max().date())],
        "weekly_split": {
            "train_n": w_split, "test_n": len(w_df) - w_split,
            "train_end": str(w_df.index[w_split - 1].date()),
            "test_start": str(w_df.index[w_split].date()),
            "train_mean": float(w_tr_raw.mean()), "train_sd": float(w_tr_raw.std(ddof=1)),
            "test_mean": float(w_te_raw.mean()), "test_sd": float(w_te_raw.std(ddof=1)),
        },
        "descriptive_daily": desc,
        "yearly_summary": yearly,
        "anomalies": {
            "surge_gt_300k_n": int(len(surge_days)),
            "surge_gt_300k_pct": float(len(surge_days) / len(df) * 100.0),
            "low_records_lt_5m_n": int(len(low_days)),
            "peak_source_date": str(df["sources"].idxmax().date()),
            "peak_source_val": int(df["sources"].max()),
            "min_record_date": str(df["records"].idxmin().date()),
            "min_record_val": int(df["records"].min()),
        },
        "dow_tests": dow_tests,
        "stationarity": stationarity,
        "acf_pacf_weekly_log": {
            "level_acf_1_12": [round(float(x), 3) for x in acf(w_tr_log, nlags=12)[1:]],
            "level_pacf_1_12": [round(float(x), 3) for x in pacf(w_tr_log, nlags=12, method="ywm")[1:]],
            "diff1_acf_1_12": [round(float(x), 3) for x in acf(w_tr_log.diff().dropna(), nlags=12)[1:]],
            "diff1_pacf_1_12": [round(float(x), 3) for x in pacf(w_tr_log.diff().dropna(), nlags=12, method="ywm")[1:]],
        },
        "weekly_models": weekly_models,
        "best_model_ar1c": {
            "aic": float(best_model.aic),
            "bic": float(best_model.bic),
            "loglik": float(best_model.llf),
            "params": {
                k: {
                    "coef": float(best_model.params[k]),
                    "se": float(best_model.bse[k]),
                    "z": float(best_model.tvalues[k]),
                    "p": float(best_model.pvalues[k]),
                } for k in best_model.params.index
            },
            "ljung_box_all": {
                str(lag): {"stat": float(lb_all.loc[lag, "lb_stat"]),
                           "p": float(lb_all.loc[lag, "lb_pvalue"])}
                for lag in [4, 8, 12, 16, 20]
            },
            "resid_stats": {
                "mean": float(resid_all.mean()),
                "std": float(resid_all.std(ddof=1)),
                "skew": float(stats.skew(resid_all)),
                "kurt_pearson": float(stats.kurtosis(resid_all, fisher=False)),
                "jb_stat": float(jb_stat), "jb_p": float(jb_p),
                "sw_stat": float(sw_stat), "sw_p": float(sw_p),
                "ljung_box_model_df": 1,
                "arch_lag": 4, "arch_stat": float(arch_stat), "arch_p": float(arch_p),
                "arch_lag10_stat": float(arch10_stat), "arch_lag10_p": float(arch10_p),
                "jensen_median_mape_ms": float(compute_metrics(w_te_raw, fc_multi)[2]),
                "jensen_mean_bc_mape_ms": float(mape_ms_mean_bc),
            },
            "outliers_gt_2p5": [
                {"date": str(idx.date()), "sources": float(r["sources"]),
                 "resid": float(r["resid"]), "z": float(r["z"])}
                for idx, r in outliers_df.iterrows()
            ],
            "forecast_ms_range": [float(fc_multi.min()), float(fc_multi.max())],
            "pi95_cov_ms_pct": cov_ms,
            "pi95_cov_1s_pct": cov_1s,
            "weekly_90_10_ms": {"train_n": w_sp90, "test_n": len(w_df) - w_sp90,
                                "mae": mae_w90, "rmse": rmse_w90, "mape": mape_w90},
        },
        "daily_models": daily_models,
        "daily_90_10_ar1c_log": {"train_n": d_sp90, "test_n": len(df) - d_sp90,
                                 "mape_ms": mape_d90_ms, "mape_1s": mape_d90_1s},
    }

    with open(OUT_DIR / "hasil_analisis_sans_isc_3y.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nSELESAI! Model terpilih: AR(1)+c pada ln(sources) mingguan (n={len(w_df)})")
    print(f"  AIC={best_model.aic:.4f} | BIC={best_model.bic:.4f}")
    print(f"  Multi-step 32 mgg: MAPE={summary['weekly_models'][0]['mape_ms']:.2f}%, PI95={cov_ms:.1f}%")
    print(f"  1-step-ahead     : MAPE={summary['weekly_models'][0]['mape_1s']:.2f}%, PI95={cov_1s:.1f}%")
    print(f"  Sensitivitas 90:10 mingguan MAPE={mape_w90:.2f}% | harian 90:10 MAPE_ms={mape_d90_ms:.2f}%, MAPE_1s={mape_d90_1s:.2f}%")
    print("  6 grafik 300 dpi + hasil_analisis_sans_isc_3y.json berhasil disimpan.")


if __name__ == "__main__":
    main()
