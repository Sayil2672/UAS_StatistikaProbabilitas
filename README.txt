================================================================================
LAMPIRAN PROJECT UAS – ANALISIS STATISTIK TERAPAN BIDANG INFORMATIKA (FINAL v3)
================================================================================
Judul          : Pemodelan dan Peramalan Deret Waktu Alamat IP Sumber Serangan
                 Siber Harian SANS ISC Tiga Tahun
Metode         : Deret Waktu (Time Series)
Anggota        : 1. Oky Dwi Prasetyo (26051905034)      - 26051905034@mhs.unesa.ac.id
                 2. Ilmi Akbar Dien Yahya (26051905002) - 26051905002@mhs.unesa.ac.id
Kelas          : B | Mata Kuliah: Probabilitas dan Statistika
Dosen Pengampu : Dr. Wiyli Yustanti, S.Si., M.Kom
Program Studi  : S2 Teknik Informatika, Fakultas Teknik, Univ. Negeri Surabaya
================================================================================

1. DAFTAR ISI PAKET LAMPIRAN (Lampiran_UAS_DeretWaktu_Oky_Ilmi_KelasB_v5.zip)
--------------------------------------------------------------------------------
- analisis_deret_waktu_sans_isc_3y_v2.py
    Skrip Python utama (end-to-end) untuk mereproduksi seluruh statistik, uji
    hipotesis, 20 model mingguan, 7 model harian, diagnostik residual (dengan
    koreksi derajat kebebasan Ljung-Box model_df, ARCH-LM lag 4 & 10, serta
    evaluasi pertidaksamaan Jensen), uji sensitivitas 90:10, keluaran JSON,
    dan 6 grafik 300 dpi berurutan (fig1 s.d. fig6).
- analisis_deret_waktu_sans_isc_3y_v2.ipynb
    Versi Jupyter Notebook untuk eksekusi interaktif per tahap (JupyterLab /
    Google Colab).
- sans_isc_daily_attacks_3y.csv
    Dataset mentah deret waktu SANS ISC/DShield (1.096 baris x 4 kolom: date,
    records, targets, sources; 1 Desember 2023 – 30 November 2026).
- sans_isc_daily_attacks_3y_v2.xlsx
    Workbook Excel 5 lembar terformat (Ringkasan_Eksekutif, Data_Harian,
    Data_Mingguan_AR1, Perbandingan_Model, dan Diagnostik_S2).
- spss/sans_isc_daily_attacks_3y.sav
    Dataset biner IBM SPSS Statistics siap pakai untuk data harian (n = 1.096,
    11 variabel dengan format DATE11, variable labels, dan value labels UTF-8).
- spss/sans_isc_weekly_ar1_3y.sav
    Dataset biner IBM SPSS Statistics siap pakai untuk agregasi mingguan penuh
    (n = 156 minggu, 8 variabel untuk replikasi model AR(1)+c dan pembanding).
- spss/analisis_deret_waktu_sans_isc_3y.sps
    Berkas sintaks IBM SPSS Statistics siap dijalankan (Run -> All) untuk
    replikasi deskriptif, Kruskal-Wallis, ANOVA, ACF/PACF, TSMODEL AR(1)+c,
    kandidat SARIMAX/ETS, diagnostik residual, dan uji sensitivitas 90:10.
- Instrumen_dan_Lampiran_UAS_DeretWaktu_Oky_Ilmi_KelasB_v5.docx
    Dokumen Word formal berisi Lampiran A (Instrumen Penelitian), Lampiran B
    (Reproduksibilitas Python & SPSS), Lampiran C (Keluaran Lengkap Pengujian
    & Perbandingan Model), serta Lampiran D (Galeri 6 Grafik 300 dpi).
- hasil_analisis_sans_isc_3y.json
    Keluaran verifikasi seluruh metrik numerik presisi penuh dari skrip v2.
- grafik_300dpi/
    Folder berisi 6 gambar PNG resolusi 300 dpi sesuai urutan artikel v5:
      fig1_alur_prosedur.png
      fig2_deret_waktu_3tahun.png
      fig3_acf_pacf_mingguan.png
      fig4_perbandingan_model_mape.png
      fig5_diagnostik_residual_ar1.png
      fig6_peramalan_ar1_mingguan.png
- requirements.txt
    Daftar versi pustaka Python untuk reproduksi hasil yang identik.

2. CARA MENJALANKAN ULANG ANALISIS (REPRODUKSIBILITAS)
--------------------------------------------------------------------------------
A. Melalui Python (Utama):
   1. Ekstrak seluruh isi arsip ZIP v4 ke dalam satu folder.
   2. (Opsional) Buat virtual environment Python 3.10+ lalu pasang pustaka:
        pip install -r requirements.txt
   3. Jalankan skrip utama:
        python analisis_deret_waktu_sans_isc_3y_v2.py
      Atau jalankan seluruh sel pada:
        analisis_deret_waktu_sans_isc_3y_v2.ipynb

B. Melalui IBM SPSS Statistics (Tambahan):
   1. Buka folder spss/ hasil ekstraksi.
   2. Buka spss/analisis_deret_waktu_sans_isc_3y.sps di IBM SPSS Statistics.
   3. Aktifkan dan sesuaikan baris CD jika direktori kerja berbeda, lalu pilih
      Run -> All (Ctrl+A kemudian Ctrl+R).

3. RINGKASAN HASIL KUNCI TERVERIFIKASI
--------------------------------------------------------------------------------
- Model terpilih          : AR(1) + c pada agregasi mingguan ln(sources) (n=156)
- Persamaan               : ln(y_hat_t) = 3,202 + 0,735 * ln(y_{t-1})
- AIC / BIC               : 82,811 / 91,272 (seluruh parameter p < 0,001)
- Ljung-Box (df = m - 1)  : lag 4–20, p = 0,083 s.d. 0,785 (lolos white noise)
- ARCH-LM                 : lag 4 p = 0,003 (lokal pendek); lag 10 p = 0,079
- Akurasi 32 mgg uji      : MAPE Multi-Step = 11,51% | One-Step-Ahead = 5,81%
- Verifikasi Bias Jensen  : Median bersyarat 11,51% vs. Mean terkoreksi 21,52%
- Cakupan PI 95%          : 100,0% (MS & 1S)
- Sensitivitas 90:10      : MAPE Multi-Step = 5,63% (16 minggu uji)
================================================================================
