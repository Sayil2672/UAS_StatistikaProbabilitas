* Encoding: UTF-8.
* ============================================================================.
* SINTAKS IBM SPSS STATISTICS — REPLIKASI ANALISIS DERET WAKTU SANS ISC 3 TAHUN
* ============================================================================.
* Judul          : Pemodelan dan Peramalan Deret Waktu Alamat IP Sumber
*                  Serangan Siber Harian SANS ISC Tiga Tahun
* Mata Kuliah    : Probabilitas dan Statistika (Kelas B)
* Program Studi  : S2 Teknik Informatika, Fakultas Teknik, Univ. Negeri Surabaya
* Dosen Pengampu : Dr. Wiyli Yustanti, S.Si., M.Kom
* Penulis        : Oky Dwi Prasetyo (26051905034)
*                  Ilmi Akbar Dien Yahya (26051905002)
* Berkas Data    : sans_isc_daily_attacks_3y.sav (n = 1.096 hari)
*                  sans_isc_weekly_ar1_3y.sav    (n = 156 minggu penuh)
* ============================================================================.
* PETUNJUK PENGGUNAAN:
* 1. Simpan file .sps ini pada folder yang sama dengan kedua file .sav, ATAU
*    aktifkan baris CD di bawah dan sesuaikan dengan direktori komputer Anda.
* 2. Jalankan seluruh sintaks melalui menu: Run -> All (Ctrl+A lalu Ctrl+R).
* ============================================================================.

* CD 'C:/path/ke/folder/spss'.

SET PRINTBACK=ON TNUMBERS=BOTH TVARS=BOTH.

* ============================================================================.
* BAGIAN 1: ANALISIS DESKRIPTIF & UJI MUSIMAN HARI-DALAM-MINGGU (DATA HARIAN)
* ============================================================================.
GET FILE='sans_isc_daily_attacks_3y.sav'.
DATASET NAME DataHarian WINDOW=FRONT.

* 1.1 Statistik deskriptif lengkap (n=1.096 hari).
DESCRIPTIVES VARIABLES=sources records targets ln_sources
  /STATISTICS=MEAN STDDEV MIN MAX KURTOSIS SKEWNESS.

EXAMINE VARIABLES=sources records targets
  /STATISTICS=DESCRIPTIVES EXTREME
  /PERCENTILES(25,50,75)
  /PLOT=NONE.

* 1.2 Ringkasan per tahun kalender dan frekuensi hari lonjakan > 300.000 IP.
MEANS TABLES=sources records targets BY year
  /CELLS=COUNT MEAN MEDIAN STDDEV MIN MAX.

FREQUENCIES VARIABLES=surge_gt_300k split80 split90.

* 1.3 Plot deret waktu harian 3 tahun.
TSPLOT VARIABLES=sources
  /ID=date
  /NOLOG
  /FORMAT NOFILL NOREFERENCE.

TSPLOT VARIABLES=records targets
  /ID=date
  /NOLOG
  /FORMAT NOFILL NOREFERENCE.

* 1.4 Uji musiman hari-dalam-minggu (Kruskal-Wallis nonparametrik & ANOVA).
* Hipotesis nol H01: Tidak ada perbedaan distribusi/rerata antarhari (alpha=0,05).
NPAR TESTS
  /K-W=sources ln_sources records BY day_of_week(1 7)
  /STATISTICS=DESCRIPTIVES.

ONEWAY sources ln_sources records BY day_of_week
  /STATISTICS DESCRIPTIVES HOMOGENEITY
  /MISSING ANALYSIS.

* ============================================================================.
* BAGIAN 2: IDENTIFIKASI DERET MINGGUAN PENUH (n = 156 MINGGU)
* ============================================================================.
GET FILE='sans_isc_weekly_ar1_3y.sav'.
DATASET NAME DataMingguan WINDOW=FRONT.

* Tetapkan indeks waktu mingguan berurutan.
DATE W 1.

* 2.1 Ringkasan statistik data latih (124 minggu) vs data uji (32 minggu).
MEANS TABLES=sources_w ln_sources_w BY split80
  /CELLS=COUNT MEAN MEDIAN STDDEV MIN MAX.

* 2.2 Plot deret mingguan skala asli vs logaritma natural.
TSPLOT VARIABLES=sources_w
  /ID=week_end
  /NOLOG
  /FORMAT NOFILL NOREFERENCE.

TSPLOT VARIABLES=ln_sources_w
  /ID=week_end
  /NOLOG
  /FORMAT NOFILL NOREFERENCE.

* 2.3 Inspeksi ACF dan PACF khusus pada data latih 80% (minggu 1 s.d. 124).
* Pola terverifikasi: ACF tails-off eksponensial, PACF cut-off di lag 1 (0,739).
USE 1 THRU 124.

ACF VARIABLES=ln_sources_w
  /NOLOG
  /MXAUTO 24
  /SERROR=IND
  /PACF.

ACF VARIABLES=ln_sources_w
  /NOLOG
  /DIFF=1
  /MXAUTO 24
  /SERROR=IND
  /PACF.

* ============================================================================.
* BAGIAN 3: ESTIMASI MODEL TERPILIH AR(1) + c & PERAMALAN 32 MINGGU UJI (80:20)
* ============================================================================.
* Catatan: TSMODEL dengan TRANSFORM=LN pada sources_w setara dengan AR(1)+c
* pada ln(sources_w) dan secara otomatis melakukan transformasi balik ke skala
* asli (IP/hari) beserta Interval Prediksi 95% (LCL/UCL) dan uji Ljung-Box.
USE 1 THRU 124.
PREDICT THRU 156.

TSMODEL
  /MODELSUMMARY PRINT=[MODELFIT]
  /MODELSTATISTICS DISPLAY=YES MODELFIT=[SRSQUARE RSQUARE RMSE MAPE MAE MAXAPE MAXAE NORMBIC]
  /MODELDETAILS PRINT=[PARAMETERS FORECASTS] PLOT=[RESIDACF RESIDPACF]
  /SERIESPLOT OBSERVED FORECAST FIT FORECASTCI
  /OUTPUTFILTER DISPLAY=ALLMODELS
  /SAVE PREDICTED(fc_ar1_ms) LCL(lcl95_ar1) UCL(ucl95_ar1) NRESIDUAL(nres_ar1)
  /AUXILIARY CILEVEL=95 MAXACFLAGS=24
  /MISSING USERMISSING=EXCLUDE
  /MODEL DEPENDENT=sources_w PREFIX='AR1_Terpilih'
  /ARIMA AR=[1] DIFF=0 MA=[0] TRANSFORM=LN CONSTANT=YES.

* Estimasi eksplisit pada skala logaritmik ln_sources_w untuk verifikasi langsung
* koefisien persamaan: ln(y_hat_t) = 3,202 + 0,735 * ln(y_{t-1}).
TSMODEL
  /MODELSUMMARY PRINT=[MODELFIT]
  /MODELDETAILS PRINT=[PARAMETERS] PLOT=[RESIDACF RESIDPACF]
  /SAVE RESIDUAL(res_log_ar1) NRESIDUAL(zres_log_ar1)
  /AUXILIARY CILEVEL=95 MAXACFLAGS=24
  /MODEL DEPENDENT=ln_sources_w PREFIX='AR1_LogScale'
  /ARIMA AR=[1] DIFF=0 MA=[0] TRANSFORM=NONE CONSTANT=YES.

* ============================================================================.
* BAGIAN 4: EVALUASI AKURASI OUT-OF-SAMPLE (32 MINGGU UJI) & DIAGNOSTIK RESIDUAL
* ============================================================================.
USE ALL.

* 4.1 Hitung MAE, RMSE, MAPE, dan cakupan Interval Prediksi 95% pada data uji.
COMPUTE abs_err = ABS(sources_w - fc_ar1_ms).
COMPUTE sq_err  = (sources_w - fc_ar1_ms) ** 2.
COMPUTE ape_pct = 100 * ABS((sources_w - fc_ar1_ms) / sources_w).
COMPUTE in_pi95 = (sources_w >= lcl95_ar1 AND sources_w <= ucl95_ar1) * 100.
VARIABLE LABELS
  abs_err 'Absolute Error Multi-Step (IP/hari)'
  sq_err  'Squared Error Multi-Step'
  ape_pct 'Absolute Percentage Error Multi-Step (%)'
  in_pi95 'Cakupan Interval Prediksi 95% (100=Masuk, 0=Keluar)'.
EXECUTE.

TEMPORARY.
SELECT IF (split80 = 2).
DESCRIPTIVES VARIABLES=abs_err sq_err ape_pct in_pi95
  /STATISTICS=MEAN MIN MAX STDDEV.

* 4.2 Uji normalitas residual (Shapiro-Wilk & Q-Q Plot) pada data latih.
TEMPORARY.
SELECT IF (split80 = 1).
EXAMINE VARIABLES=res_log_ar1
  /PLOT BOXPLOT HISTOGRAM NPPLOT
  /STATISTICS DESCRIPTIVES EXTREME.

* 4.3 Deteksi minggu pencilan ekstrem dengan |z| > 2,5.
COMPUTE outlier_z25 = (ABS(zres_log_ar1) > 2.5).
EXECUTE.

TEMPORARY.
SELECT IF (split80 = 1 AND outlier_z25 = 1).
LIST VARIABLES=week_end sources_w res_log_ar1 zres_log_ar1.

* 4.4 Uji klaster volatilitas ARCH-LM sederhana (regresi residual kuadrat lag 1-4).
COMPUTE res2 = res_log_ar1 ** 2.
CREATE
  /res2_L1 = LAG(res2 1)
  /res2_L2 = LAG(res2 2)
  /res2_L3 = LAG(res2 3)
  /res2_L4 = LAG(res2 4).
EXECUTE.

TEMPORARY.
SELECT IF (split80 = 1).
REGRESSION
  /STATISTICS COEFF OUTS R ANOVA
  /DEPENDENT res2
  /METHOD=ENTER res2_L1 res2_L2 res2_L3 res2_L4.

* ============================================================================.
* BAGIAN 5: KANDIDAT MODEL PEMBANDING (SARIMAX & EXPONENTIAL SMOOTHING)
* ============================================================================.
USE 1 THRU 124.
PREDICT THRU 156.

* 5.1 Kandidat AR(2)+c, ARMA(1,1)+c, ARMA(1,2)+c, ARIMA(1,1,1), ARIMA(0,1,1).
TSMODEL
  /MODELSUMMARY PRINT=[MODELFIT]
  /MODELSTATISTICS DISPLAY=YES MODELFIT=[RMSE MAPE MAE NORMBIC]
  /MODELDETAILS PRINT=[PARAMETERS]
  /MODEL DEPENDENT=sources_w PREFIX='AR2_c'
  /ARIMA AR=[1 2] DIFF=0 MA=[0] TRANSFORM=LN CONSTANT=YES
  /MODEL DEPENDENT=sources_w PREFIX='ARMA11_c'
  /ARIMA AR=[1] DIFF=0 MA=[1] TRANSFORM=LN CONSTANT=YES
  /MODEL DEPENDENT=sources_w PREFIX='ARMA12_c'
  /ARIMA AR=[1] DIFF=0 MA=[1 2] TRANSFORM=LN CONSTANT=YES
  /MODEL DEPENDENT=sources_w PREFIX='ARIMA111'
  /ARIMA AR=[1] DIFF=1 MA=[1] TRANSFORM=LN CONSTANT=NO
  /MODEL DEPENDENT=sources_w PREFIX='ARIMA011'
  /ARIMA AR=[0] DIFF=1 MA=[1] TRANSFORM=LN CONSTANT=NO.

* 5.2 Kandidat Exponential Smoothing (SES, Holt-Linear, Holt-Damped).
TSMODEL
  /MODELSUMMARY PRINT=[MODELFIT]
  /MODELSTATISTICS DISPLAY=YES MODELFIT=[RMSE MAPE MAE NORMBIC]
  /MODEL DEPENDENT=ln_sources_w PREFIX='ETS_SES'
  /EXSMOOTH TYPE=SIMPLE
  /MODEL DEPENDENT=ln_sources_w PREFIX='ETS_Holt'
  /EXSMOOTH TYPE=HOLT
  /MODEL DEPENDENT=ln_sources_w PREFIX='ETS_Damped'
  /EXSMOOTH TYPE=DAMPED.

* ============================================================================.
* BAGIAN 6: UJI SENSITIVITAS PARTISI KRONOLOGIS 90:10 (140 LATIH / 16 UJI)
* ============================================================================.
USE 1 THRU 140.
PREDICT THRU 156.

TSMODEL
  /MODELSUMMARY PRINT=[MODELFIT]
  /MODELSTATISTICS DISPLAY=YES MODELFIT=[RMSE MAPE MAE NORMBIC]
  /MODELDETAILS PRINT=[PARAMETERS FORECASTS]
  /SAVE PREDICTED(fc_ar1_9010)
  /MODEL DEPENDENT=sources_w PREFIX='AR1_Sens9010'
  /ARIMA AR=[1] DIFF=0 MA=[0] TRANSFORM=LN CONSTANT=YES.

USE ALL.
COMPUTE ape_9010 = 100 * ABS((sources_w - fc_ar1_9010) / sources_w).
EXECUTE.

TEMPORARY.
SELECT IF (split90 = 2).
DESCRIPTIVES VARIABLES=ape_9010
  /STATISTICS=MEAN MIN MAX STDDEV.

* ============================================================================.
* SELESAI.
* ============================================================================.
