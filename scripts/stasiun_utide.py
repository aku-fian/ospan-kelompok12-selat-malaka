#!/usr/bin/env python3
"""
stasiun_utide.py - Kelompok 12 Tugas Besar OSPAN (Selat Malaka), bagian data stasiun pasut (D1)

Output sesuai kartu kasus (hitungan wajib B3) dan panel 3 dashboard:
  1. Kendali mutu: gap, datum, spike (dideteksi pada residu pasut) (qc_ringkasan.csv, figS1_<stasiun>.png: mentah, prediksi, residu, low-pass)
  2. Analisis harmonik UTide tiap stasiun, PER TAHUN lalu rata-rata vektor: amplitudo & fase M2, S2, K1, O1
     (ketidakpastian = simpangan baku antartahun) dan Formzahl (harmonik_stasiun.csv)
  3. Perbandingan dengan TPXO10 (banding_tpxo.csv) dan profil sepanjang sumbu selat (figS2_profil_stasiun_vs_tpxo.png)
  4. Amplitudo siklus tahunan muka laut tiap stasiun (siklus_tahunan.csv, figS4_siklus_tahunan.png)
  5. Spektrum (figS3_spektrum.png) dan lag-korelasi residu antarstasiun (lagkorelasi.csv, figS5_lagkorelasi.png)
  6. Prediksi pasut per jam untuk kalkulator jendela sandar (prediksi_pasut_<stasiun>.csv)

Masukan: file konfigurasi CSV (contoh: stasiun_config.csv) dengan kolom
  nama,file,format,lon,lat,tz_offset_jam,satuan
    format : uhslc  -> CSV jam-an UHSLC tanpa header: tahun,bulan,hari,jam,nilai (mm, -32767 = kosong)
             generic -> CSV dengan kolom 'time' dan 'sea_level'
    tz_offset_jam : selisih jam waktu file terhadap UTC (UHSLC = 0; data WIB = 7). PENTING: salah zona waktu
                    menggeser fase M2 sebesar ~29 derajat per jam.
    satuan : mm | cm | m

Pemakaian:
  pip install utide numpy pandas scipy matplotlib
  python stasiun_utide.py --config stasiun_config.csv --tpxo-dir hasil_tpxo --out hasil_stasiun \
         --mulai 2007-01-01 --akhir "2012-12-31 23:00" --prediksi-stasiun Keling --prediksi-mulai 2027-01-01 --prediksi-hari 365
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import utide

warnings.filterwarnings("ignore")

CONS = ["M2", "S2", "K1", "O1"]
# sumbu selat - SAMA dengan tpxo_malaka.py
AXIS = [(97.9, 5.9), (98.8, 4.9), (99.7, 4.0), (100.5, 3.1), (101.2, 2.5),
        (102.0, 2.05), (102.8, 1.6), (103.4, 1.3), (103.8, 1.17), (104.3, 1.22)]


# ------------------------------------------------------------------ baca data
def read_station(row, base):
    path = os.path.join(base, row.file)
    if row.format == "uhslc":
        d = pd.read_csv(path, header=None, names=["y", "m", "d", "h", "v"])
        t = pd.to_datetime(dict(year=d.y, month=d.m, day=d.d, hour=d.h))
        v = d.v.astype(float).where(d.v > -32000)
    else:
        d = pd.read_csv(path)
        t = pd.to_datetime(d["time"])
        v = pd.to_numeric(d["sea_level"], errors="coerce")
    scale = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}[row.satuan]
    s = pd.Series(v.values * scale, index=t - pd.Timedelta(hours=float(row.tz_offset_jam)))
    s = s[~s.index.duplicated()].sort_index()
    return s.resample("1h").mean()                     # grid jam-an teratur, gap = NaN


def qc_basic(s):
    """Gap dan datum (dikurangi rerata)."""
    n_total = len(s); n_gap0 = int(s.isna().sum()); datum = float(s.mean())
    return s - datum, dict(n_jam=n_total, gap_persen=100 * n_gap0 / n_total, datum_rerata_m=datum,
                           mulai=str(s.index[0]), akhir=str(s.index[-1]))


def find_spikes(res, k=5.0):
    """Spike pada residu pasut: |res - median bergerak 25 jam| > k * 1.4826 * MAD."""
    med = res.rolling(25, center=True, min_periods=6).median()
    dev = (res - med).abs()
    mad = np.nanmedian(dev)
    return dev > k * 1.4826 * max(mad, 1e-3)


def godin(x):
    """Filter Godin (rata-rata bergerak 24, 24, 25 jam) untuk membuang pasut."""
    return (x.rolling(24, center=True).mean().rolling(24, center=True).mean()
            .rolling(25, center=True).mean())


# ------------------------------------------------------------------ sumbu selat
def km_xy(lon, lat, lon0, lat0):
    return (lon - lon0) * 111.32 * np.cos(np.radians(lat0)), (lat - lat0) * 110.57


def project_to_axis(lon, lat):
    pts = np.array(AXIS); best = None; s0 = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        bx, by = km_xy(b[0], b[1], a[0], a[1]); px, py = km_xy(lon, lat, a[0], a[1])
        L = np.hypot(bx, by); f = np.clip((px * bx + py * by) / L ** 2, 0, 1)
        d = np.hypot(px - f * bx, py - f * by)
        if best is None or d < best[0]:
            best = (d, s0 + f * L)
        s0 += L
    return best[1], best[0]


# ------------------------------------------------------------------ analisis
def harmonic(s, lat):
    """UTide tanpa SA/SSA, supaya siklus musiman tetap ada di residu (dihitung terpisah)."""
    ok = s.dropna()
    kw = dict(lat=lat, method="ols", conf_int="linear", verbose=False)
    coef = utide.solve(ok.index.values, ok.values, constit="auto", **kw)
    names = [n for n in coef.name if n not in ("SA", "SSA")]
    if len(names) < len(coef.name):
        coef = utide.solve(ok.index.values, ok.values, constit=names, **kw)
    return coef


def harmonic_yearly(s, lat, min_hari=300):
    """UTide per tahun kalender. Deret multi-tahun sekaligus membuat memori UTide meledak
    (~5,7 GB untuk 3 tahun), jadi tiap tahun dianalisis terpisah lalu dirata-rata vektor.
    Hasil: dict tahun -> coef, dan prediksi pasut untuk seluruh deret."""
    coefs, preds = {}, []
    for yr, x in s.groupby(s.index.year):
        if x.notna().sum() < 24 * min_hari:
            continue
        c = harmonic(x, lat)
        coefs[yr] = c
        preds.append(pd.Series(utide.reconstruct(x.index.values, c, verbose=False).h, index=x.index))
    if not coefs:
        raise SystemExit("Tidak ada tahun dengan data >= %d hari" % min_hari)
    pred = pd.concat(preds).reindex(s.index)
    return coefs, pred


def summarize_years(coefs, cons):
    """Rata-rata vektor amplitudo & fase antar tahun; ketidakpastian = simpangan baku antar tahun."""
    out = {}
    for c in cons:
        z = []
        for coef in coefs.values():
            names = list(coef.name)
            if c in names:
                k = names.index(c)
                z.append(coef.A[k] * np.exp(-1j * np.radians(coef.g[k])))
        if not z:
            out[c] = (np.nan, np.nan, np.nan, np.nan, 0); continue
        z = np.array(z); zm = z.mean()
        A = np.abs(z); g = np.degrees(np.angle(z / zm))           # deviasi fase relatif rata-rata
        out[c] = (abs(zm), np.mod(-np.degrees(np.angle(zm)), 360), A.std(ddof=1) if len(z) > 1 else np.nan,
                  g.std(ddof=1) if len(z) > 1 else np.nan, len(z))
    return out


def annual_cycle(res_daily):
    y = res_daily.dropna()
    if (y.index[-1] - y.index[0]).days < 330:
        return None
    t = (y.index - y.index[0]).days.values.astype(float)
    w1, w2 = 2 * np.pi / 365.25, 2 * np.pi / 182.625
    X = np.c_[np.ones_like(t), t, np.cos(w1 * t), np.sin(w1 * t), np.cos(w2 * t), np.sin(w2 * t)]
    b, *_ = np.linalg.lstsq(X, y.values, rcond=None)
    A_sa = np.hypot(b[2], b[3]); A_ssa = np.hypot(b[4], b[5])
    tmax = (np.arctan2(b[3], b[2]) / w1) % 365.25                         # hari setelah awal deret
    month_max = (y.index[0] + pd.Timedelta(days=float(tmax))).month
    # catatan: tren tidak dilaporkan - UTide per tahun membuang rerata tiap tahun (Z0), jadi tren antartahun hilang
    return dict(amp_tahunan_Sa_m=A_sa, amp_setengah_tahunan_Ssa_m=A_ssa, bulan_puncak_Sa=month_max,
                var_dijelaskan=1 - np.var(y.values - X @ b) / np.var(y.values))


def spectrum(x):
    from scipy.signal import welch
    xi = x.interpolate(limit=6).dropna()
    f, p = welch(xi.values, fs=24.0, nperseg=min(len(xi), 24 * 120))   # f dalam siklus/hari
    return f, p


def lag_corr(daily, maxlag=30):
    names = list(daily.columns); rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            best = (0, np.nan)
            for L in range(-maxlag, maxlag + 1):
                r = daily[a].corr(daily[b].shift(-L))
                if np.isfinite(r) and (not np.isfinite(best[1]) or abs(r) > abs(best[1])):
                    best = (L, r)
            rows.append(dict(stasiun_A=a, stasiun_B=b, lag_hari=best[0], r_maks=best[1],
                             r_lag0=daily[a].corr(daily[b]),
                             arti=f"{b} tertinggal {best[0]} hari dari {a}" if best[0] > 0 else
                             (f"{a} tertinggal {-best[0]} hari dari {b}" if best[0] < 0 else "serentak")))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ utama
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tpxo-dir", default="hasil_tpxo", help="folder output tpxo_malaka.py")
    ap.add_argument("--out", default="hasil_stasiun")
    ap.add_argument("--mulai", default=None, help="awal periode analisis, mis. 2007-01-01 (UTC)")
    ap.add_argument("--akhir", default=None, help="akhir periode analisis, mis. 2012-12-31 23:00 (UTC)")
    ap.add_argument("--prediksi-stasiun", default="Keling")
    ap.add_argument("--prediksi-mulai", default="2027-01-01")
    ap.add_argument("--prediksi-hari", type=int, default=365)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not os.path.exists(a.config):
        raise SystemExit(
            f"File konfigurasi '{a.config}' tidak ditemukan.\n"
            "Langkah: (1) unduh data muka laut jam-an tiap stasiun (UHSLC/BIG) ke folder ini,\n"
            "(2) salin stasiun_config_CONTOH.csv menjadi stasiun_config.csv,\n"
            "(3) isi kolom nama,file,format,lon,lat,tz_offset_jam,satuan untuk tiap stasiun, lalu jalankan lagi.")
    cfg = pd.read_csv(a.config)
    hilang = [f for f in cfg.file if not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(a.config)), f))]
    if hilang:
        raise SystemExit("File data stasiun belum ada: " + ", ".join(hilang))
    base = os.path.dirname(os.path.abspath(a.config))

    harm, qcs, ann, daily, coefs, raw = [], [], [], {}, {}, {}
    for row in cfg.itertuples():
        print(f"== {row.nama}")
        s = read_station(row, base)
        if a.mulai or a.akhir:
            s = s.loc[a.mulai:a.akhir]
        s, q = qc_basic(s); q["stasiun"] = row.nama; qcs.append(q)
        ycoefs, pred = harmonic_yearly(s, row.lat)
        spk = find_spikes(s - pred); q["spike"] = int(spk.sum())
        if spk.any():                                   # buang spike lalu ulangi analisis harmonik
            s = s.mask(spk); s = s - s.mean()
            ycoefs, pred = harmonic_yearly(s, row.lat)
        q["tahun_dianalisis"] = " ".join(str(y) for y in ycoefs)
        coefs[row.nama] = ycoefs[max(ycoefs)]           # tahun penuh terakhir, untuk prediksi
        res = s - pred; low = godin(res)
        raw[row.nama] = (s, pred, res, low)
        summ = summarize_years(ycoefs, CONS)
        for c in CONS:
            A, g, sA, sg, n = summ[c]
            harm.append(dict(stasiun=row.nama, konstituen=c, amp_m=A, amp_ci_m=sA,
                             fase_deg=g, fase_ci_deg=sg, n_tahun=n))
        F = (summ["K1"][0] + summ["O1"][0]) / (summ["M2"][0] + summ["S2"][0])
        harm.append(dict(stasiun=row.nama, konstituen="Formzahl F", amp_m=F))
        dm = res.resample("1D").mean().where(res.resample("1D").count() >= 18)
        daily[row.nama] = dm
        ac = annual_cycle(dm)
        if ac:
            ac["stasiun"] = row.nama; ann.append(ac)
        else:
            print("   deret < 1 tahun: siklus tahunan tidak dihitung")
        sk, dk = project_to_axis(row.lon, row.lat)
        q["s_sumbu_km"] = sk; q["jarak_ke_sumbu_km"] = dk

        # gambar QC / panel 3
        fig, ax = plt.subplots(3, 1, figsize=(10, 7), dpi=140)
        ax[2].sharex(ax[0])
        ax[0].plot(s.index, s, lw=0.4, label="observasi (setelah QC)"); ax[0].legend(fontsize=8)
        ax[0].set_title(f"{row.nama}: mentah, prediksi pasut, residu")
        w = slice(s.dropna().index[0], s.dropna().index[0] + pd.Timedelta(days=30))
        ax[1].plot(s[w].index, s[w], "k", lw=0.8, label="observasi")
        ax[1].plot(pred[w].index, pred[w], "r--", lw=0.8, label="prediksi UTide"); ax[1].legend(fontsize=8)
        ax[1].set_title("Zoom 30 hari pertama", fontsize=9)
        ax[2].plot(res.index, res, lw=0.3, color="gray", label="residu")
        ax[2].plot(low.index, low, "b", lw=1, label="residu low-pass (Godin)"); ax[2].legend(fontsize=8)
        for x in ax:
            x.set_ylabel("m"); x.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"figS1_{row.nama.replace(' ', '_')}.png"), bbox_inches="tight")
        plt.close(fig)

    qdf = pd.DataFrame(qcs); qdf.to_csv(os.path.join(a.out, "qc_ringkasan.csv"), index=False)
    hdf = pd.DataFrame(harm); hdf.to_csv(os.path.join(a.out, "harmonik_stasiun.csv"), index=False)
    adf = pd.DataFrame(ann)
    if len(adf):
        adf.to_csv(os.path.join(a.out, "siklus_tahunan.csv"), index=False)
    D = pd.DataFrame(daily); D.to_csv(os.path.join(a.out, "residu_harian.csv"))

    # --- banding TPXO
    st_path = os.path.join(a.tpxo_dir, "stasiun_tpxo.csv")
    prof_path = os.path.join(a.tpxo_dir, "profil_sumbu.csv")
    if os.path.exists(st_path):
        tp = pd.read_csv(st_path).set_index("stasiun"); rows = []
        for r in hdf[hdf.konstituen.isin(CONS)].itertuples():
            if r.stasiun not in tp.index:
                continue
            At = tp.loc[r.stasiun, f"{r.konstituen.lower()}_amp_m"]; gt = tp.loc[r.stasiun, f"{r.konstituen.lower()}_pha_deg"]
            zo = r.amp_m * np.exp(-1j * np.radians(r.fase_deg)); zt = At * np.exp(-1j * np.radians(gt))
            rows.append(dict(stasiun=r.stasiun, konstituen=r.konstituen, amp_obs_m=r.amp_m, amp_tpxo_m=At,
                             rasio_amp=At / r.amp_m, fase_obs=r.fase_deg, fase_tpxo=gt,
                             beda_fase_deg=(gt - r.fase_deg + 180) % 360 - 180, beda_vektor_m=abs(zo - zt)))
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "banding_tpxo.csv"), index=False)
    if os.path.exists(prof_path):
        pr = pd.read_csv(prof_path)
        fig, ax = plt.subplots(2, 2, figsize=(12, 7), dpi=140, sharex=True)
        for j, c in enumerate(["M2", "K1"]):
            d = pr[pr.con == c.lower()]
            ph = np.degrees(np.unwrap(np.radians(d.pha_deg.values)))
            ax[0, j].plot(d.s_km, d.amp_m, "k", label="TPXO10 (penampang)")
            ax[1, j].plot(d.s_km, ph, "k", label="TPXO10")
            for q in qdf.itertuples():
                h = hdf[(hdf.stasiun == q.stasiun) & (hdf.konstituen == c)]
                if not len(h):
                    continue
                g = h.fase_deg.values[0]
                k = np.argmin(np.abs(d.s_km.values - q.s_sumbu_km)); g = g + 360 * np.round((ph[k] - g) / 360)
                ax[0, j].errorbar(q.s_sumbu_km, h.amp_m.values[0], yerr=h.amp_ci_m.values[0], fmt="o", color="tab:red")
                ax[1, j].errorbar(q.s_sumbu_km, g, yerr=h.fase_ci_deg.values[0], fmt="o", color="tab:red")
                ax[0, j].annotate(q.stasiun, (q.s_sumbu_km, h.amp_m.values[0]), fontsize=7,
                                  xytext=(3, 4), textcoords="offset points")
            ax[0, j].set_title(f"{c}: amplitudo"); ax[1, j].set_title(f"{c}: fase Greenwich (unwrap)")
            ax[0, j].set_ylabel("m"); ax[1, j].set_ylabel("°"); ax[1, j].set_xlabel("Jarak sepanjang sumbu (km)")
            for x in ax[:, j]:
                x.grid(alpha=0.3)
        ax[0, 0].plot([], [], "o", color="tab:red", label="stasiun (UTide)"); ax[0, 0].legend(fontsize=8)
        fig.suptitle("Stasiun pasut vs TPXO10 sepanjang Selat Malaka")
        fig.savefig(os.path.join(a.out, "figS2_profil_stasiun_vs_tpxo.png"), bbox_inches="tight"); plt.close(fig)

    # --- spektrum
    fig, ax = plt.subplots(figsize=(9, 5), dpi=140)
    for n, (s, *_rest) in raw.items():
        f, p = spectrum(s); ax.loglog(f, p, lw=0.8, label=n)
    for per, lab in ((1.0 / (12.42 / 24), "M2"), (1.0 / (23.93 / 24), "K1"), (1 / 14.77, "MSf")):
        ax.axvline(per, color="gray", ls=":", lw=0.7); ax.text(per, ax.get_ylim()[1], lab, fontsize=7, ha="center", va="top")
    ax.set_xlabel("Frekuensi (siklus/hari)"); ax.set_ylabel("PSD (m²/(siklus/hari))"); ax.legend(fontsize=8)
    ax.set_title("Spektrum muka laut (Welch)"); ax.grid(alpha=0.3, which="both")
    fig.savefig(os.path.join(a.out, "figS3_spektrum.png"), bbox_inches="tight"); plt.close(fig)

    # --- siklus tahunan (klimatologi bulanan residu)
    if len(adf):
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
        for n in D.columns:
            m = D[n].groupby(D.index.month).mean(); ax.plot(m.index, m.values * 100, "o-", label=n)
        ax.set_xticks(range(1, 13)); ax.set_xlabel("Bulan"); ax.set_ylabel("Anomali residu (cm)")
        ax.set_title("Klimatologi bulanan residu muka laut (siklus tahunan)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        fig.savefig(os.path.join(a.out, "figS4_siklus_tahunan.png"), bbox_inches="tight"); plt.close(fig)

    # --- lag-korelasi (residu harian, low-pass 3 hari)
    if D.shape[1] >= 2:
        lc = lag_corr(D.rolling(3, center=True, min_periods=2).mean())
        lc.to_csv(os.path.join(a.out, "lagkorelasi.csv"), index=False)
        names = list(D.columns); M = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
        for r in lc.itertuples():
            M.loc[r.stasiun_A, r.stasiun_B] = M.loc[r.stasiun_B, r.stasiun_A] = r.r_maks
        fig, ax = plt.subplots(figsize=(6, 5), dpi=140)
        im = ax.imshow(M.values, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
        plt.colorbar(im, ax=ax, label="r maksimum (lag ±30 hari)")
        ax.set_title("Lag-korelasi residu harian antarstasiun")
        fig.savefig(os.path.join(a.out, "figS5_lagkorelasi.png"), bbox_inches="tight"); plt.close(fig)

    # --- prediksi pasut untuk kalkulator jendela sandar
    if a.prediksi_stasiun in coefs:
        t = pd.date_range(a.prediksi_mulai, periods=24 * 6 * a.prediksi_hari, freq="10min")
        h = utide.reconstruct(t.values, coefs[a.prediksi_stasiun], verbose=False).h
        pd.DataFrame({"waktu_utc": t, "waktu_wib": t + pd.Timedelta(hours=7), "elevasi_m_relatif_MSL": h}).to_csv(
            os.path.join(a.out, f"prediksi_pasut_{a.prediksi_stasiun}.csv"), index=False)

    print("\n=== RINGKASAN ===")
    print(qdf[["stasiun", "mulai", "akhir", "gap_persen", "spike", "s_sumbu_km"]].round(1).to_string(index=False))
    print(hdf.pivot_table(index="stasiun", columns="konstituen", values="amp_m").round(3).to_string())
    print(hdf[hdf.konstituen == "M2"][["stasiun", "amp_m", "fase_deg", "fase_ci_deg"]].round(2).to_string(index=False))
    if len(adf):
        print(adf.round(3).to_string(index=False))
    if os.path.exists(os.path.join(a.out, "banding_tpxo.csv")):
        b = pd.read_csv(os.path.join(a.out, "banding_tpxo.csv"))
        print(b[b.konstituen == "M2"].round(3).to_string(index=False))
    print(f"\nOutput: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
