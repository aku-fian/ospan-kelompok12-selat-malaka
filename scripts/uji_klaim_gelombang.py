#!/usr/bin/env python3
"""
uji_klaim_gelombang.py - Kelompok 12 OSPAN (Selat Malaka), B4 bagian 4 (prediksi vs hasil) dan 5 (uji klaim)

Membaca keluaran yang sudah ada (tidak mengunduh apa pun):
  hasil_tpxo_v2/profil_sumbu.csv      -> eta+, eta-, r, beda fase elevasi-arus sepanjang sumbu (TPXO10)
  hasil_tpxo_v2/fit_dua_gelombang.csv -> parameter fit model dua gelombang
  hasil_stasiun/harmonik_stasiun.csv  -> M2 observasi (UTide, 2007-2012)
  hasil_stasiun/qc_ringkasan.csv      -> posisi stasiun pada sumbu (s_sumbu_km) dan jarak ke sumbu

Keluaran (folder --out, default hasil_klaim):
  bukti_klaim.csv          angka-angka yang dipakai sebagai bukti, per zona
  prediksi_vs_hasil.csv    prediksi H3 (input asumsi [A]) vs hasil data
  kurva_fit_m2.csv         kurva fit dua gelombang (untuk dashboard)
  posisi_dumai.csv         posisi Dumai pada sumbu
  fig_klaim_gelombang.png  4 panel: amplitudo, fase, eta+/eta-, r & beda fase (+ posisi Dumai)

Pemakaian:
  python uji_klaim_gelombang.py --tpxo-dir hasil_tpxo_v2 --stasiun-dir hasil_stasiun --out hasil_klaim

Teori (1-D, kanal seragam, tanpa gesekan):
  eta(s,t) = eta+ * exp(i(wt - ks)) + eta- * exp(i(wt + ks)),  arus u = sqrt(g/H) (eta+ - eta-)
  -> eta+- = 1/2 (eta +- u*H/c) = 1/2 (eta +- U/c), U = transpor per lebar, c = sqrt(gH)
  r = |eta-|/|eta+| : 0 = progresif murni, 1 = berdiri murni
  beda fase elevasi-arus: 0 deg = progresif, 90 deg = berdiri
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

G = 9.81
T_M2_S = 12.4206012 * 3600
DUMAI = (101.45, 1.69)
# Input asumsi [A] proposal H3 (orde besaran). GANTI dengan angka di proposal H3 yang dikunci bila berbeda.
H3 = dict(L_km=800.0, H_min_m=30.0, H_max_m=50.0, amp_m=1.0)
ZONA = {"utara": (0.0, 300.0), "tengah": (300.0, 600.0), "selatan": (600.0, 1e9)}


def km_xy(lon, lat, lon0, lat0):
    return (lon - lon0) * 111.32 * np.cos(np.radians(lat0)), (lat - lat0) * 110.57


def fit_curve(d, f):
    """Bangun ulang kurva fit dua gelombang dari parameter di fit_dua_gelombang.csv."""
    s = d.s_km.values; z = d.h_re.values + 1j * d.h_im.values
    k = 2 * np.pi / f.lambda_km
    mu = 0.0 if not np.isfinite(f.efold_km) else 1.0 / f.efold_km
    M = np.c_[np.exp(-(mu + 1j * k) * s), np.exp((mu + 1j * k) * (s - s.max()))]
    coef, *_ = np.linalg.lstsq(M, z, rcond=None)
    return M @ coef, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tpxo-dir", default="hasil_tpxo_v2")
    ap.add_argument("--stasiun-dir", default="hasil_stasiun")
    ap.add_argument("--out", default="hasil_klaim")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(os.path.join(a.tpxo_dir, "profil_sumbu.csv"))
    fit = pd.read_csv(os.path.join(a.tpxo_dir, "fit_dua_gelombang.csv")).set_index("con")
    harm = pd.read_csv(os.path.join(a.stasiun_dir, "harmonik_stasiun.csv"))
    qc = pd.read_csv(os.path.join(a.stasiun_dir, "qc_ringkasan.csv"))
    m = df[df.con == "m2"].reset_index(drop=True)
    L = m.s_km.max()

    # posisi Dumai pada sumbu (titik sumbu terdekat)
    dx, dy = km_xy(m.lon.values, m.lat.values, *DUMAI)
    iD = int(np.argmin(np.hypot(dx, dy))); sD = m.s_km[iD]; dD = float(np.hypot(dx, dy)[iD])

    zfit, z = fit_curve(m, fit.loc["m2"])
    err = np.abs(zfit - z)
    phf = np.degrees(np.unwrap(np.angle(np.conj(zfit))))
    pd.DataFrame(dict(s_km=m.s_km, amp_tpxo_m=np.abs(z), amp_fit_m=np.abs(zfit), fase_tpxo_rel_deg=m.pha_unwrap,
                      fase_fit_rel_deg=phf - phf[0])).to_csv(os.path.join(a.out, "kurva_fit_m2.csv"), index=False)
    with open(os.path.join(a.out, "posisi_dumai.csv"), "w") as fh:
        fh.write(f"s_km,jarak_ke_sumbu_km\n{m.s_km[iD]:.1f},{float(np.hypot(*km_xy(m.lon.values, m.lat.values, *DUMAI))[iD]):.1f}\n")

    # --- bukti per zona
    rows = []
    for nama, (s0, s1) in ZONA.items():
        k = (m.s_km >= s0) & (m.s_km < s1)
        x = m[k]
        grad = np.polyfit(x.s_km, x.pha_unwrap, 1)[0] * 100            # derajat / 100 km
        lam_obs = 360.0 / grad * 100                                    # km
        Hm = x.H_m.mean(); lam_teori = np.sqrt(G * Hm) * T_M2_S / 1000
        rows.append(dict(zona=nama, s_km=f"{x.s_km.min():.0f}-{x.s_km.max():.0f}", H_rata_m=Hm,
                         gradien_fase_deg_per_100km=grad, lambda_semu_km=lam_obs,
                         lambda_teori_sqrt_gH_km=lam_teori, rasio_lambda_semu_teori=lam_obs / lam_teori,
                         r_median=x.r.median(), r_p90=x.r.quantile(0.9),
                         beda_fase_elev_arus_median_deg=x.dphi_lipat.median(),
                         amp_M2_rata_m=x.amp_m.mean(), rms_salah_fit_2gelombang_m=np.sqrt(np.mean(err[k.values] ** 2))))
    rows.append(dict(zona=f"Dumai (titik sumbu terdekat, {dD:.0f} km dari Dumai)", s_km=f"{sD:.0f}",
                     H_rata_m=m.H_m[iD], r_median=m.r[iD], beda_fase_elev_arus_median_deg=m.dphi_lipat[iD],
                     amp_M2_rata_m=m.amp_m[iD]))
    rows.append(dict(zona="seluruh sumbu", s_km=f"0-{L:.0f}", H_rata_m=m.H_m.mean(),
                     r_median=m.r.median(), r_p90=m.r.quantile(0.9),
                     beda_fase_elev_arus_median_deg=m.dphi_lipat.median(), amp_M2_rata_m=m.amp_m.mean(),
                     rms_salah_fit_2gelombang_m=np.sqrt(np.mean(err ** 2))))
    bukti = pd.DataFrame(rows)
    bukti.to_csv(os.path.join(a.out, "bukti_klaim.csv"), index=False)

    # --- prediksi H3 vs hasil
    c_lo, c_hi = np.sqrt(G * H3["H_min_m"]), np.sqrt(G * H3["H_max_m"])
    lam_lo, lam_hi = c_lo * T_M2_S / 1000, c_hi * T_M2_S / 1000
    obsM2 = harm[harm.konstituen == "M2"].merge(qc[["stasiun", "s_sumbu_km"]], on="stasiun")
    ph = obsM2.sort_values("s_sumbu_km")
    dphase_obs = np.degrees(np.unwrap(np.radians(ph.fase_deg.values)))
    f2 = fit.loc["m2"]
    pv = pd.DataFrame([
        dict(besaran="Panjang selat L (km)", prediksi_H3=f"~{H3['L_km']:.0f} [A]", hasil=f"{L:.0f}",
             sumber_hasil="panjang sumbu TPXO (profil_sumbu.csv)"),
        dict(besaran="Kedalaman rata-rata sumbu H (m)", prediksi_H3=f"{H3['H_min_m']:.0f}-{H3['H_max_m']:.0f} [A]",
             hasil=f"{m.H_m.mean():.0f} (median {m.H_m.median():.0f}; utara {bukti.H_rata_m[0]:.0f}, selatan {bukti.H_rata_m[2]:.0f})",
             sumber_hasil="hz TPXO10 rata-rata penampang"),
        dict(besaran="Cepat rambat c = sqrt(gH) (m/s)", prediksi_H3=f"{c_lo:.0f}-{c_hi:.0f}",
             hasil=f"{np.sqrt(G * m.H_m.mean()):.0f}", sumber_hasil="dari H hasil"),
        dict(besaran="Panjang gelombang M2 (km)", prediksi_H3=f"{lam_lo:.0f}-{lam_hi:.0f}",
             hasil=f"teori {np.sqrt(G * m.H_m.mean()) * T_M2_S / 1000:.0f}; fit 2-gelombang {f2.lambda_km:.0f}",
             sumber_hasil="fit_dua_gelombang.csv"),
        dict(besaran="L / lambda", prediksi_H3=f"{H3['L_km'] / lam_hi:.2f}-{H3['L_km'] / lam_lo:.2f}",
             hasil=f"{L / (np.sqrt(G * m.H_m.mean()) * T_M2_S / 1000):.2f} (teori); {L / f2.lambda_km:.2f} (fit)",
             sumber_hasil=""),
        dict(besaran="Total beda fase M2 sepanjang selat (deg)",
             prediksi_H3=f"{360 * H3['L_km'] / lam_hi:.0f}-{360 * H3['L_km'] / lam_lo:.0f} (bila progresif)",
             hasil=f"stasiun {dphase_obs[-1] - dphase_obs[0]:.0f} ({ph.stasiun.iloc[0]}->{ph.stasiun.iloc[-1]}); TPXO {m.pha_unwrap.iloc[-1]:.0f}",
             sumber_hasil="harmonik_stasiun.csv, profil_sumbu.csv"),
        dict(besaran="Amplitudo M2 (m)", prediksi_H3=f"~{H3['amp_m']:.1f} [A]",
             hasil=f"stasiun {obsM2.amp_m.min():.2f}-{obsM2.amp_m.max():.2f} (maks {obsM2.loc[obsM2.amp_m.idxmax(), 'stasiun']})",
             sumber_hasil="harmonik_stasiun.csv"),
        dict(besaran="Rasio gelombang pantul r = |eta-|/|eta+| (M2)", prediksi_H3="isi dari proposal H3",
             hasil=f"median {m.r.median():.2f}; 90% titik < {m.r.quantile(0.9):.2f}; fit: {f2.rasio_selatan_utara:.2f}",
             sumber_hasil="profil_sumbu.csv, fit_dua_gelombang.csv"),
        dict(besaran="Beda fase elevasi-arus (deg)", prediksi_H3="isi dari proposal H3",
             hasil=f"median {m.dphi_lipat.median():.0f}; {100 * (m.dphi_lipat < 30).mean():.0f}% titik < 30",
             sumber_hasil="profil_sumbu.csv"),
        dict(besaran="Dumai di zona gelombang berdiri? (H4)", prediksi_H3="ya (hipotesis H4)",
             hasil=f"r = {m.r[iD]:.2f}, beda fase {m.dphi_lipat[iD]:.0f} deg di s = {sD:.0f} km",
             sumber_hasil="profil_sumbu.csv"),
    ])
    pv.to_csv(os.path.join(a.out, "prediksi_vs_hasil.csv"), index=False)

    # --- gambar
    fig, ax = plt.subplots(4, 1, figsize=(9, 12), dpi=150, sharex=True)
    ax[0].plot(m.s_km, np.abs(z), "k", label="TPXO10 (rata-rata penampang)")
    ax[0].plot(m.s_km, np.abs(zfit), "r--", label=f"fit 2 gelombang (λ={f2.lambda_km:.0f} km, r={f2.rasio_selatan_utara:.2f})")
    ax[0].plot(obsM2.s_sumbu_km, obsM2.amp_m, "o", color="tab:blue", label="stasiun (UTide 2007–2012)")
    for r in obsM2.itertuples():
        ax[0].annotate(r.stasiun, (r.s_sumbu_km, r.amp_m), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax[0].set_ylabel("Amplitudo M2 (m)"); ax[0].legend(fontsize=7)
    ax[1].plot(m.s_km, m.pha_unwrap, "k", label="TPXO10")
    phf = np.degrees(np.unwrap(np.angle(np.conj(zfit)))); ax[1].plot(m.s_km, phf - phf[0], "r--", label="fit 2 gelombang")
    lam_t = np.sqrt(G * m.H_m.mean()) * T_M2_S / 1000
    ax[1].plot(m.s_km, 360 * m.s_km / lam_t, ":", color="gray", label=f"progresif murni, H rata-rata ({lam_t:.0f} km)")
    ax[1].set_ylabel("Fase M2 relatif (°)"); ax[1].legend(fontsize=7)
    ax[2].plot(m.s_km, m.eta_plus, color="tab:red", label="η+ (dari utara)")
    ax[2].plot(m.s_km, m.eta_minus, color="tab:blue", label="η− (dari selatan/pantulan)")
    ax[2].set_ylabel("Amplitudo (m)"); ax[2].legend(fontsize=7)
    ax[3].plot(m.s_km, m.r, "k", label="r = |η−|/|η+|")
    ax[3].axhline(1, ls=":", color="tab:orange"); ax[3].set_ylabel("r"); ax[3].set_ylim(0, 2.2)
    a2 = ax[3].twinx(); a2.plot(m.s_km, m.dphi_lipat, color="tab:green", lw=0.8, label="beda fase elevasi–arus")
    a2.axhline(90, ls=":", color="tab:green"); a2.set_ylim(0, 100); a2.set_ylabel("Beda fase (°)", color="tab:green")
    ax[3].legend(loc="upper left", fontsize=7); a2.legend(loc="upper center", fontsize=7)
    for x in ax:
        x.axvline(sD, color="purple", lw=0.8, ls="--"); x.grid(alpha=0.3)
        for s0 in (300, 600):
            x.axvline(s0, color="gray", lw=0.5)
    ax[0].text(sD, ax[0].get_ylim()[1], " Dumai", color="purple", fontsize=8, va="top")
    ax[3].set_xlabel("Jarak sepanjang sumbu dari mulut utara (km)")
    ax[0].set_title("Uji klaim: gelombang progresif atau berdiri? (M2, TPXO10 + stasiun)")
    fig.savefig(os.path.join(a.out, "fig_klaim_gelombang.png"), bbox_inches="tight"); plt.close(fig)

    pd.set_option("display.width", 200)
    print(bukti.round(2).to_string(index=False)); print(); print(pv.to_string(index=False))
    print(f"\nOutput: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
