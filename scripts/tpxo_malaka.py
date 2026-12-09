#!/usr/bin/env python3
"""
tpxo_malaka.py - Kelompok 12 Tugas Besar OSPAN (Selat Malaka)

Mengolah TPXO10-atlas v2 (netCDF, 1/30 derajat) untuk:
  1. Memotong domain Selat Malaka -> tpxo10_malaka_subset.nc (kecil, aman untuk repo)
  2. Peta amplitudo & fase elevasi, arus pasut maksimum (U_hat), S = log10(h/U_hat^3), form factor F
  3. Profil sepanjang sumbu selat: amplitudo, fase, beda fase elevasi-arus,
     dekomposisi gelombang datang eta+- = 1/2 (eta +- U/sqrt(gH)) dan rasio r = |eta-|/|eta+|
  4. Fit model dua gelombang teredam ke profil elevasi TPXO
  5. Nilai TPXO di lokasi stasiun pasut (untuk dibandingkan dengan UTide)

Pemakaian (Windows, dari folder skrip):
  python tpxo_malaka.py --tpxo "C:/Users/FIANDY/Downloads/TPXO10_atlas_v2_nc-selected" --out hasil_tpxo
  atau, tanpa file global (memakai subset hasil run pertama):
  python tpxo_malaka.py --subset hasil_tpxo/tpxo10_malaka_subset.nc --out hasil_tpxo

Paket: numpy, pandas, matplotlib, netCDF4   (pip install numpy pandas matplotlib netCDF4)

Konvensi TPXO: eta(t) = Re[h * exp(i*omega*t)], fase lag G = atan2(-Im, Re) (derajat, Greenwich).
Satuan file: elevasi mm, transpor cm^2/s. Skrip mengubah ke m dan m^2/s.
"""
import argparse
import os

import numpy as np
import pandas as pd
import netCDF4
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- pengaturan
LON0, LON1, LAT0, LAT1 = 95.0, 106.0, -1.5, 8.5          # domain potong
CONS = ["m2", "s2", "k1", "o1"]
PERIOD_H = {"m2": 12.4206012, "s2": 12.0, "k1": 23.9344696, "o1": 25.8193417}
G = 9.81

# Sumbu selat (garis tengah perkiraan, barat laut -> tenggara). Dicek otomatis: titik darat dilaporkan.
AXIS = [(97.9, 5.9), (98.8, 4.9), (99.7, 4.0), (100.5, 3.1), (101.2, 2.5),
        (102.0, 2.05), (102.8, 1.6), (103.4, 1.3), (103.8, 1.17), (104.3, 1.22)]
DS_KM = 5.0            # jarak sampel sepanjang sumbu
HALF_WIDTH_KM = 20.0   # lebar setengah penampang yang dirata-rata (titik basah saja)

# Koordinat stasiun dari metadata UHSLC (meta.geojson, diakses 9 Des 2026).
# Dumai tidak ada di UHSLC: hanya titik TPXO (tanpa observasi) untuk rekomendasi Pelindo.
STATIONS = {
    "Ko Taphao Noi": (98.425, 7.8317), "Langkawi": (99.76286, 6.43049), "Penang": (100.3467, 5.4217),
    "Lumut": (100.6133, 4.24), "Kelang": (101.3583, 3.05), "Keling": (102.1533, 2.215),
    "Kukup": (103.4433, 1.325), "Tanjong Pagar": (103.8533, 1.2617), "Dumai (TPXO saja)": (101.45, 1.69),
}


# ---------------------------------------------------------------- baca & potong
def index_range(coord, a, b, pad=1):
    i = np.where((coord >= a) & (coord <= b))[0]
    return max(i[0] - pad, 0), min(i[-1] + pad + 1, len(coord))


def read_block(nc, var, sx, sy):
    """Baca var[nx, ny] pada potongan, kembalikan array [ny, nx] float (masked -> 0)."""
    a = nc.variables[var][sx[0]:sx[1], sy[0]:sy[1]]
    return np.ma.filled(np.ma.asarray(a, dtype=float), 0.0).T


def stagger_to_z(arr, coord_stag, coord_z, axis):
    """Rata-rata dua titik tetangga grid-C ke titik Z (axis=1: bujur, axis=0: lintang)."""
    d = coord_z[1] - coord_z[0]
    west_first = np.isclose(coord_stag[0], coord_z[0] - d / 2) or coord_stag[0] < coord_z[0]
    if axis == 1:
        nxt = np.roll(arr, -1, axis=1) if west_first else np.roll(arr, 1, axis=1)
    else:
        nxt = np.roll(arr, -1, axis=0) if west_first else np.roll(arr, 1, axis=0)
    both = (arr != 0) & (nxt != 0)
    out = np.where(both, 0.5 * (arr + nxt), arr + nxt)   # di tepi darat pakai yang basah saja
    return out


def load_subset(tpxo_dir):
    gname = os.path.join(tpxo_dir, "grid_tpxo10atlas_v2.nc")
    with netCDF4.Dataset(gname) as g:
        lon_z, lat_z = g["lon_z"][:].data, g["lat_z"][:].data
        lon_u, lat_v = g["lon_u"][:].data, g["lat_v"][:].data
        sx = index_range(lon_z, LON0, LON1)
        sy = index_range(lat_z, LAT0, LAT1)
        hz = read_block(g, "hz", sx, sy)
    lon = lon_z[sx[0]:sx[1]]
    lat = lat_z[sy[0]:sy[1]]
    print(f"Domain: {lon[0]:.3f}-{lon[-1]:.3f} BT, {lat[0]:.3f}-{lat[-1]:.3f} LU, grid {hz.shape}")
    print(f"Offset grid-C: lon_u[0]-lon_z[0] = {lon_u[0]-lon_z[0]:+.4f}, lat_v[0]-lat_z[0] = {lat_v[0]-lat_z[0]:+.4f}")
    data = {}
    for c in CONS:
        with netCDF4.Dataset(os.path.join(tpxo_dir, f"h_{c}_tpxo10_atlas_30_v2.nc")) as f:
            h = (read_block(f, "hRe", sx, sy) + 1j * read_block(f, "hIm", sx, sy)) / 1000.0     # m
        with netCDF4.Dataset(os.path.join(tpxo_dir, f"u_{c}_tpxo10_atlas_30_v2.nc")) as f:
            U = (read_block(f, "uRe", sx, sy) + 1j * read_block(f, "uIm", sx, sy)) / 1e4         # m2/s
            V = (read_block(f, "vRe", sx, sy) + 1j * read_block(f, "vIm", sx, sy)) / 1e4
        U = stagger_to_z(U, lon_u, lon_z, axis=1)
        V = stagger_to_z(V, lat_v, lat_z, axis=0)
        data[c] = dict(h=h, U=U, V=V)
        print(f"  {c.upper()} dibaca")
    return lon, lat, hz, data


def load_from_subset(path):
    """Baca ulang tpxo10_malaka_subset.nc (hasil run sebelumnya) tanpa file TPXO global."""
    with netCDF4.Dataset(path) as n:
        lon, lat, hz = n["lon"][:].data, n["lat"][:].data, np.ma.filled(n["hz"][:], 0.0).astype(float)
        data = {c: {k: np.ma.filled(n[f"{k}_re_{c}"][:], 0.0) + 1j * np.ma.filled(n[f"{k}_im_{c}"][:], 0.0)
                    for k in ("h", "U", "V")} for c in CONS}
    print(f"Subset dibaca: {path}, grid {hz.shape}")
    return lon, lat, hz, data


def save_subset(path, lon, lat, hz, data):
    with netCDF4.Dataset(path, "w") as n:
        n.title = "TPXO10-atlas v2 dipotong untuk Selat Malaka (Kelompok 12 OSPAN)"
        n.source = "TPXO10-atlas v2 netCDF 1/30 deg (Egbert & Erofeeva, OSU); grid_tpxo10atlas_v2.nc, h_*/u_*_tpxo10_atlas_30_v2.nc"
        n.convention = "eta = Re[h exp(i w t)]; phase lag = atan2(-Im, Re); U,V dipindah ke titik Z (rata-rata grid-C)"
        n.createDimension("lat", len(lat)); n.createDimension("lon", len(lon))
        n.createVariable("lon", "f8", ("lon",))[:] = lon
        n.createVariable("lat", "f8", ("lat",))[:] = lat
        v = n.createVariable("hz", "f4", ("lat", "lon")); v[:] = hz; v.units = "m"
        for c, d in data.items():
            for k, unit in (("h", "m"), ("U", "m2 s-1"), ("V", "m2 s-1")):
                for part, fn in (("re", np.real), ("im", np.imag)):
                    v = n.createVariable(f"{k}_{part}_{c}", "f4", ("lat", "lon"), zlib=True)
                    v[:] = fn(d[k]); v.units = unit


# ---------------------------------------------------------------- turunan
def amp_phase(z):
    return np.abs(z), np.mod(np.degrees(np.arctan2(-np.imag(z), np.real(z))), 360.0)


def max_speed(u, v, n=48):
    """Kecepatan maksimum elips arus (U_hat) dari amplitudo kompleks u, v (m/s)."""
    tt = np.linspace(0, 2 * np.pi, n, endpoint=False)
    best = np.zeros(u.shape)
    for t in tt:
        e = np.exp(1j * t)
        s = np.hypot(np.real(u * e), np.real(v * e))
        best = np.maximum(best, s)
    return best


def derived_fields(hz, data):
    wet = hz > 0
    out = {}
    for c, d in data.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.where(wet, d["U"] / hz, 0)
            v = np.where(wet, d["V"] / hz, 0)
        amp, ph = amp_phase(d["h"])
        out[c] = dict(amp=np.where(wet, amp, np.nan), pha=np.where(wet, ph, np.nan),
                      uhat=np.where(wet, max_speed(u, v), np.nan))
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.log10(hz / out["m2"]["uhat"] ** 3)
        F = (out["k1"]["amp"] + out["o1"]["amp"]) / (out["m2"]["amp"] + out["s2"]["amp"])
    S[~wet] = np.nan
    return out, S, F


# ---------------------------------------------------------------- sumbu selat
def km_xy(lon, lat, lon0, lat0):
    return (lon - lon0) * 111.32 * np.cos(np.radians(lat0)), (lat - lat0) * 110.57


def build_axis():
    pts = np.array(AXIS)
    seg = []
    for (a, b) in zip(pts[:-1], pts[1:]):
        dx, dy = km_xy(b[0], b[1], a[0], a[1])
        L = np.hypot(dx, dy)
        n = max(int(L // DS_KM), 1)
        for k in range(n):
            f = k / n
            seg.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), dx / L, dy / L))
    seg.append((pts[-1][0], pts[-1][1], seg[-1][2], seg[-1][3]))
    seg = np.array(seg)
    s = np.zeros(len(seg))
    for i in range(1, len(seg)):
        dx, dy = km_xy(seg[i, 0], seg[i, 1], seg[i - 1, 0], seg[i - 1, 1])
        s[i] = s[i - 1] + np.hypot(dx, dy)
    return seg, s


def nearest_idx(lon, lat, x, y):
    return int(np.argmin(np.abs(lat - y))), int(np.argmin(np.abs(lon - x)))


def section_mean(lon, lat, hz, fields, x, y, ex, ey):
    """Rata-rata titik basah sepanjang garis tegak lurus sumbu (+-HALF_WIDTH_KM)."""
    nx_, ny_ = -ey, ex                      # arah tegak lurus (km)
    vals = {k: [] for k in fields}; deps = []
    for w in np.linspace(-HALF_WIDTH_KM, HALF_WIDTH_KM, 17):
        px = x + w * nx_ / (111.32 * np.cos(np.radians(y)))
        py = y + w * ny_ / 110.57
        j, i = nearest_idx(lon, lat, px, py)
        if hz[j, i] > 0:
            deps.append(hz[j, i])
            for k, f in fields.items():
                vals[k].append(f[j, i])
    if not deps:
        return None
    return float(np.mean(deps)), {k: np.mean(v) for k, v in vals.items()}


def along_axis(lon, lat, hz, data):
    seg, s = build_axis()
    rows = []
    for c, d in data.items():
        for (x, y, ex, ey), si in zip(seg, s):
            Ua = d["U"] * ex + d["V"] * ey          # transpor sejajar sumbu (positif ke tenggara)
            r_ = section_mean(lon, lat, hz, {"h": d["h"], "Ua": Ua}, x, y, ex, ey)
            if r_ is None:
                continue
            H, m = r_
            c0 = np.sqrt(G * H)
            ep = 0.5 * (m["h"] + m["Ua"] / c0)
            em = 0.5 * (m["h"] - m["Ua"] / c0)
            a_h, p_h = amp_phase(m["h"]); a_u, p_u = amp_phase(m["Ua"])
            dphi = (p_h - p_u + 180) % 360 - 180
            rows.append(dict(con=c, s_km=si, lon=x, lat=y, H_m=H, amp_m=a_h, pha_deg=p_h,
                             Ua_amp_m2s=a_u, Ua_pha_deg=p_u, dphi_elev_arus=dphi,
                             dphi_lipat=min(abs(dphi), 180 - abs(dphi)),
                             eta_plus=abs(ep), eta_minus=abs(em),
                             r=abs(em) / abs(ep) if abs(ep) > 0 else np.nan,
                             h_re=m["h"].real, h_im=m["h"].imag))
    df = pd.DataFrame(rows)
    # fase terurut (unwrap) relatif titik pertama
    df["pha_unwrap"] = np.nan
    for c in CONS:
        k = df.con == c
        p = np.degrees(np.unwrap(np.radians(df.loc[k, "pha_deg"].values)))
        df.loc[k, "pha_unwrap"] = p - p[0]
    land = len(seg) - len(df) // len(CONS)
    if land:
        print(f"  Peringatan: {land} titik sumbu tanpa titik basah - geser AXIS bila perlu")
    return df


# ---------------------------------------------------------------- fit dua gelombang
def fit_two_wave(df):
    res = []
    for c in CONS:
        d = df[df.con == c]
        s = d.s_km.values; L = s.max()
        z = d.h_re.values + 1j * d.h_im.values
        best = None
        for lam in np.arange(400, 3000, 10):
            k = 2 * np.pi / lam
            for efold in np.r_[np.arange(100, 1000, 20), 1e6]:
                mu = 1 / efold
                A = np.exp(-(mu + 1j * k) * s)
                B = np.exp((mu + 1j * k) * (s - L))
                M = np.c_[A, B]
                coef, *_ = np.linalg.lstsq(M, z, rcond=None)
                rms = np.sqrt(np.mean(np.abs(M @ coef - z) ** 2))
                if best is None or rms < best[0]:
                    best = (rms, lam, efold, coef)
        rms, lam, efold, coef = best
        res.append(dict(con=c, lambda_km=lam, efold_km=efold if efold < 1e5 else np.inf,
                        amp_dari_utara_m=abs(coef[0]), amp_dari_selatan_m=abs(coef[1]),
                        rasio_selatan_utara=abs(coef[1]) / abs(coef[0]),
                        rms_m=rms, amp_rata_m=np.mean(np.abs(z))))
    return pd.DataFrame(res)


# ---------------------------------------------------------------- stasiun
def at_stations(lon, lat, hz, fields_amp):
    rows = []
    for name, (x, y) in STATIONS.items():
        j, i = nearest_idx(lon, lat, x, y)
        # cari titik basah terdekat (radius 5 sel)
        best = None
        for dj in range(-5, 6):
            for di in range(-5, 6):
                jj, ii = j + dj, i + di
                if 0 <= jj < hz.shape[0] and 0 <= ii < hz.shape[1] and hz[jj, ii] > 0:
                    dist = dj * dj + di * di
                    if best is None or dist < best[0]:
                        best = (dist, jj, ii)
        if best is None:
            continue
        _, jj, ii = best
        row = dict(stasiun=name, lon_tpxo=lon[ii], lat_tpxo=lat[jj], H_m=hz[jj, ii])
        for c, f in fields_amp.items():
            row[f"{c}_amp_m"] = f["amp"][jj, ii]
            row[f"{c}_pha_deg"] = f["pha"][jj, ii]
        row["m2_uhat_ms"] = fields_amp["m2"]["uhat"][jj, ii]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- gambar
def figures(out, lon, lat, hz, F_, S, F, df, st):
    LON, LAT = np.meshgrid(lon, lat)
    land = np.where(hz > 0, np.nan, 1.0)

    def base(ax):
        ax.contourf(LON, LAT, land, levels=[0.5, 1.5], colors=["#d9d6cf"])
        ax.set_xlim(LON0, LON1); ax.set_ylim(LAT0, LAT1); ax.set_aspect("equal")
        ax.plot(df[df.con == "m2"].lon, df[df.con == "m2"].lat, "k--", lw=0.8)
        ax.plot(st.lon_tpxo, st.lat_tpxo, "o", ms=4, mfc="w", mec="k")
        for _, r in st.iterrows():
            ax.text(r.lon_tpxo + 0.12, r.lat_tpxo, r.stasiun, fontsize=7)

    # 1. ko-pasut M2
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=160)
    base(ax)
    im = ax.pcolormesh(LON, LAT, F_["m2"]["amp"], shading="auto", cmap="viridis")
    cs = ax.contour(LON, LAT, F_["m2"]["pha"], levels=np.arange(0, 360, 30), colors="w", linewidths=0.7)
    ax.clabel(cs, fmt="%d°", fontsize=6)
    plt.colorbar(im, ax=ax, label="Amplitudo M2 (m)")
    ax.set_title("M2 TPXO10-atlas v2: amplitudo (warna) dan fase lag (kontur, 30°)")
    fig.savefig(os.path.join(out, "fig1_cotidal_m2.png"), bbox_inches="tight"); plt.close(fig)

    # 2. U_hat dan S
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5), dpi=160)
    base(axs[0])
    im = axs[0].pcolormesh(LON, LAT, F_["m2"]["uhat"], shading="auto", cmap="magma_r", vmax=1.5)
    plt.colorbar(im, ax=axs[0], label="Û M2 (m/s)"); axs[0].set_title("Arus pasut maksimum M2")
    base(axs[1])
    im = axs[1].pcolormesh(LON, LAT, S, shading="auto", cmap="RdBu", vmin=1, vmax=4.4)
    axs[1].contour(LON, LAT, S, levels=[2.5, 2.7, 3.0], colors=["k", "k", "k"],
                   linestyles=[":", "-", ":"], linewidths=[0.6, 1.2, 0.6])
    plt.colorbar(im, ax=axs[1], label="S = log10(h/Û³)")
    axs[1].set_title("Teraduk (S < 2,7) vs berlapis (S > 2,7); garis titik 2,5 & 3,0")
    fig.savefig(os.path.join(out, "fig2_uhat_simpson_hunter.png"), bbox_inches="tight"); plt.close(fig)

    # 3. profil sepanjang sumbu
    fig, ax = plt.subplots(4, 1, figsize=(8, 10), dpi=160, sharex=True)
    for c, col in zip(CONS, ["k", "tab:gray", "tab:blue", "tab:cyan"]):
        d = df[df.con == c]
        ax[0].plot(d.s_km, d.amp_m, color=col, label=c.upper())
    ax[0].set_ylabel("Amplitudo (m)"); ax[0].legend(ncol=4, fontsize=8)
    d = df[df.con == "m2"]
    Hm = d.H_m.mean(); lam = np.sqrt(G * Hm) * PERIOD_H["m2"] * 3.6
    ax[1].plot(d.s_km, d.pha_unwrap, "k", label="TPXO M2")
    ax[1].plot(d.s_km, 360 * d.s_km / lam, "r--", label=f"progresif murni (H rata-rata {Hm:.0f} m)")
    dk = df[df.con == "k1"]
    ax[1].plot(dk.s_km, dk.pha_unwrap, color="tab:blue", label="TPXO K1")
    ax[1].set_ylabel("Fase relatif (°)"); ax[1].legend(fontsize=8)
    ax[2].plot(d.s_km, d.dphi_lipat, "k"); ax[2].axhline(90, ls=":", color="tab:orange")
    ax[2].set_ylabel("Beda fase\nelevasi–arus (°)"); ax[2].set_ylim(-5, 95)
    for c, col in (("m2", "k"), ("k1", "tab:blue")):
        dd = df[df.con == c]
        ax[3].plot(dd.s_km, dd.r, color=col, label=c.upper())
    ax[3].axhline(1, ls=":", color="tab:orange")
    ax[3].set_ylabel("r = |η−|/|η+|"); ax[3].set_xlabel("Jarak sepanjang sumbu dari mulut utara (km)")
    ax[3].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].set_title("Profil sepanjang Selat Malaka (TPXO10-atlas v2)")
    fig.savefig(os.path.join(out, "fig3_profil_sumbu.png"), bbox_inches="tight"); plt.close(fig)

    # 4. form factor
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=160)
    base(ax)
    im = ax.pcolormesh(LON, LAT, F, shading="auto", cmap="PuOr_r", vmin=0, vmax=1.5)
    ax.contour(LON, LAT, F, levels=[0.25, 1.5], colors="k", linewidths=0.8)
    plt.colorbar(im, ax=ax, label="F = (K1+O1)/(M2+S2)")
    ax.set_title("Bilangan Formzahl (kontur 0,25 dan 1,5)")
    fig.savefig(os.path.join(out, "fig4_formzahl.png"), bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- utama
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tpxo", help="folder berisi file TPXO10 atlas v2 .nc")
    ap.add_argument("--subset", help="pakai tpxo10_malaka_subset.nc yang sudah ada (tidak perlu file global)")
    ap.add_argument("--out", default="hasil_tpxo")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.subset:
        lon, lat, hz, data = load_from_subset(a.subset)
    else:
        if not a.tpxo:
            raise SystemExit("Isi --tpxo (folder TPXO global) atau --subset (file subset)")
        lon, lat, hz, data = load_subset(a.tpxo)
        save_subset(os.path.join(a.out, "tpxo10_malaka_subset.nc"), lon, lat, hz, data)

    F_, S, F = derived_fields(hz, data)
    df = along_axis(lon, lat, hz, data)
    df.to_csv(os.path.join(a.out, "profil_sumbu.csv"), index=False)
    fit = fit_two_wave(df)
    fit.to_csv(os.path.join(a.out, "fit_dua_gelombang.csv"), index=False)
    st = at_stations(lon, lat, hz, F_)
    st.to_csv(os.path.join(a.out, "stasiun_tpxo.csv"), index=False)
    figures(a.out, lon, lat, hz, F_, S, F, df, st)

    # ringkasan untuk tabel "prediksi vs hasil"
    d = df[df.con == "m2"]; L = d.s_km.max(); Hm = d.H_m.mean()
    q = lambda frac0, frac1: d[(d.s_km >= frac0 * L) & (d.s_km <= frac1 * L)]
    lam = np.sqrt(G * Hm) * PERIOD_H["m2"] * 3.6
    LON2, LAT2 = np.meshgrid(lon, lat)
    south = (LAT2 < 2.5) & (LON2 > 101) & (LON2 < 103.6) & (hz > 0) & np.isfinite(S)
    north = (LAT2 > 4.0) & (LAT2 < 6.5) & (LON2 < 100.5) & (LON2 > 97.5) & (hz > 0) & np.isfinite(S)
    print("\n=== RINGKASAN (bandingkan dengan prediksi H3) ===")
    print(f"Panjang sumbu: {L:.0f} km; kedalaman rata-rata sumbu: {Hm:.1f} m")
    print(f"lambda M2 dari H rata-rata: {lam:.0f} km  (L/lambda = {L/lam:.2f})")
    for name, (f0, f1) in {"utara (0-25%)": (0, .25), "tengah (35-65%)": (.35, .65), "selatan (75-100%)": (.75, 1)}.items():
        x = q(f0, f1)
        grad = np.polyfit(x.s_km, x.pha_unwrap, 1)[0] * 100
        print(f"  {name:18s} gradien fase {grad:6.1f} °/100 km | r median {x.r.median():.2f} | "
              f"beda fase elev-arus median {x.dphi_lipat.median():.0f}°")
    print(f"Û M2 maksimum di sumbu: {F_['m2']['uhat'][hz > 0].max():.2f} m/s (domain)")
    print(f"S selatan (lat<2.5, lon>101): median {np.nanmedian(S[south]):.2f}; "
          f"S utara (lat>4, lon<100.5): median {np.nanmedian(S[north]):.2f}")
    print("Fit dua gelombang:\n", fit.round(3).to_string(index=False))
    print("Stasiun:\n", st.round(3).to_string(index=False))
    print(f"\nSemua output di: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
