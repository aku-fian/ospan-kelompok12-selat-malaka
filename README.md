# Sirkulasi pasut Selat Malaka – Kelompok 12 OSPAN

Tugas Besar Oseanografi Pantai, Kasus 12 (Selat Malaka). Dashboard: buka `index.html` lewat GitHub Pages:
`https://<nama-akun>.github.io/<nama-repo>/`

Semua angka di dashboard dibaca langsung dari file CSV di folder `data/`. Tidak ada angka yang diketik tangan.

## Struktur

```
index.html                 dashboard 8 panel (Plotly + PapaParse, membaca data/*.csv)
data/raw/uhslc/            data muka laut jam-an UHSLC (mentah, dikompres .csv.gz) + stasiun_config.csv
data/hasil_stasiun/        keluaran scripts/stasiun_utide.py
data/hasil_tpxo/           keluaran scripts/tpxo_malaka.py
data/hasil_klaim/          keluaran scripts/uji_klaim_gelombang.py
figures/                   gambar statis (PNG) untuk ringkasan teknis
scripts/                   kode pengolahan
```

## Menjalankan ulang

```bash
pip install numpy pandas scipy matplotlib netCDF4 utide
# 1. TPXO: perlu file TPXO10-atlas v2 global (registrasi di OSU; tidak disebarkan ulang di repo ini)
python scripts/tpxo_malaka.py --tpxo "<folder TPXO10_atlas_v2>" --out data/hasil_tpxo
#    jalankan berikutnya cukup dari subset yang dihasilkan langkah di atas:
#    python scripts/tpxo_malaka.py --subset data/hasil_tpxo/tpxo10_malaka_subset.nc --out data/hasil_tpxo
# 2. Stasiun pasut (UTide per tahun, 2007–2012)
python scripts/stasiun_utide.py --config data/raw/uhslc/stasiun_config.csv --tpxo-dir data/hasil_tpxo \
       --out data/hasil_stasiun --mulai 2007-01-01 --akhir "2012-12-31 23:00" --prediksi-stasiun Keling
# 3. Uji klaim (dekomposisi eta+-, fit dua gelombang, prediksi vs hasil)
python scripts/uji_klaim_gelombang.py --tpxo-dir data/hasil_tpxo --stasiun-dir data/hasil_stasiun --out data/hasil_klaim
```

Catatan metode: UTide dijalankan per tahun kalender lalu dirata-rata vektor. Menjalankan 3 tahun atau lebih sekaligus membuat kebutuhan memori UTide melonjak (sekitar 5,7 GB untuk 3 tahun). Ketidakpastian = simpangan baku antartahun.

## Metadata data

| ID | Produk | Versi / ID | Domain | Periode dipakai | Diunduh |
|---|---|---|---|---|---|
| D1 | UHSLC hourly sea level, Research Quality | stasiun 148 Ko Taphao Noi, 142 Langkawi, 144 Penang, 143 Lumut, 140 Kelang, 141 Keling, 325 Kukup, 699 Tanjong Pagar (versi "a") | titik stasiun (koordinat dari UHSLC meta.geojson) | 2007–2012 | 7 & 9 Des 2026 |
| D2 | TPXO10-atlas v2, netCDF 1/30° | h_/u_ m2, s2, k1, o1 + grid_tpxo10atlas_v2 | dipotong 95–106° BT, 1,5° LS–8,5° LU | konstanta harmonik | 7 Des 2026 |
| D3 | CMEMS SLA L4 DUACS NRT 0,125° harian | cmems_obs-sl_glo_phy-ssh_nrt_allsat-l4-duacs-0.125deg_P1D | *isi* | *isi* | 9 Des 2026 |
| D4 | CMEMS OSTIA SST L4 NRT | METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2 | *isi* | *isi* | 9 Des 2026 |
| D7 | ERA5 single levels, 6-jam | u10, v10, msl | 94,25–105,5° BT, 0,5–7,25° LU | *isi* | *isi* |
| D8 | BATNAS v1.5 (BIG) | 6 tile 095E–110E, 05S–10N | *isi* | – | 9 Des 2026 |

Data UHSLC Malaysia banyak kosong pada 2019–2021, sehingga periode bersama yang lengkap untuk 8 stasiun adalah 2007–2012.

## Status panel

1 Peta · 2 Harmonik stasiun · 3 Validasi TPXO · 4 Profil M2 · 5 Dekomposisi η± · 6 Prediksi vs hasil · 7 Uji klaim · 8 Muka laut musiman: **selesai**.
Belum: SST/front, SLA satelit, angin ERA5, rekomendasi Pelindo.

## Referensi data

- University of Hawaii Sea Level Center (UHSLC), Research Quality Data Set.
- Egbert, G. D., & Erofeeva, S. Y. (2002). Efficient inverse modeling of barotropic ocean tides. *Journal of Atmospheric and Oceanic Technology*, 19(2), 183–204. (Dasar model TPXO.)
- Codiga, D. L. (2011). Unified Tidal Analysis and Prediction Using the UTide Matlab Functions. GSO Technical Report 2011-01, University of Rhode Island. (UTide; versi Python: paket `utide`.)
