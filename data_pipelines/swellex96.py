"""Preprocess SWellEx-96 Event S5 multi-array data (VLA, TLA, HLA-N, HLA-S), CTDs, GPS, and bathymetry."""

from __future__ import annotations

import gzip
import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

T49_13_FREQS = np.array(
    [49.0, 64.0, 79.0, 94.0, 112.0, 130.0, 148.0, 166.0, 201.0, 235.0, 283.0, 338.0, 388.0],
    dtype=np.float64,
)

# Official SWellEx-96 3-layer geoacoustic baseline (swellex96.ucsd.edu/environment.htm)
SWELLEX_GEO_TRUTH = {
    "h_sed": 23.5,
    "c_sed_top": 1572.368,
    "c_sed_bot": 1593.016,
    "rho_sed": 1.76,
    "alpha_sed": 0.20,
    "h_mud": 800.0,
    "c_mud_top": 1881.0,
    "c_mud_bot": 3245.0,
    "rho_mud": 2.06,
    "alpha_mud": 0.06,
    "c_base": 5200.0,
    "rho_base": 2.66,
    "alpha_base": 0.02,
}

ARRAY_COORDS = {
    "vla": (32.0 + 40.254 / 60.0, -(117.0 + 21.620 / 60.0)),
    "tla": (32.0 + 40.222 / 60.0, -(117.0 + 21.542 / 60.0)),
    "hlan": (32.0 + 39.240 / 60.0, -(117.0 + 21.720 / 60.0)),
    "hlas": (32.0 + 37.660 / 60.0, -(117.0 + 21.410 / 60.0)),
}


def read_sio_header_and_data(path: Path, max_samples: Optional[int] = None) -> Tuple[Dict, np.ndarray]:
    """Read SWellEx-96 .sio or .sio.gz file matching sioread.m binary specification."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        hdr_head = f.read(32)
        id_b, nr_b, rl_b, nc_b, sl_b, f0_b, np_b, bs_b = struct.unpack(">8i", hdr_head)
        if bs_b == 32677:
            endian = ">"
            id_num, nr, rl, nc, sl, f0, np_pts, bs = id_b, nr_b, rl_b, nc_b, sl_b, f0_b, np_b, bs_b
        else:
            id_l, nr_l, rl_l, nc_l, sl_l, f0_l, np_l, bs_l = struct.unpack("<8i", hdr_head)
            if bs_l != 32677:
                raise ValueError(f"Invalid SIO byte-swap constant in {path}: big={bs_b}, little={bs_l}")
            endian = "<"
            id_num, nr, rl, nc, sl, f0, np_pts, bs = id_l, nr_l, rl_l, nc_l, sl_l, f0_l, np_l, bs_l

        # Advance to end of record 0 (header record is rl bytes long)
        if rl > 32:
            f.read(rl - 32)

        ptrec = rl // sl
        rechan = math.ceil(nr / nc)
        n_total_rec_pts = rechan * ptrec
        dtype_np = np.dtype(f"{endian}{'i2' if sl == 2 else 'f4'}")

        if max_samples is not None:
            rechan_read = min(rechan, math.ceil(max_samples / ptrec))
            n_keep = min(max_samples, np_pts)
        else:
            rechan_read = rechan
            n_keep = np_pts

        # Read interleaved channel records sequentially -> fast and minimal seek overhead
        # Total bytes to read = rechan_read * nc * rl
        n_bytes = rechan_read * nc * rl
        raw_bytes = f.read(n_bytes)
        arr = np.frombuffer(raw_bytes, dtype=dtype_np).astype(np.float32)
        # Reshape into (rechan_read, nc, ptrec) -> transpose to (nc, rechan_read * ptrec)
        actual_rechan = len(arr) // (nc * ptrec)
        arr = arr[: actual_rechan * nc * ptrec].reshape(actual_rechan, nc, ptrec)
        data = arr.transpose(1, 0, 2).reshape(nc, actual_rechan * ptrec)[:, :n_keep]

    meta = {"id": id_num, "nr": nr, "rl": rl, "nc": nc, "sl": sl, "np": np_pts, "ptrec": ptrec}
    return meta, data


def load_swellex96_ctds(ctd_dir: Path, z_max: float = 220.0) -> Dict[str, np.ndarray]:
    """Load all 51 CTD casts, hold out i9605.prn as truth, compute EOF basis from other 50."""
    files = sorted(ctd_dir.glob("i96*.prn"))
    z_grid = np.arange(0.0, z_max + 0.01, 0.5, dtype=np.float64)
    truth_ssp = None
    train_ssps = []

    for fp in files:
        arr = np.loadtxt(fp)
        z_raw, c_raw = arr[:, 0], arr[:, 3]
        c_interp = np.interp(z_grid, z_raw, c_raw)
        if fp.name.lower() == "i9605.prn":
            truth_ssp = c_interp
        else:
            train_ssps.append(c_interp)

    assert truth_ssp is not None, "i9605.prn not found in CTD dir"
    mat = np.stack(train_ssps, axis=0)  # (50, N_z)
    c_bg = np.mean(mat, axis=0)
    centered = mat - c_bg[None, :]
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    eof_stds = s_vals[:4] / math.sqrt(max(mat.shape[0] - 1, 1))
    eof_basis = vt[:4]  # (4, N_z)
    return {
        "z_eof": z_grid,
        "c_bg": c_bg,
        "eof_basis": eof_basis,
        "eof_stds": eof_stds,
        "c_truth_i9605": truth_ssp,
        "all_train_ssps": mat,
    }


def load_array_positions(raw_dir: Path) -> Dict[str, Dict[str, np.ndarray]]:
    """Parse VLA, TLA, HLA-N, HLA-S element coordinates in array-local & geographical frames."""
    # 1. VLA: channel 1..21 in .sio is shallowest (94.125 m) -> deepest (212.25 m)
    # positions_vla.txt is listed deepest -> shallowest, so reverse it to match .sio channel order!
    vla_tbl = np.loadtxt(raw_dir / "positions_vla.txt")
    vla_depths_file_order = vla_tbl[::-1, 1].copy()  # 94.125 .. 212.25

    # 2. TLA: positions_tla.txt has 64 elements (#1 deepest=153m -> #64 shallowest=67.315m)
    # Processed 22-element subarray takes every 3rd element (1, 4, 7, ..., 64).
    tla_tbl = np.loadtxt(raw_dir / "positions_tla.txt")
    tla_sub = tla_tbl[0::3]  # 22 rows: elem 1, 4, 7, ..., 64
    assert len(tla_sub) == 22
    # Also compute cable arc-length from Element #1
    dx = tla_sub[:, 1] - tla_sub[0, 1]
    dy = tla_sub[:, 2] - tla_sub[0, 2]
    dz = tla_sub[:, 3] - tla_sub[0, 3]
    s_tla = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

    # 3. HLA North (27 els) and HLA South (28 els)
    hlan_tbl = np.loadtxt(raw_dir / "positions_hlanorth.txt", skiprows=1)
    hlas_tbl = np.loadtxt(raw_dir / "positions_hlasouth.txt", skiprows=1)

    return {
        "vla": {"depths_m": vla_depths_file_order},
        "tla": {
            "east_rel_m": tla_sub[:, 1],
            "north_rel_m": tla_sub[:, 2],
            "depths_m": tla_sub[:, 3],
            "s_along_m": s_tla,
            "bearing_deg": -68.3,
        },
        "hlan": {
            "north_rel_m": hlan_tbl[:, 1],
            "east_rel_m": hlan_tbl[:, 2],
            "depths_m": hlan_tbl[:, 3],
        },
        "hlas": {
            "north_rel_m": hlas_tbl[:, 1],
            "east_rel_m": hlas_tbl[:, 2],
            "depths_m": hlas_tbl[:, 3],
        },
    }


def _latlon_to_en_m(lat: np.ndarray, lon: np.ndarray, lat0: float | np.ndarray, lon0: float | np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Local tangent-plane East, North [m] relative to (lat0, lon0) with lon positive East."""
    r_earth = 6371000.0
    lat0_r = np.radians(lat0)
    north = np.radians(lat - lat0) * r_earth
    east = np.radians(lon - lon0) * r_earth * np.cos(lat0_r)
    return east, north


ARRAY_KNOWN_DEPTHS = {
    "vla": 216.5,
    "tla": 216.5,
    "hlan": 213.0,
    "hlas": 198.0,
}


def load_event_s5_track_and_bathy(raw_dir: Path) -> Dict[str, np.ndarray]:
    """Load Event S5 R/V Sproul GPS track (exact EventS5.txt timestamps + 1 min correction) and ETOPO2022 bathymetry."""
    # EventS5.txt columns: jday hh mm lat_deg lat_min lon_deg(W+) lon_min(W+)
    ev = np.loadtxt(raw_dir / "range" / "RangeEventS5" / "EventS5.txt")
    t_abs_min = ev[:, 0] * 1440.0 + ev[:, 1] * 60.0 + ev[:, 2] + 1.0  # +1 min per runS5.m
    t0_min = 131.0 * 1440.0 + 23.0 * 60.0 + 15.0  # J131 23:15 GMT start
    t_min = t_abs_min - t0_min
    lat_s = ev[:, 3] + ev[:, 4] / 60.0
    lon_s = -(ev[:, 5] + ev[:, 6] / 60.0)  # West is negative

    # Compute local East/North trajectory relative to VLA & ship heading unit vector
    vla_lat, vla_lon = ARRAY_COORDS["vla"]
    ship_e, ship_n = _latlon_to_en_m(lat_s, lon_s, vla_lat, vla_lon)
    de = np.gradient(ship_e, t_min * 60.0)
    dn = np.gradient(ship_n, t_min * 60.0)
    spd = np.maximum(np.hypot(de, dn), 1e-3)
    v_ship_e = de / spd
    v_ship_n = dn / spd

    # Load ETOPO2022 CSV for SWellEx-96
    etopo = pd.read_csv(raw_dir / "etopo2022_swellex96.csv", skiprows=[1])
    lats_u = np.sort(etopo["latitude"].unique())
    lons_u = np.sort(etopo["longitude"].unique())
    piv = etopo.pivot(index="latitude", columns="longitude", values="z").loc[lats_u, lons_u]
    depth_grid = -piv.values  # positive ocean depth [m]

    return {
        "t_min": t_min,
        "lat_s": lat_s,
        "lon_s": lon_s,
        "ship_e": ship_e,
        "ship_n": ship_n,
        "v_ship_e": v_ship_e,
        "v_ship_n": v_ship_n,
        "etopo_lats": lats_u,
        "etopo_lons": lons_u,
        "etopo_depth": depth_grid,
    }


def query_bathy_profile(
    track: Dict[str, np.ndarray],
    lat_src: float,
    lon_src: float,
    lat_arr: float,
    lon_arr: float,
    r_coords: np.ndarray,
    anchor_end_depth: Optional[float] = None,
) -> np.ndarray:
    """Bilinearly interpolate ETOPO2022 water depth H(r) along source->array geodesic."""
    from scipy.interpolate import RegularGridInterpolator

    interp = RegularGridInterpolator(
        (track["etopo_lats"], track["etopo_lons"]),
        track["etopo_depth"],
        bounds_error=False,
        fill_value=None,
    )
    e_arr, n_arr = _latlon_to_en_m(np.array([lat_arr]), np.array([lon_arr]), lat_src, lon_src)
    r_tot = float(math.hypot(e_arr[0], n_arr[0]))
    frac = np.clip(r_coords / max(r_tot, 1.0), 0.0, 1.0)
    lats_q = lat_src + frac * (lat_arr - lat_src)
    lons_q = lon_src + frac * (lon_arr - lon_src)
    pts = np.stack([lats_q, lons_q], axis=-1)
    h_prof = np.clip(interp(pts), 20.0, 500.0)
    if anchor_end_depth is not None:
        h_prof = h_prof + (anchor_end_depth - h_prof[-1])
    return np.clip(h_prof, 20.0, 500.0)


def extract_tone_csdms(
    data: np.ndarray,
    fs: float,
    t_offset_s: float,
    snapshot_times_s: np.ndarray,
    freqs: np.ndarray = T49_13_FREQS,
    win_sec: float = 24.0,
    subwin_sec: float = 6.0,
    doppler_search_hz: float = 1.1,
) -> Dict[str, np.ndarray]:
    """Extract Hermitian CSDMs, leading eigenvectors, and SNR for each snapshot & tone."""
    n_ch, n_pts = data.shape
    n_snap = len(snapshot_times_s)
    n_freq = len(freqs)

    sub_len = int(round(subwin_sec * fs))
    hop_len = sub_len // 2
    n_fft = 1 << int(math.ceil(math.log2(max(sub_len * 4, int(fs / 0.04)))))
    hann = np.hanning(sub_len).astype(np.float64)
    freq_axis = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    csdms = np.zeros((n_freq, n_snap, n_ch, n_ch), dtype=np.complex128)
    eigvecs = np.zeros((n_freq, n_snap, n_ch), dtype=np.complex128)
    eig_max = np.zeros((n_freq, n_snap), dtype=np.float64)
    snr_db = np.zeros((n_freq, n_snap), dtype=np.float64)
    peak_freqs = np.zeros((n_freq, n_snap), dtype=np.float64)

    for si, t_abs in enumerate(snapshot_times_s):
        t_rel = t_abs - t_offset_s
        if t_rel < win_sec * 0.4 or (t_rel + win_sec * 0.4) * fs > n_pts:
            continue
        i0 = max(0, int(round((t_rel - 0.5 * win_sec) * fs)))
        i1 = min(n_pts, int(round((t_rel + 0.5 * win_sec) * fs)))
        seg = data[:, i0:i1]
        if seg.shape[1] < sub_len:
            continue

        starts = range(0, seg.shape[1] - sub_len + 1, hop_len)
        specs = []
        for st in starts:
            w_seg = seg[:, st : st + sub_len] * hann[None, :]
            specs.append(np.fft.rfft(w_seg, n=n_fft, axis=1))
        specs_arr = np.stack(specs, axis=0)
        psd_sum = np.mean(np.sum(np.abs(specs_arr) ** 2, axis=1), axis=0)

        for fi, f_nom in enumerate(freqs):
            band = np.where((freq_axis >= f_nom - doppler_search_hz) & (freq_axis <= f_nom + doppler_search_hz))[0]
            if len(band) == 0:
                continue
            local_psd = psd_sum[band]
            best_local = int(np.argmax(local_psd))
            b_idx = band[best_local]
            peak_freqs[fi, si] = freq_axis[b_idx]

            noise_mask = np.ones(len(band), dtype=bool)
            noise_mask[max(0, best_local - 4) : min(len(band), best_local + 5)] = False
            noise_lvl = float(np.median(local_psd[noise_mask])) if np.any(noise_mask) else float(np.min(local_psd))
            snr_lin = max(float(local_psd[best_local]) / max(noise_lvl, 1e-20), 1e-6)
            snr_db[fi, si] = 10.0 * math.log10(snr_lin)

            X = specs_arr[:, :, b_idx]
            R = (X.T @ X.conj()) / max(X.shape[0], 1)
            R = R.conj()
            R = 0.5 * (R + R.conj().T)

            evals, evecs = np.linalg.eigh(R)
            csdms[fi, si] = R
            eigvecs[fi, si] = evecs[:, -1]
            eig_max[fi, si] = float(evals[-1])

    return {
        "csdms": csdms,
        "eigvecs": eigvecs,
        "eig_max": eig_max,
        "snr_db": snr_db,
        "peak_freqs": peak_freqs,
    }


def build_swellex96_cache(raw_dir: Path, out_npz: Path) -> Dict[str, np.ndarray]:
    """Process all 4 SWellEx-96 Event S5 arrays + CTD + GPS + Bathy into a compact .npz cache."""
    print("Building SWellEx-96 Event S5 multi-array cache...", flush=True)
    ctd = load_swellex96_ctds(raw_dir / "ctds" / "ctds")
    pos = load_array_positions(raw_dir)
    track = load_event_s5_track_and_bathy(raw_dir)

    # Verified clean CW snapshots strictly avoiding FM-chirp windows ([1-8, 17-22, 38-39, 56, 59])
    snap_mins = np.array([15.0, 25.0, 30.0, 35.0, 42.0, 46.0, 50.0, 54.0, 61.0, 68.0], dtype=np.float64)
    snap_secs = snap_mins * 60.0

    arrays_cfg = [
        ("vla", "J1312315.vla.21els.sio.gz", 1500.0, 0.0),
        ("tla", "J1312315.tla.22els.sio.gz", 1500.0, 0.0),
        ("hlan", "J1312340.hla.north.sio.gz", 3276.8, 1500.0),
        ("hlas", "J1312340.hla.south.sio.gz", 3276.8, 1500.0),
    ]

    lat_s = np.interp(snap_mins, track["t_min"], track["lat_s"])
    lon_s = np.interp(snap_mins, track["t_min"], track["lon_s"])
    ship_e = np.interp(snap_mins, track["t_min"], track["ship_e"])
    ship_n = np.interp(snap_mins, track["t_min"], track["ship_n"])
    v_e = np.interp(snap_mins, track["t_min"], track["v_ship_e"])
    v_n = np.interp(snap_mins, track["t_min"], track["v_ship_n"])
    v_norm = np.maximum(np.hypot(v_e, v_n), 1e-6)
    v_ship_en = np.stack([v_e / v_norm, v_n / v_norm], axis=-1)

    vla_lat, vla_lon = ARRAY_COORDS["vla"]
    array_en = {}
    for ak, (alat, alon) in ARRAY_COORDS.items():
        ae, an = _latlon_to_en_m(np.array([alat]), np.array([alon]), vla_lat, vla_lon)
        array_en[ak] = np.array([ae[0], an[0]], dtype=np.float64)

    cache: Dict[str, np.ndarray] = {
        "freqs": T49_13_FREQS,
        "snap_mins": snap_mins,
        "ship_en": np.stack([ship_e, ship_n], axis=-1),
        "v_ship_en": v_ship_en,
        "z_eof": ctd["z_eof"],
        "c_bg": ctd["c_bg"],
        "eof_basis": ctd["eof_basis"],
        "eof_stds": ctd["eof_stds"],
        "c_truth_i9605": ctd["c_truth_i9605"],
        "vla_depths": pos["vla"]["depths_m"],
        "tla_east_rel": pos["tla"]["east_rel_m"],
        "tla_north_rel": pos["tla"]["north_rel_m"],
        "tla_depths": pos["tla"]["depths_m"],
        "tla_s_along": pos["tla"]["s_along_m"],
        "hlan_north_rel": pos["hlan"]["north_rel_m"],
        "hlan_east_rel": pos["hlan"]["east_rel_m"],
        "hlan_depths": pos["hlan"]["depths_m"],
        "hlas_north_rel": pos["hlas"]["north_rel_m"],
        "hlas_east_rel": pos["hlas"]["east_rel_m"],
        "hlas_depths": pos["hlas"]["depths_m"],
    }

    for arr_key, fname, fs, t_off in arrays_cfg:
        fpath = raw_dir / fname
        print(f"  Reading {fname} (fs={fs} Hz)...", flush=True)
        _, data = read_sio_header_and_data(fpath)
        print(f"    shape={data.shape}, dur={data.shape[1]/fs/60:.1f} min", flush=True)
        ext = extract_tone_csdms(data, fs, t_off, snap_secs)

        arr_lat, arr_lon = ARRAY_COORDS[arr_key]
        east_sa, north_sa = _latlon_to_en_m(np.full_like(lat_s, arr_lat), np.full_like(lon_s, arr_lon), lat_s, lon_s)
        rng_m = np.hypot(east_sa, north_sa)
        u_en = np.stack([east_sa / np.maximum(rng_m, 1.0), north_sa / np.maximum(rng_m, 1.0)], axis=-1)

        s_grid = np.linspace(0.0, 1.0, 101)
        bathy_mat = np.zeros((len(snap_mins), 101), dtype=np.float64)
        for si in range(len(snap_mins)):
            bathy_mat[si] = query_bathy_profile(
                track, lat_s[si], lon_s[si], arr_lat, arr_lon, s_grid * rng_m[si],
                anchor_end_depth=ARRAY_KNOWN_DEPTHS[arr_key],
            )

        cache[f"{arr_key}_en"] = array_en[arr_key]
        cache[f"{arr_key}_csdms"] = ext["csdms"]
        cache[f"{arr_key}_eigvecs"] = ext["eigvecs"]
        cache[f"{arr_key}_eig_max"] = ext["eig_max"]
        cache[f"{arr_key}_snr_db"] = ext["snr_db"]
        cache[f"{arr_key}_range_m"] = rng_m
        cache[f"{arr_key}_u_en"] = u_en
        cache[f"{arr_key}_bathy_s"] = bathy_mat
        print(
            f"    {arr_key}: mean SNR (active snaps) = {np.mean(ext['snr_db'][ext['snr_db'] > 0]):.1f} dB, "
            f"range = [{rng_m.min():.0f}, {rng_m.max():.0f}] m",
            flush=True,
        )

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **cache)
    print(f"Saved SWellEx-96 cache to {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)
    return cache


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build_swellex96_cache(
        root / "data" / "raw" / "swellex96",
        root / "data" / "processed" / "swellex96_s5_multiarray.npz",
    )
