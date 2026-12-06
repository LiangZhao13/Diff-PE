"""Preprocess OOI Oregon Shelf (80m) & Slope Base (2900m) CTDs, AIS transits, ETOPO2022 bathymetry, and hydrophone Lofargrams."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import obspy
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import decimate, welch

from .download_ooi import OOI_STATIONS, haversine_m, mackenzie_sound_speed

SHELF_FREQS = np.array([40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 240.0], dtype=np.float64)
SLOPE_FREQS = np.array([25.0, 32.0, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0], dtype=np.float64)


def load_oregon_bathymetry(csv_path: Path) -> RegularGridInterpolator:
    df = pd.read_csv(csv_path, skiprows=[1])
    lats = np.sort(df["latitude"].unique())
    lons = np.sort(df["longitude"].unique())
    piv = df.pivot(index="latitude", columns="longitude", values="z").loc[lats, lons]
    depth = -piv.values  # positive depth [m]
    return RegularGridInterpolator((lats, lons), depth, bounds_error=False, fill_value=None)


def _extract_casts_from_erddap_csv(
    csv_path: Path,
    z_grid: np.ndarray,
    z_min_cov: float,
    z_max_cov: float,
    group_freq: Optional[str] = None,
) -> Tuple[List[pd.Timestamp], np.ndarray]:
    """Group OOI ERDDAP profiler time-series CSV into individual vertical CTD sound-speed casts."""
    df = pd.read_csv(csv_path, skiprows=[1])
    df["dt"] = pd.to_datetime(df["time"], utc=True)
    # ERDDAP z is elevation (negative underwater) -> convert to positive depth
    df["depth_m"] = -pd.to_numeric(df["z"], errors="coerce")
    df["temp_c"] = pd.to_numeric(df["sea_water_temperature_profiler_depth_enabled"], errors="coerce")
    df["sal_psu"] = pd.to_numeric(df["sea_water_practical_salinity_profiler_depth_enabled"], errors="coerce")
    df = df.dropna(subset=["dt", "depth_m", "temp_c", "sal_psu"]).sort_values("dt")
    df = df[(df["depth_m"] >= 0.5) & (df["temp_c"].between(-1.0, 25.0)) & (df["sal_psu"].between(25.0, 38.0))]

    if group_freq is None:
        # Split discrete casts by > 25 min gap (e.g. Shelf profiler)
        gaps = df["dt"].diff().dt.total_seconds().fillna(0.0)
        df["cast_id"] = (gaps > 1500.0).cumsum()
    else:
        # Group continuous 1-min profiling records into fixed sweep windows (e.g. Slope 6h / 12h)
        df["cast_id"] = df["dt"].dt.floor(group_freq)

    times: List[pd.Timestamp] = []
    ssps: List[np.ndarray] = []
    for _, grp in df.groupby("cast_id"):
        if len(grp) < 12:
            continue
        d = grp["depth_m"].values
        if d.min() > z_min_cov or d.max() < z_max_cov:
            continue
        # 2 m depth-bin median reduces profiler heave/upcast-downcast noise
        grp_b = grp.assign(z_bin=np.round(d / 2.0) * 2.0)
        binned = grp_b.groupby("z_bin")[["temp_c", "sal_psu"]].median().sort_index()
        if len(binned) < 10:
            continue
        d_u = binned.index.values.astype(np.float64)
        t_u = binned["temp_c"].values.astype(np.float64)
        s_u = binned["sal_psu"].values.astype(np.float64)
        c_raw = mackenzie_sound_speed(t_u, s_u, d_u)
        c_grid = np.interp(z_grid, d_u, c_raw)
        times.append(grp["dt"].median())
        ssps.append(c_grid)

    if not ssps:
        return [], np.empty((0, len(z_grid)))
    return times, np.stack(ssps, axis=0)


def build_shelf_ctd_eof_and_truth(
    raw_dir: Path,
    target_dates: Tuple[str, ...] = (
        "2023-09-12", "2023-09-13", "2023-09-14", "2023-09-15", "2023-09-16", "2023-09-17",
    ),
) -> Dict[str, np.ndarray]:
    z_grid = np.arange(0.0, 82.0, 1.0, dtype=np.float64)
    times, ssps = _extract_casts_from_erddap_csv(
        raw_dir / "ctd_shelf_sep_oct2023.csv", z_grid, z_min_cov=8.0, z_max_cov=66.0, group_freq=None
    )
    is_target = np.array([t.strftime("%Y-%m-%d") in target_dates for t in times], dtype=bool)
    assert np.any(is_target), f"No Shelf CTD casts found on target dates {target_dates}"
    assert np.sum(~is_target) >= 5, "Too few non-target Shelf CTD casts for EOF basis"

    c_truth = np.mean(ssps[is_target], axis=0)
    train = ssps[~is_target]
    c_bg = np.mean(train, axis=0)
    _, s_vals, vt = np.linalg.svd(train - c_bg[None, :], full_matrices=False)
    k = min(3, vt.shape[0])
    eof_stds = s_vals[:k] / math.sqrt(max(train.shape[0] - 1, 1))
    return {
        "z_eof": z_grid,
        "c_bg": c_bg,
        "eof_basis": vt[:k],
        "eof_stds": eof_stds,
        "c_truth": c_truth,
        "n_train_casts": np.array(train.shape[0]),
        "n_truth_casts": np.array(np.sum(is_target)),
    }


def build_slope_ctd_eof_and_truth(
    raw_dir: Path,
    target_dates: Tuple[str, ...] = (
        "2023-09-12", "2023-09-13", "2023-09-14", "2023-09-15", "2023-09-16", "2023-09-17",
    ),
) -> Dict[str, np.ndarray]:
    z_shallow = np.arange(0.0, 205.0, 5.0, dtype=np.float64)
    z_deep = np.arange(200.0, 2955.0, 5.0, dtype=np.float64)
    z_full = np.arange(0.0, 2955.0, 5.0, dtype=np.float64)

    t_s, ssp_s = _extract_casts_from_erddap_csv(
        raw_dir / "ctd_slope_shallow_sep2023.csv", z_shallow, z_min_cov=15.0, z_max_cov=180.0, group_freq="6h"
    )
    t_d, ssp_d = _extract_casts_from_erddap_csv(
        raw_dir / "ctd_slope_deep_sep2023.csv", z_deep, z_min_cov=200.0, z_max_cov=2850.0, group_freq="12h"
    )
    # Deep profiler reaches ~2891 m; extrapolate only below 2850 m with adiabatic gradient +0.0168 (m/s)/m
    idx_2850 = np.searchsorted(z_deep, 2850.0)
    for i in range(len(ssp_d)):
        slope_abyss = 0.0168
        ssp_d[i, idx_2850:] = ssp_d[i, idx_2850 - 1] + slope_abyss * (z_deep[idx_2850:] - z_deep[idx_2850 - 1])

    # Pair each shallow cast with nearest-in-time deep cast
    t_s_sec = np.array([t.timestamp() for t in t_s])
    t_d_sec = np.array([t.timestamp() for t in t_d])
    spliced = []
    spliced_times = []
    for i, ts in enumerate(t_s_sec):
        j = int(np.argmin(np.abs(t_d_sec - ts)))
        prof = np.zeros_like(z_full)
        prof[: len(z_shallow) - 1] = ssp_s[i, :-1]
        prof[len(z_shallow) - 1 :] = ssp_d[j, :]
        # Smooth transition at splice 200 m
        offset_200 = ssp_s[i, -1] - ssp_d[j, 0]
        w_blend = np.exp(-np.maximum(z_full[len(z_shallow) - 1 :] - 200.0, 0.0) / 40.0)
        prof[len(z_shallow) - 1 :] += offset_200 * w_blend
        spliced.append(prof)
        spliced_times.append(t_s[i])

    spliced_arr = np.stack(spliced, axis=0)
    is_target = np.array([t.strftime("%Y-%m-%d") in target_dates for t in spliced_times], dtype=bool)
    assert np.any(is_target), f"No Slope CTD casts on target dates {target_dates}"
    assert np.sum(~is_target) >= 8, f"Too few non-target Slope CTD casts ({np.sum(~is_target)}) for EOF basis"
    c_truth = np.mean(spliced_arr[is_target], axis=0)
    train = spliced_arr[~is_target]
    c_bg = np.mean(train, axis=0)
    _, s_vals, vt = np.linalg.svd(train - c_bg[None, :], full_matrices=False)
    k = min(4, vt.shape[0])
    eof_stds = s_vals[:k] / math.sqrt(max(train.shape[0] - 1, 1))
    return {
        "z_eof": z_full,
        "c_bg": c_bg,
        "eof_basis": vt[:k],
        "eof_stds": eof_stds,
        "c_truth": c_truth,
        "n_train_casts": np.array(train.shape[0]),
        "n_truth_casts": np.array(np.sum(is_target)),
    }


def _read_shelf_psd_window(
    mseed_files: List[Path],
    t_win_centers: List[pd.Timestamp],
    freqs: np.ndarray,
    win_sec: float = 20.0,
    band_half_hz: float = 1.8,
) -> np.ndarray:
    """Read OOI 64 kHz 5-min mseed files using sequential packet concat and filename start timestamp.

    NOTE: OOI 2023 rawdata miniSEED files store 1201 sequential 0.25s blocks whose packet headers
    repeat the file start time, so calling obspy's st.merge() collapses them to 0.25s!
    Concatenating [tr.data for tr in st] recovers the exact 300.0s (19,200,000 samples) block.
    """
    file_blocks = []
    for p in sorted(mseed_files):
        try:
            ts_str = p.name.split("YDH-")[1].replace(".mseed", "")
            t_start = pd.Timestamp(ts_str)
            if t_start.tzinfo is None:
                t_start = t_start.tz_localize("UTC")
            st = obspy.read(str(p))
            fs = float(st[0].stats.sampling_rate)
            data = np.concatenate([tr.data for tr in st])
            t_end = t_start + pd.Timedelta(seconds=len(data) / fs)
            file_blocks.append((t_start, t_end, fs, data))
        except Exception as exc:
            print(f"    [warn] mseed read {p.name}: {exc}")
            continue

    out = np.full((len(freqs), len(t_win_centers)), np.nan, dtype=np.float64)
    if not file_blocks:
        return out

    for ki, tc in enumerate(t_win_centers):
        half = pd.Timedelta(seconds=0.5 * win_sec)
        w0, w1 = tc - half, tc + half
        best_blk = None
        best_ov = 0.0
        for t0, t1, fs, data in file_blocks:
            ov0 = max(t0, w0)
            ov1 = min(t1, w1)
            ov_s = (ov1 - ov0).total_seconds()
            if ov_s > best_ov:
                best_ov = ov_s
                best_blk = (t0, fs, data)
        if best_blk is None or best_ov < 8.0:
            continue

        t0, fs, data = best_blk
        i0 = max(0, int(round((w0 - t0).total_seconds() * fs)))
        i1 = min(len(data), int(round((w1 - t0).total_seconds() * fs)))
        nperseg = int(round(2.0 * fs)) if fs > 10000.0 else int(round(1.0 * fs))
        if (i1 - i0) < nperseg:
            continue
        seg = data[i0:i1].astype(np.float64)
        seg = seg - np.mean(seg)
        f_ax, pxx = welch(
            seg, fs=fs, window="hann", nperseg=nperseg, nfft=nperseg,
            noverlap=nperseg // 2, average="median",
        )
        for fi, fc in enumerate(freqs):
            m = (f_ax >= fc - band_half_hz) & (f_ax <= fc + band_half_hz)
            if np.any(m):
                out[fi, ki] = 10.0 * math.log10(max(float(np.median(pxx[m])), 1e-20))
    return out


def _read_slope_psd_window(
    iris_mseed: Path,
    t_win_centers: List[pd.Timestamp],
    freqs: np.ndarray,
    scale_counts_per_pa: float = 2311.0,
    win_sec: float = 24.0,
    band_half_hz: float = 1.5,
) -> np.ndarray:
    """Read 200 Hz IRIS HYSB1 HDH mseed and compute calibrated median-Welch PSD [dB re 1 uPa^2/Hz]."""
    st = obspy.read(str(iris_mseed))
    st.merge(method=1, fill_value="interpolate")
    tr = st[0]
    fs = float(tr.stats.sampling_rate)
    t0 = pd.Timestamp(str(tr.stats.starttime))
    x = (tr.data.astype(np.float64) - np.mean(tr.data)) / scale_counts_per_pa
    return _compute_lofargram(x, fs, t0, t_win_centers, freqs, win_sec=win_sec, band_half_hz=band_half_hz, is_pa=True)


def _compute_lofargram(
    x: np.ndarray,
    fs: float,
    t0: pd.Timestamp,
    t_win_centers: List[pd.Timestamp],
    freqs: np.ndarray,
    win_sec: float = 20.0,
    band_half_hz: float = 1.8,
    is_pa: bool = False,
) -> np.ndarray:
    """Compute robust median-across-subwindows Welch PSD at target frequencies (F, K) in dB."""
    n_pts = len(x)
    nperseg = int(round(2.0 * fs))
    nfft = max(nperseg * 2, 1024)
    out = np.full((len(freqs), len(t_win_centers)), np.nan, dtype=np.float64)

    for ki, tc in enumerate(t_win_centers):
        dt_s = (tc - t0).total_seconds()
        i0 = int(round((dt_s - 0.5 * win_sec) * fs))
        i1 = int(round((dt_s + 0.5 * win_sec) * fs))
        if i0 < 0 or i1 > n_pts or (i1 - i0) < nperseg:
            continue
        seg = x[i0:i1]
        f_ax, pxx = welch(seg, fs=fs, window="hann", nperseg=nperseg, nfft=nfft, noverlap=nperseg // 2, average="median")
        if is_pa:
            pxx = pxx * 1e12
        for fi, fc in enumerate(freqs):
            m = (f_ax >= fc - band_half_hz) & (f_ax <= fc + band_half_hz)
            if np.any(m):
                out[fi, ki] = 10.0 * math.log10(max(float(np.median(pxx[m])), 1e-20))
    return out


def process_station_transits(
    raw_dir: Path,
    station_key: str,
    out_npz: Path,
    freqs: np.ndarray,
    range_step_m: float,
    r_min_m: float,
    r_max_m: float,
    min_cpa_snr_db: float = 4.0,
) -> Dict[str, np.ndarray]:
    """Process AIS + ETOPO + Hydrophone + CTD into a clean Stage-1 cache for `shelf` or `slope`."""
    print(f"Processing OOI {station_key} sea-trial cache...", flush=True)
    bathy_interp = load_oregon_bathymetry(raw_dir / "etopo2022_oregon.csv")
    ctd_data = (
        build_shelf_ctd_eof_and_truth(raw_dir)
        if station_key == "shelf"
        else build_slope_ctd_eof_and_truth(raw_dir)
    )
    print(
        f"  CTD EOF built: n_train={int(ctd_data['n_train_casts'])}, "
        f"n_truth={int(ctd_data['n_truth_casts'])}, K={ctd_data['eof_basis'].shape[0]}"
    )

    ships_df = pd.read_csv(raw_dir / f"selected_ships_{station_key}.csv")
    merged_ais = raw_dir / "ais_oregon_sep12_17_2023.csv"
    if not merged_ais.exists():
        ais_files = sorted(raw_dir.glob("ais_oregon_*.csv"))
        merged_ais = ais_files[-1]
    ais_df = pd.read_csv(merged_ais)
    ais_df["dt"] = pd.to_datetime(ais_df["BaseDateTime"], utc=True)

    st_info = OOI_STATIONS[station_key]
    st_lat, st_lon = st_info["lat"], st_info["lon"]
    r_bathy_grid = np.linspace(0.0, r_max_m, 121)
    epoch = pd.Timestamp("1970-01-01", tz="UTC")

    kept_ships = []
    for _, row in ships_df.iterrows():
        mmsi = int(row["mmsi"])
        t_s = pd.to_datetime(row["t_start"], utc=True)
        t_e = pd.to_datetime(row["t_end"], utc=True)
        track_df = ais_df[
            (ais_df["MMSI"] == mmsi)
            & (ais_df["dt"] >= t_s - pd.Timedelta(minutes=12))
            & (ais_df["dt"] <= t_e + pd.Timedelta(minutes=12))
        ].sort_values("dt")
        if len(track_df) < 4:
            continue

        # Time grid every 30s inside [t_s, t_e]; use Pandas 3.x safe epoch seconds
        t_grid = pd.date_range(t_s, t_e, freq="30s")
        t_sec_ais = (track_df["dt"] - epoch).dt.total_seconds().values
        t_sec_grid = (t_grid - epoch).total_seconds().values
        lat_interp = np.interp(t_sec_grid, t_sec_ais, track_df["LAT"].values)
        lon_interp = np.interp(t_sec_grid, t_sec_ais, track_df["LON"].values)
        rng_m = haversine_m(st_lat, st_lon, lat_interp, lon_interp)

        valid_r = (rng_m >= r_min_m) & (rng_m <= r_max_m)
        if np.sum(valid_r) < 10:
            continue

        # Load audio and compute 12s median-Welch Lofargram
        try:
            st_info_cur = OOI_STATIONS[station_key]
            mseed_dir = raw_dir / f"mseed_{station_key}"
            cur = t_s.floor("5min")
            mfiles = []
            while cur <= t_e:
                f = mseed_dir / f"{st_info_cur['file_prefix']}-{cur.strftime('%Y-%m-%dT%H:%M:%S.000000Z')}.mseed"
                if f.exists() and f.stat().st_size > 0:
                    mfiles.append(f)
                cur += pd.Timedelta(minutes=5)
            if not mfiles:
                continue
            rl_fk = _read_shelf_psd_window(mfiles, list(t_grid), freqs, win_sec=12.0)
        except Exception as exc:
            print(f"    [skip] ship {mmsi}: audio read failed: {exc}")
            continue

        valid_cols = valid_r & np.all(np.isfinite(rl_fk), axis=0)
        if np.sum(valid_cols) < 10:
            continue
        r_v = rng_m[valid_cols]
        rl_v = rl_fk[:, valid_cols]
        lat_v = lat_interp[valid_cols]
        lon_v = lon_interp[valid_cols]

        order = np.argsort(r_v)
        r_sorted = r_v[order]
        rl_sorted = rl_v[:, order]

        # Per-frequency CPA rise: nearest quartile minus farthest quartile
        q25 = max(1, len(r_sorted) // 4)
        cpa_rise_f = np.median(rl_sorted[:, :q25], axis=1) - np.median(rl_sorted[:, -q25:], axis=1)
        cpa_rise = float(np.percentile(cpa_rise_f, 75))
        n_active_f = int(np.sum(cpa_rise_f >= 1.5))
        print(
            f"  Ship {mmsi} ({row['vessel_name']}): CPA={r_sorted[0]:.0f}m, Rmax={r_sorted[-1]:.0f}m, "
            f"pts={len(r_sorted)}, CPA_rise75={cpa_rise:+.2f} dB (active_freqs={n_active_f}/{len(freqs)})",
            flush=True,
        )
        if cpa_rise < min_cpa_snr_db or n_active_f < 2:
            continue

        # Frequency weights proportional to CPA rise + 5-pt running median transient spike mask
        w_ship = np.zeros_like(rl_sorted, dtype=np.float64)
        for fi in range(len(freqs)):
            if cpa_rise_f[fi] < 1.5:
                continue
            wf = float(np.clip(cpa_rise_f[fi] / 5.0, 0.2, 1.5))
            row_vals = rl_sorted[fi]
            # 5-point running median along sorted range to mask sudden mooring/biological transients
            k_len = len(row_vals)
            med5 = np.array([
                np.median(row_vals[max(0, ki - 2) : min(k_len, ki + 3)])
                for ki in range(k_len)
            ])
            clean_mask = np.abs(row_vals - med5) <= 12.0
            w_ship[fi, clean_mask] = wf

        if np.sum(w_ship > 0) < 20:
            continue

        # Representative radial bathymetry H(r) from hydrophone toward midpoint of transit
        mid_idx = order[len(order) // 2]
        r_mid = max(float(r_v[mid_idx]), 1.0)
        frac = np.clip(r_bathy_grid / r_mid, 0.0, 1.5)
        lats_q = st_lat + frac * (lat_v[mid_idx] - st_lat)
        lons_q = st_lon + frac * (lon_v[mid_idx] - st_lon)
        h_profile = np.clip(bathy_interp(np.stack([lats_q, lons_q], axis=-1)), 30.0, 3200.0)
        # Anchor r=0 depth to exact station hydrophone depth
        h_profile[0] = st_info["depth_m"]

        kept_ships.append(
            {
                "mmsi": mmsi,
                "name": str(row["vessel_name"]),
                "cpa_m": float(r_sorted[0]),
                "cpa_rise_db": cpa_rise,
                "cpa_rise_per_freq": cpa_rise_f,
                "r_samples": r_sorted,
                "rl_obs": rl_sorted,  # (F, K)
                "w_obs": w_ship,      # (F, K)
                "r_bathy": r_bathy_grid,
                "h_bathy": h_profile,
            }
        )

    assert len(kept_ships) >= 4, f"Only {len(kept_ships)} clean ships passed CPA SNR check for {station_key}"

    # Sort kept ships by CPA rise descending, then pad arrays into clean .npz matrices
    kept_ships.sort(key=lambda s: s["cpa_rise_db"], reverse=True)
    max_k = max(len(s["r_samples"]) for s in kept_ships)
    n_ships = len(kept_ships)
    r_mat = np.zeros((n_ships, max_k), dtype=np.float64)
    rl_mat = np.zeros((n_ships, len(freqs), max_k), dtype=np.float64)
    w_mat = np.zeros((n_ships, len(freqs), max_k), dtype=np.float64)
    h_mat = np.stack([s["h_bathy"] for s in kept_ships], axis=0)
    mmsis = np.array([s["mmsi"] for s in kept_ships], dtype=np.int64)
    ship_names = np.array([s["name"] for s in kept_ships])
    cpa_rises = np.array([s["cpa_rise_db"] for s in kept_ships], dtype=np.float64)
    cpa_rises_f = np.stack([s["cpa_rise_per_freq"] for s in kept_ships], axis=0)

    for i, s in enumerate(kept_ships):
        k = len(s["r_samples"])
        r_mat[i, :k] = s["r_samples"]
        rl_mat[i, :, :k] = s["rl_obs"]
        w_mat[i, :, :k] = s["w_obs"]

    out_dict = {
        "station": np.array(station_key),
        "station_depth_m": np.array(st_info["depth_m"], dtype=np.float64),
        "freqs": freqs,
        "z_eof": ctd_data["z_eof"],
        "c_bg": ctd_data["c_bg"],
        "eof_basis": ctd_data["eof_basis"],
        "eof_stds": ctd_data["eof_stds"],
        "c_truth": ctd_data["c_truth"],
        "r_bathy": r_bathy_grid,
        "h_bathy": h_mat,
        "r_samples": r_mat,
        "rl_obs": rl_mat,
        "weights": w_mat,
        "mmsis": mmsis,
        "ship_names": ship_names,
        "cpa_rises": cpa_rises,
        "cpa_rise_per_freq": cpa_rises_f,
    }
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **out_dict)
    print(f"Saved {station_key} cache -> {out_npz} ({n_ships} ships, {out_npz.stat().st_size/1e3:.1f} KB)")
    return out_dict


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw" / "ooi"
    proc_dir = root / "data" / "processed"
    process_station_transits(
        raw_dir, "shelf", proc_dir / "ooi_shelf.npz", SHELF_FREQS,
        range_step_m=20.0, r_min_m=300.0, r_max_m=9500.0, min_cpa_snr_db=3.0,
    )
    process_station_transits(
        raw_dir, "slope", proc_dir / "ooi_slope.npz", SLOPE_FREQS,
        range_step_m=45.0, r_min_m=1000.0, r_max_m=15000.0, min_cpa_snr_db=2.5,
    )
