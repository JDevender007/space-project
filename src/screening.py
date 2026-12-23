"""Live conjunction screening from TLEs (Module 7a, Step 11).

Pipeline: TLE input (file or CelesTrak) -> altitude-band pre-filter ->
coarse scan on a fixed time grid -> two-pass refinement of each candidate
minimum -> encounter-plane projection -> Foster 2-D collision probability.

CelesTrak downloads are cached in ``data/tle/`` with the UTC date and
hour in the file name; a cache entry younger than 2 hours is reused so
repeated runs stay polite to the free CelesTrak service.

The ``propagate`` argument of :func:`screen` exists so tests can inject
fake orbits; the default is :func:`propagate_many` (sgp4, TEME frame).
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests
from sgp4.api import Satrec, SatrecArray, jday

from src.config import DATA_DIR

# --------------------------------------------------------------------------
# Constants (SI-ish, km based; mu and R_earth per Step 11 spec)
# --------------------------------------------------------------------------
MU = 398600.4418            # Earth gravitational parameter, km^3/s^2
EARTH_RADIUS_KM = 6378.137  # equatorial radius, km
GP_URL = "https://celestrak.org/NORAD/elements/gp.php"
TLE_CACHE_DIR = DATA_DIR / "tle"
CACHE_MAX_AGE_S = 2 * 3600  # reuse a cached download younger than 2 hours
MAX_REL_SPEED_KMS = 16.0    # worst-case closing speed for the coarse gate
REFINE_POINTS = 241         # grid points per refinement pass


# --------------------------------------------------------------------------
# TLE input
# --------------------------------------------------------------------------
def _as_utc(dt: datetime) -> datetime:
    """Treat naive datetimes as UTC, convert aware ones to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_lines(lines: list[str]) -> list[tuple[str, str, str]]:
    """Parse raw text lines into (name, line1, line2) triples.

    Handles 2-line files (no name line) and 3-line files (a name line,
    optionally prefixed with ``0 `` as in 3LE format).  Blank lines are
    dropped first: TLE names are never empty, so a blank line carries no
    information, and cache files written on Windows with CRLF endings
    used to read back with blank lines between every TLE line.
    """
    lines = [ln for ln in (l.rstrip() for l in lines) if ln]
    out: list[tuple[str, str, str]] = []
    name: str | None = None
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if (
            ln.startswith("1 ")
            and len(ln) >= 60
            and i + 1 < len(lines)
            and lines[i + 1].startswith("2 ")
        ):
            l1, l2 = ln, lines[i + 1].rstrip()
            if name is None:
                name = f"NORAD {l1[2:7].strip()}"
            out.append((name, l1, l2))
            name = None
            i += 2
        else:
            if ln.startswith("0 "):
                ln = ln[2:]
            name = ln.strip() or None
            i += 1
    return out


def read_tle_file(path: str | Path) -> list[tuple[str, str, str]]:
    """Read a 2-line or 3-line TLE file into (name, line1, line2) triples."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return _parse_lines(text.splitlines())


def parse_tle_text(text: str) -> list[tuple[str, str, str]]:
    """Parse TLE text (e.g. a CelesTrak response) into triples."""
    return _parse_lines(text.splitlines())


def _cache_key(query: dict) -> str:
    return "_".join(f"{k}-{v}" for k, v in sorted(query.items()))


def fetch_celestrak(
    query: dict,
    cache_dir: str | Path | None = None,
    max_age_s: float = CACHE_MAX_AGE_S,
) -> str:
    """Download TLEs from CelesTrak's GP endpoint.

    ``query`` is e.g. ``{"CATNR": 44804}``, ``{"NAME": "CARTOSAT"}`` or
    ``{"GROUP": "active"}``.  The response is cached in ``data/tle/``
    with the UTC date and hour in the file name; the newest cache file
    for this query younger than ``max_age_s`` is reused instead of
    downloading again.
    """
    cache_path = Path(cache_dir) if cache_dir is not None else TLE_CACHE_DIR
    cache_path.mkdir(parents=True, exist_ok=True)
    key = _cache_key(query)
    now = time.time()
    existing = sorted(
        cache_path.glob(f"gp_{key}_*.tle"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if existing and now - existing[0].stat().st_mtime < max_age_s:
        return existing[0].read_text(encoding="utf-8")

    params = dict(query)
    params["FORMAT"] = "TLE"
    resp = requests.get(
        GP_URL,
        params=params,
        timeout=30,
        headers={"User-Agent": "space-project-conjunction-screening/1.0"},
    )
    resp.raise_for_status()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H")
    out = cache_path / f"gp_{key}_{stamp}.tle"
    # newline="" keeps the response bytes as-is: the default text-mode
    # translation would turn CelesTrak's CRLF into CRCRLF on Windows and
    # the re-read file would parse as blank lines between every TLE line.
    out.write_text(resp.text, encoding="utf-8", newline="")
    return resp.text


def fetch_spacetrack(
    query_path: str,
    cache_dir: str | Path | None = None,
    max_age_s: float = CACHE_MAX_AGE_S,
) -> str | None:
    """Optional Space-Track fetch, enabled only via SPACETRACK_USER /
    SPACETRACK_PASS environment variables.  Returns None when unset."""
    user = os.environ.get("SPACETRACK_USER")
    password = os.environ.get("SPACETRACK_PASS")
    if not user or not password:
        return None

    cache_path = Path(cache_dir) if cache_dir is not None else TLE_CACHE_DIR
    cache_path.mkdir(parents=True, exist_ok=True)
    key = "spacetrack_" + _cache_key({"path": query_path})
    now = time.time()
    existing = sorted(
        cache_path.glob(f"{key}_*.tle"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if existing and now - existing[0].stat().st_mtime < max_age_s:
        return existing[0].read_text(encoding="utf-8")

    with requests.Session() as s:
        s.post(
            "https://www.space-track.org/auth/login",
            data={"identity": user, "password": password},
            timeout=30,
        )
        resp = s.get(f"https://www.space-track.org{query_path}", timeout=60)
        resp.raise_for_status()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H")
    out = cache_path / f"{key}_{stamp}.tle"
    out.write_text(resp.text, encoding="utf-8", newline="")
    return resp.text


# --------------------------------------------------------------------------
# Orbit geometry from a TLE line
# --------------------------------------------------------------------------
def perigee_apogee_km(line2: str) -> tuple[float, float]:
    """Perigee and apogee altitude above Earth's surface, in km.

    Derived from mean motion n (rev/day) and eccentricity e:
    a = (mu / n^2)^(1/3) with n in rad/s, then r_peri = a(1-e),
    r_apo = a(1+e), both minus Earth's equatorial radius.
    """
    eccentricity = float("0." + line2[26:33].strip())
    mean_motion = float(line2[52:63])          # rev/day
    n_rad_s = mean_motion * 2.0 * math.pi / 86400.0
    a = (MU / n_rad_s**2) ** (1.0 / 3.0)
    return a * (1.0 - eccentricity) - EARTH_RADIUS_KM, (
        a * (1.0 + eccentricity) - EARTH_RADIUS_KM
    )


def _norad(line1: str) -> str:
    return line1[2:7].strip()


# --------------------------------------------------------------------------
# Propagation (TEME, km / km/s)
# --------------------------------------------------------------------------
def propagate_many(
    tles: list[tuple[str, str, str]],
    times: list[datetime],
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate every TLE at every time with sgp4's SatrecArray.

    Returns ``(r, v)`` in TEME, km and km/s, each of shape
    ``(n_times, n_tles, 3)``.  Rows where sgp4 reports an error code
    are NaN.
    """
    n_t, n_s = len(times), len(tles)
    if n_t == 0 or n_s == 0:
        empty = np.empty((n_t, n_s, 3), dtype=float)
        return empty, empty.copy()

    sats = [Satrec.twoline2rv(l1, l2) for (_, l1, l2) in tles]
    jds, frs = [], []
    for t in times:
        t = _as_utc(t)
        jd, fr = jday(
            t.year, t.month, t.day, t.hour, t.minute,
            t.second + t.microsecond * 1e-6,
        )
        jds.append(jd)
        frs.append(fr)
    err, r, v = SatrecArray(sats).sgp4(np.array(jds), np.array(frs))
    # sgp4 returns (n_sats, n_times) / (n_sats, n_times, 3); re-order to
    # (n_times, n_sats, ...) so time is the leading axis everywhere.
    r = np.transpose(r, (1, 0, 2)).astype(float)
    v = np.transpose(v, (1, 0, 2)).astype(float)
    bad = np.transpose(np.asarray(err)) != 0
    r[bad] = np.nan
    v[bad] = np.nan
    return r, v


# --------------------------------------------------------------------------
# Foster 2-D collision probability
# --------------------------------------------------------------------------
def foster_pc(
    miss_km: float,
    sigma_x_km: float,
    sigma_y_km: float,
    hard_body_radius_km: float,
    n_grid: int = 401,
) -> float:
    """Foster-style 2-D collision probability.

    Integrates a 2-D Gaussian (standard deviations ``sigma_x`` /
    ``sigma_y``, mean at the scalar miss distance along x) over a disc
    of radius ``hard_body_radius_km`` centred at the origin, on an
    ``n_grid`` x ``n_grid`` numerical grid over the disc's bounding
    box.  Returns a probability in [0, 1].
    """
    radius = float(hard_body_radius_km)
    if radius <= 0.0:
        return 0.0
    sigma_x = float(sigma_x_km)
    sigma_y = float(sigma_y_km)
    if sigma_x <= 0.0 or sigma_y <= 0.0:
        return float("nan")

    axis = np.linspace(-radius, radius, n_grid)
    cell = float(axis[1] - axis[0])
    x, y = np.meshgrid(axis, axis, indexing="xy")
    inside = x * x + y * y <= radius * radius

    dx = x[inside] - float(miss_km)
    dy = y[inside]
    log_pdf = (
        -0.5 * ((dx / sigma_x) ** 2 + (dy / sigma_y) ** 2)
        - math.log(2.0 * math.pi * sigma_x * sigma_y)
    )
    pc = float(np.exp(log_pdf).sum() * cell * cell)
    return min(max(pc, 0.0), 1.0)


# --------------------------------------------------------------------------
# Encounter-plane projection
# --------------------------------------------------------------------------
def project_encounter_plane(
    r_rel_km: np.ndarray,
    v_rel_kms: np.ndarray,
) -> np.ndarray:
    """Project the relative position onto the encounter plane.

    The encounter plane is perpendicular to the relative velocity at
    TCA.  Returns the 2-D miss vector (km) in an orthonormal basis of
    that plane; its norm is the miss distance.
    """
    r = np.asarray(r_rel_km, dtype=float)
    v = np.asarray(v_rel_kms, dtype=float)
    v_norm = float(np.linalg.norm(v))
    if v_norm == 0.0 or not np.isfinite(v_norm):
        raise ValueError("relative velocity must be non-zero")
    v_hat = v / v_norm
    miss_3d = r - float(np.dot(r, v_hat)) * v_hat

    # deterministic orthonormal basis of the plane
    ref = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(v_hat, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(v_hat, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(v_hat, e1)
    return np.array([float(np.dot(miss_3d, e1)), float(np.dot(miss_3d, e2))])


# --------------------------------------------------------------------------
# Screening
# --------------------------------------------------------------------------
@dataclass
class Conjunction:
    """One screened approach: secondary object, TCA and probabilities."""

    secondary: str
    secondary_norad: str
    tca_utc: datetime
    miss_km: float
    rel_speed_kms: float
    pc: float
    log10_pc: float


def filter_by_altitude(
    tles: list[tuple[str, str, str]],
    primary_norad: str,
    alt_margin_km: float = 50.0,
) -> tuple[tuple[str, str, str], list[tuple[str, str, str]]]:
    """Split catalog into (primary, secondaries whose perigee/apogee band
    overlaps the primary's band, each expanded by ``alt_margin_km``)."""
    primary = next(
        (t for t in tles if _norad(t[1]) == str(primary_norad).strip()), None
    )
    if primary is None:
        raise ValueError(f"NORAD {primary_norad} not found in TLE set")
    p_lo, p_hi = perigee_apogee_km(primary[2])
    secondaries = []
    for tle in tles:
        if _norad(tle[1]) == str(primary_norad).strip():
            continue
        s_lo, s_hi = perigee_apogee_km(tle[2])
        if (p_lo - alt_margin_km) <= (s_hi + alt_margin_km) and (
            s_lo - alt_margin_km
        ) <= (p_hi + alt_margin_km):
            secondaries.append(tle)
    return primary, secondaries


def _refine_tca(
    primary: tuple[str, str, str],
    secondary: tuple[str, str, str],
    t_center: datetime,
    step_s: float,
    propagate,
) -> datetime | None:
    """Locate the local minimum of |r_rel| in two passes.

    Pass 1 spans +/- ``step_s`` around the coarse minimum on
    ``REFINE_POINTS`` points; pass 2 spans +/- one pass-1 spacing around
    the pass-1 minimum on ``REFINE_POINTS`` points.  For the default
    step of 60 s the final time resolution is ~4 ms, i.e. the TCA is
    located to better than 0.1 km at 16 km/s closing speed.
    """
    t = [primary, secondary]
    grid1 = [
        t_center + timedelta(seconds=float(s))
        for s in np.linspace(-step_s, step_s, REFINE_POINTS)
    ]
    r1, _ = propagate(t, grid1)
    d1 = np.linalg.norm(r1[:, 1, :] - r1[:, 0, :], axis=1)
    d1 = np.where(np.isfinite(d1), d1, np.inf)
    if not np.any(np.isfinite(d1)):
        return None
    t1 = grid1[int(np.argmin(d1))]
    spacing1 = 2.0 * step_s / (REFINE_POINTS - 1)

    grid2 = [
        t1 + timedelta(seconds=float(s))
        for s in np.linspace(-spacing1, spacing1, REFINE_POINTS)
    ]
    r2, _ = propagate(t, grid2)
    d2 = np.linalg.norm(r2[:, 1, :] - r2[:, 0, :], axis=1)
    d2 = np.where(np.isfinite(d2), d2, np.inf)
    if not np.any(np.isfinite(d2)):
        return None
    return grid2[int(np.argmin(d2))]


def screen(
    tles: list[tuple[str, str, str]],
    primary_norad: str,
    start: datetime,
    hours: float = 24,
    step_s: float = 60,
    screen_km: float = 5,
    sigma_km: float = 0.5,
    hard_body_radius_km: float = 0.01,
    alt_margin_km: float = 50,
    propagate=propagate_many,
) -> list[Conjunction]:
    """Screen a TLE catalog for approaches to one primary object.

    Steps: altitude-band pre-filter, coarse scan on a ``step_s`` grid
    over ``hours`` hours, candidate minima where the sampled distance is
    below ``screen_km + 0.5 * 16 km/s * step_s``, two-pass refinement of
    each candidate, rejection of approaches with miss distance >=
    ``screen_km``, encounter-plane projection and Foster 2-D collision
    probability with ``sigma_x = sigma_y = sqrt(2) * sigma_km``.

    Returns conjunctions sorted by ``pc`` descending.  ``propagate`` is
    injectable so tests can supply fake orbits.
    """
    primary, secondaries = filter_by_altitude(
        tles, primary_norad, alt_margin_km
    )
    catalog = [primary, *secondaries]
    n_sec = len(secondaries)
    if n_sec == 0:
        return []

    # --- time grid ------------------------------------------------------
    n_steps = max(int(round(hours * 3600.0 / step_s)), 1)
    start = _as_utc(start)
    grid = [start + timedelta(seconds=i * step_s) for i in range(n_steps + 1)]

    # --- coarse scan ----------------------------------------------------
    r_all, _ = propagate(catalog, grid)                 # (n_t, 1+n_sec, 3)
    r_prim = r_all[:, 0, :]
    # distances to the secondaries only (columns 1: of the catalog)
    dist = np.linalg.norm(r_all[:, 1:, :] - r_prim[:, None, :], axis=2)
    dist = np.where(np.isfinite(dist), dist, np.inf)    # (n_t, n_sec)

    gate = screen_km + 0.5 * MAX_REL_SPEED_KMS * step_s
    candidates: list[tuple[int, int]] = []              # (secondary, index)
    for j in range(n_sec):
        dj = dist[:, j]
        inner = np.nonzero(
            (dj[1:-1] < dj[:-2]) & (dj[1:-1] <= dj[2:]) & (dj[1:-1] < gate)
        )[0] + 1
        edges = []
        if dj.size >= 2 and dj[0] <= dj[1] and dj[0] < gate:
            edges.append(0)
        if dj.size >= 2 and dj[-1] < dj[-2] and dj[-1] < gate:
            edges.append(dj.size - 1)
        for i in [*inner, *edges]:
            candidates.append((j, int(i)))

    # --- refine each candidate ------------------------------------------
    sigma_plane = math.sqrt(2.0) * sigma_km
    results: list[Conjunction] = []
    for j, i in candidates:
        tca = _refine_tca(primary, secondaries[j], grid[i], step_s, propagate)
        if tca is None:
            continue
        r, v = propagate([primary, secondaries[j]], [tca])
        r_rel = r[0, 1, :] - r[0, 0, :]
        v_rel = v[0, 1, :] - v[0, 0, :]
        if not (np.all(np.isfinite(r_rel)) and np.all(np.isfinite(v_rel))):
            continue
        miss2d = project_encounter_plane(r_rel, v_rel)
        miss_km = float(np.linalg.norm(miss2d))
        if not np.isfinite(miss_km) or miss_km >= screen_km:
            continue
        rel_speed = float(np.linalg.norm(v_rel))
        pc = foster_pc(
            miss_km, sigma_plane, sigma_plane, hard_body_radius_km
        )
        log10_pc = math.log10(pc) if pc > 0.0 else float("-inf")
        results.append(
            Conjunction(
                secondary=secondaries[j][0],
                secondary_norad=_norad(secondaries[j][1]),
                tca_utc=_as_utc(tca),
                miss_km=miss_km,
                rel_speed_kms=rel_speed,
                pc=pc,
                log10_pc=log10_pc,
            )
        )

    results.sort(key=lambda c: c.pc, reverse=True)
    return results


def load_catalog(
    primary_norad: str, group: str = "active"
) -> list[tuple[str, str, str]]:
    """Download a CelesTrak group and make sure the primary is in it.

    When the group does not contain the primary (retired objects, or
    objects outside the group), the primary is fetched by catalog number
    and appended.

    Returns:
        (name, line1, line2) triples; may be empty.
    """
    tles = parse_tle_text(fetch_celestrak({"GROUP": group}))
    if not any(_norad(t[1]) == str(primary_norad).strip() for t in tles):
        tles = tles + parse_tle_text(fetch_celestrak({"CATNR": primary_norad}))
    return tles


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _format_table(conjs: list[Conjunction]) -> str:
    if not conjs:
        return "  (no conjunctions)"
    header = (
        f"  {'TCA (UTC)':<21} {'secondary':<22} {'NORAD':>6} "
        f"{'miss km':>9} {'rel km/s':>9} {'Pc':>11} {'log10 Pc':>10}"
    )
    rows = [header, "  " + "-" * (len(header) - 2)]
    for c in conjs:
        tca = c.tca_utc.strftime("%Y-%m-%d %H:%M:%S")
        rows.append(
            f"  {tca:<21} {c.secondary[:22]:<22} {c.secondary_norad:>6} "
            f"{c.miss_km:>9.4f} {c.rel_speed_kms:>9.3f} "
            f"{c.pc:>11.3e} {c.log10_pc:>10.2f}"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    """CLI: python -m src.screening --norad 44804 --group active --hours 24"""
    p = argparse.ArgumentParser(
        prog="python -m src.screening",
        description="Screen a CelesTrak catalog for conjunctions with one object.",
    )
    p.add_argument("--norad", required=True, help="NORAD ID of the primary object")
    p.add_argument("--group", default="active", help="CelesTrak GP group (default: active)")
    p.add_argument("--hours", type=float, default=24.0, help="screening window in hours")
    p.add_argument("--start", default=None, help="UTC start time, ISO 8601 (default: now)")
    p.add_argument("--step-s", type=float, default=60.0, help="coarse grid step in seconds")
    p.add_argument("--screen-km", type=float, default=5.0, help="miss-distance gate, km")
    p.add_argument("--sigma-km", type=float, default=0.5, help="1-sigma range error, km")
    p.add_argument(
        "--hard-body-radius-km", type=float, default=0.01,
        help="combined hard-body radius, km",
    )
    args = p.parse_args(argv)

    tles = load_catalog(args.norad, args.group)
    if not any(_norad(t[1]) == args.norad for t in tles):
        print(f"error: NORAD {args.norad} not found (group={args.group})")
        return 1

    start = (
        datetime.fromisoformat(args.start)
        if args.start
        else datetime.now(timezone.utc)
    )
    start = _as_utc(start)

    primary, secondaries = filter_by_altitude(tles, args.norad)
    conjs = screen(
        tles,
        args.norad,
        start,
        hours=args.hours,
        step_s=args.step_s,
        screen_km=args.screen_km,
        sigma_km=args.sigma_km,
        hard_body_radius_km=args.hard_body_radius_km,
    )

    sigma_plane = math.sqrt(2.0) * args.sigma_km
    print(
        f"primary  : {primary[0]} (NORAD {args.norad})\n"
        f"catalog  : group '{args.group}', {len(tles)} TLEs, "
        f"{len(secondaries)} after altitude pre-filter "
        f"(+/-50 km band overlap)\n"
        f"window   : {args.hours:g} h from {start.isoformat()}, "
        f"coarse step {args.step_s:g} s, gate {args.screen_km:g} km"
    )
    print(
        "sigma assumption: "
        f"sigma_km={args.sigma_km:g} -> sigma_x=sigma_y=sqrt(2)*sigma_km="
        f"{sigma_plane:.4f} km; "
        f"hard_body_radius_km={args.hard_body_radius_km:g}; "
        f"screen_km={args.screen_km:g}"
    )
    print(_format_table(conjs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
