"""Tests for Module 7a (src/screening.py) -- BUILD_PROMPT Step 11.

Numeric expectations for ``foster_pc`` are derived independently:
the miss=0 isotropic case has the closed form 1 - exp(-R^2 / 2 sigma^2),
the generic case is checked against scipy's adaptive quadrature in polar
coordinates, and scale invariance follows because the Gaussian density
scales as 1/s^2 while the cell area scales as s^2.

The screen() test injects a fake propagator: two circular orbits of the
same radius, one in the equatorial plane and one in the xz-plane with a
0.5 km y-offset.  Their separation is sqrt((delta-w)^2 + w^2) with
w = R sin(omega dt), minimised at w = delta/2 (miss = delta/sqrt(2) =
0.354 km) near every dt where sin(omega dt) ~ 0 -- i.e. at dt = 0 and
dt = +/- pi/omega (~46 min), so a 2 h window contains three encounters
that screen() must all find with miss < 1 km and pc > 0.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from src.screening import (
    MU,
    Conjunction,
    fetch_celestrak,
    filter_by_altitude,
    foster_pc,
    parse_tle_text,
    perigee_apogee_km,
    project_encounter_plane,
    read_tle_file,
    screen,
)

# ---------------------------------------------------------------------------
# Helpers: hand-built TLE lines (layout validated against a real CelesTrak
# record: ecc at [26:33], argp at [34:42], ma at [43:51], mm at [52:63])
# ---------------------------------------------------------------------------
EARTH_RADIUS_KM = 6378.137


def _mm_for_alt(alt_km: float) -> float:
    """Mean motion in rev/day for a circular orbit at altitude alt_km."""
    a = EARTH_RADIUS_KM + alt_km
    return 86400.0 / (2.0 * math.pi) * math.sqrt(MU / a**3)


def make_line1(norad: int) -> str:
    return f"1 {norad:05d}U 19081A   26357.31712105  .00000457  00000+0  24878-4 0  9990"


def make_line2(norad: int, alt_km: float = 400.0, incl: float = 97.5) -> str:
    mm = _mm_for_alt(alt_km)
    return (
        "2 "
        + str(norad).zfill(5)
        + " "
        + f"{incl:8.4f}"
        + f"{123.4567:9.4f}"
        + " "
        + "0001000"
        + " "
        + f"{45.0:8.4f}"
        + " "
        + f"{315.0:8.4f}"
        + " "
        + f"{mm:11.8f}"
        + "000000"
    )


def make_tle(norad: int, alt_km: float = 400.0, incl: float = 97.5) -> tuple[str, str, str]:
    return (f"OBJECT {norad}", make_line1(norad), make_line2(norad, alt_km, incl))


# ---------------------------------------------------------------------------
# foster_pc -- three numeric checks + independent quadrature reference
# ---------------------------------------------------------------------------
def test_foster_pc_closed_form():
    # miss=0, isotropic sigma: P = 1 - exp(-R^2 / (2 sigma^2))
    exact = 1.0 - math.exp(-0.5)          # R = sigma = 1
    got = foster_pc(0.0, 1.0, 1.0, 1.0)
    assert got == pytest.approx(exact, rel=1e-2)


def test_foster_pc_scale_invariance():
    # scaling (miss, sigma, R) by 2 must not change the probability
    a = foster_pc(0.0, 2.0, 2.0, 2.0)
    b = foster_pc(0.0, 1.0, 1.0, 1.0)
    assert a == pytest.approx(b, rel=1e-9)


def test_foster_pc_far_miss_tiny_and_monotone():
    # 6 sigma away: probability must be tiny but positive
    tail = foster_pc(6.0, 1.0, 1.0, 1.0)
    assert 0.0 < tail < 1e-5
    # and it must decrease as the miss grows
    m0 = foster_pc(0.0, 1.0, 1.0, 1.0)
    m1 = foster_pc(1.0, 1.0, 1.0, 1.0)
    m3 = foster_pc(3.0, 1.0, 1.0, 1.0)
    assert m0 > m1 > m3


def test_foster_pc_matches_quadrature():
    # independent reference: scipy adaptive quadrature over the disc
    from scipy.integrate import quad

    miss, sx, sy, radius = 2.0, 1.0, 0.7, 1.3

    def integrand(r, theta):
        x, y = r * math.cos(theta), r * math.sin(theta)
        pdf = math.exp(-0.5 * (((x - miss) / sx) ** 2 + (y / sy) ** 2))
        return r * pdf / (2.0 * math.pi * sx * sy)

    reference, _ = quad(
        lambda th: quad(integrand, 0.0, radius, args=(th,), limit=200)[0],
        0.0,
        2.0 * math.pi,
        limit=200,
    )
    grid = foster_pc(miss, sx, sy, radius)
    assert grid == pytest.approx(reference, rel=1e-2)


def test_foster_pc_degenerate_inputs():
    assert foster_pc(0.0, 1.0, 1.0, 0.0) == 0.0      # zero-radius hard body
    assert math.isnan(foster_pc(0.0, 0.0, 1.0, 1.0))  # zero sigma is undefined


# ---------------------------------------------------------------------------
# Encounter-plane projection -- hand-made cases
# ---------------------------------------------------------------------------
def test_project_hand_made_parallel_velocity():
    # v along x, r = [5, 3, 4]: the along-x part (5) is removed,
    # so the in-plane miss vector has norm sqrt(3^2 + 4^2) = 5
    out = project_encounter_plane(np.array([5.0, 3.0, 4.0]), np.array([1.0, 0.0, 0.0]))
    assert out.shape == (2,)
    # basis for v=[1,0,0]: e1 = z, e2 = -y  ->  components (4, -3)
    assert np.allclose(out, [4.0, -3.0])


def test_project_hand_made_z_velocity():
    # v along z, r = [3, 4, 100]: along-z part removed, miss norm = 5
    out = project_encounter_plane(np.array([3.0, 4.0, 100.0]), np.array([0.0, 0.0, 1.0]))
    assert float(np.linalg.norm(out)) == pytest.approx(5.0)


def test_project_zero_velocity_rejected():
    with pytest.raises(ValueError):
        project_encounter_plane(np.array([1.0, 0.0, 0.0]), np.zeros(3))


# ---------------------------------------------------------------------------
# TLE parsing / perigee-apogee / altitude pre-filter
# ---------------------------------------------------------------------------
def test_read_tle_file_three_line(tmp_path: Path):
    p = tmp_path / "sample.tle"
    p.write_text(
        "CARTOSAT-3\n"
        + make_line1(44804)
        + "\n"
        + make_line2(44804)
        + "\n"
        + "0 ISS (ZARYA)\n"
        + make_line1(25544)
        + "\n"
        + make_line2(25544, alt_km=420.0, incl=51.6)
        + "\n",
        encoding="utf-8",
    )
    tles = read_tle_file(p)
    assert len(tles) == 2
    assert tles[0][0] == "CARTOSAT-3"
    assert tles[1][0] == "ISS (ZARYA)"          # "0 " prefix stripped
    assert tles[0][1][2:7] == "44804"
    assert tles[1][1][2:7] == "25544"


def test_read_tle_file_two_line(tmp_path: Path):
    p = tmp_path / "two_line.tle"
    p.write_text(make_line1(44804) + "\n" + make_line2(44804) + "\n", encoding="utf-8")
    tles = read_tle_file(p)
    assert len(tles) == 1
    assert tles[0][0] == "NORAD 44804"          # name synthesized


def test_parse_tle_text_matches_read(tmp_path: Path):
    text = "SAT A\n" + make_line1(11111) + "\n" + make_line2(11111) + "\n"
    assert parse_tle_text(text) == [("SAT A", make_line1(11111), make_line2(11111))]


def test_perigee_apogee_400km_orbit():
    per, apo = perigee_apogee_km(make_line2(44804, alt_km=400.0))
    # e = 0.0001 -> about +/-0.68 km around 400 km
    assert per == pytest.approx(399.3, abs=0.2)
    assert apo == pytest.approx(400.7, abs=0.2)
    assert per < apo


def test_filter_by_altitude_keeps_overlapping_drops_far():
    primary = make_tle(44804, alt_km=400.0)
    near = make_tle(10001, alt_km=420.0)      # inside the +/-50 km band
    far = make_tle(10002, alt_km=800.0)       # 400 km away: excluded
    kept_primary, secondaries = filter_by_altitude([primary, near, far], "44804")
    assert kept_primary is primary
    assert [t[1][2:7].strip() for t in secondaries] == ["10001"]


def test_filter_by_altitude_missing_primary():
    with pytest.raises(ValueError):
        filter_by_altitude([make_tle(10001)], "44804")


# ---------------------------------------------------------------------------
# screen() with an injected fake propagator
# ---------------------------------------------------------------------------
TCA = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
ORBIT_RADIUS_KM = 6378.137 + 400.0
Y_OFFSET_KM = 0.5
OMEGA = math.sqrt(MU / ORBIT_RADIUS_KM**3)     # rad/s, same for both orbits


def fake_propagate(tles, times):
    """Primary: equatorial circle in xy.  Secondary: circle in xz with a
    constant 0.5 km y-offset.  Both advance at the same angular rate and
    are co-phased at TCA, so their separation dips near sin(omega dt) = 0
    (dt = 0 and dt = +/- pi/omega ~ 46 min)."""
    assert len(tles) == 2, "fake propagator expects exactly two objects"
    n = len(times)
    r = np.zeros((n, 2, 3))
    v = np.zeros((n, 2, 3))
    for k, t in enumerate(times):
        dt = (t - TCA).total_seconds()
        f = OMEGA * dt
        r[k, 0] = [ORBIT_RADIUS_KM * math.cos(f), ORBIT_RADIUS_KM * math.sin(f), 0.0]
        v[k, 0] = ORBIT_RADIUS_KM * OMEGA * np.array([-math.sin(f), math.cos(f), 0.0])
        r[k, 1] = [ORBIT_RADIUS_KM * math.cos(f), Y_OFFSET_KM, ORBIT_RADIUS_KM * math.sin(f)]
        v[k, 1] = ORBIT_RADIUS_KM * OMEGA * np.array([-math.sin(f), 0.0, math.cos(f)])
    return r, v


def test_screen_fake_orbits_finds_approaches():
    primary = make_tle(44804, incl=0.0)
    secondary = make_tle(25544, incl=90.0)
    start = TCA - timedelta(hours=1)
    conjs = screen(
        [primary, secondary],
        primary_norad="44804",
        start=start,
        hours=2.0,
        step_s=60.0,
        screen_km=5.0,
        sigma_km=0.5,
        hard_body_radius_km=0.01,
        propagate=fake_propagate,
    )
    assert isinstance(conjs, list) and all(isinstance(c, Conjunction) for c in conjs)
    # closest approach is min over w of sqrt((delta-w)^2 + w^2) = delta/sqrt(2)
    # = 0.354 km, attained whenever sin(omega dt) ~ delta/(2R), i.e. near
    # dt = 0 and dt = +/- pi/omega (~2777 s) -> three encounters in the window
    assert len(conjs) == 3
    deltas = sorted((c.tca_utc - TCA).total_seconds() for c in conjs)
    assert deltas == pytest.approx([-math.pi / OMEGA, 0.0, math.pi / OMEGA], abs=1.0)
    for c in conjs:
        assert c.secondary_norad == "25544"
        assert c.miss_km < 1.0                 # true miss is ~0.354 km
        assert c.pc > 0.0
        assert c.log10_pc == math.log10(c.pc)
        # closing speed at the node: R * omega * sqrt(2) ~ 10.85 km/s
        assert 10.0 < c.rel_speed_kms < 12.0
        assert start <= c.tca_utc <= start + timedelta(hours=2.0)
    # sorted by probability, descending
    assert [c.pc for c in conjs] == sorted((c.pc for c in conjs), reverse=True)


def test_screen_returns_empty_when_no_secondaries():
    primary = make_tle(44804)
    lonely = make_tle(99999, alt_km=2000.0)    # altitude band far away
    conjs = screen(
        [primary, lonely],
        primary_norad="44804",
        start=TCA,
        hours=1.0,
        propagate=fake_propagate,
    )
    assert conjs == []


# ---------------------------------------------------------------------------
# fetch_celestrak caching (network monkeypatched out)
# ---------------------------------------------------------------------------
class _FakeResponse:
    def __init__(self, text: str):
        self.text = text

    def raise_for_status(self):  # pragma: no cover - never fails
        pass


def test_fetch_celestrak_caches_for_two_hours(monkeypatch, tmp_path: Path):
    calls = []

    def fake_get(url, params=None, timeout=None, headers=None):
        calls.append(dict(params or {}))
        return _FakeResponse("FAKE TLE BODY\n")

    monkeypatch.setattr("src.screening.requests.get", fake_get)

    text1 = fetch_celestrak({"CATNR": 44804}, cache_dir=tmp_path, max_age_s=7200)
    text2 = fetch_celestrak({"CATNR": 44804}, cache_dir=tmp_path, max_age_s=7200)

    assert text1 == text2 == "FAKE TLE BODY\n"
    assert len(calls) == 1                      # second call served from cache
    assert calls[0]["FORMAT"] == "TLE"
    assert calls[0]["CATNR"] == 44804
    cached = list(tmp_path.glob("gp_CATNR-44804_*.tle"))
    assert len(cached) == 1


def test_fetch_celestrak_refetches_when_cache_expired(monkeypatch, tmp_path: Path):
    calls = []

    def fake_get(url, params=None, timeout=None, headers=None):
        calls.append(1)
        return _FakeResponse(f"BODY {len(calls)}\n")

    monkeypatch.setattr("src.screening.requests.get", fake_get)
    fetch_celestrak({"GROUP": "active"}, cache_dir=tmp_path, max_age_s=7200)
    fetch_celestrak({"GROUP": "active"}, cache_dir=tmp_path, max_age_s=0)
    assert len(calls) == 2


def test_parse_tolerates_blank_lines_between_tle_lines():
    # Regression: cache files written on Windows from a CRLF response used
    # to read back with a blank line between every TLE line, and the parser
    # then returned nothing (screen() reported "no conjunctions").
    name, l1, l2 = make_tle(44804)
    text = f"{name}\r\n\r\n{l1}\r\n\r\n{l2}\r\n\r\n"
    assert parse_tle_text(text) == [(name, l1, l2)]


def test_fetch_celestrak_crlf_roundtrip_parses(monkeypatch, tmp_path: Path):
    # The cached file must parse to the same triples as the fresh response,
    # even when the response uses CRLF endings (CelesTrak does).
    name, l1, l2 = make_tle(44804)
    crlf = f"{name}\r\n{l1}\r\n{l2}\r\n"
    monkeypatch.setattr(
        "src.screening.requests.get",
        lambda *a, **k: _FakeResponse(crlf),
    )
    first = fetch_celestrak({"CATNR": 44804}, cache_dir=tmp_path, max_age_s=7200)
    cached = fetch_celestrak({"CATNR": 44804}, cache_dir=tmp_path, max_age_s=7200)
    assert parse_tle_text(first) == [(name, l1, l2)]
    assert parse_tle_text(cached) == [(name, l1, l2)]
