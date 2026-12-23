"""Streamlit dashboard (BUILD_PROMPT Step 12).

Usage:
    streamlit run app.py

Tabs:
    1. Risk forecasts  - upload a Kelvins CDM csv, get forecasts with the
       conformal 90% band and the recommended action per event.
    2. Alert trade-off - the stored cost curve (false alarms vs missed
       high-risk events) with the best threshold highlighted.
    3. Live screening  - conjunctions for one primary object from
       CelesTrak TLEs propagated with sgp4.
"""

from __future__ import annotations

import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import FLOOR, HIGH_RISK, OUTPUT_DIR  # noqa: E402
from src.data import build_events, load_cdms  # noqa: E402
from src.decision import ACTION_MONITOR, ACTION_PLAN, best_threshold, recommend  # noqa: E402
from src.features import build_feature_table  # noqa: E402
from src.screening import load_catalog, parse_tle_text, screen  # noqa: E402

st.set_page_config(
    page_title="Collision-risk forecaster for LEO satellites",
    layout="wide",
)

# resolve against the project root: `streamlit run` may start anywhere
MODEL_PATH = ROOT / OUTPUT_DIR / "model.joblib"
COST_PATH = ROOT / OUTPUT_DIR / "cost_curve.csv"
SIGMA_NOTE = (
    "TLEs carry no covariance; collision probability uses the assumed sigma above."
)


# --------------------------------------------------------------------------
# cached loaders
# --------------------------------------------------------------------------
@st.cache_resource
def load_bundle() -> dict | None:
    """Model + conformal predictor + feature names; None when missing."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def cached_catalog(norad: str, group: str) -> list[tuple[str, str, str]]:
    """TLE download for one primary/group (2 h disk cache inside)."""
    return load_catalog(norad, group)


# --------------------------------------------------------------------------
# Tab 1: risk forecasts
# --------------------------------------------------------------------------
def run_forecasts(bundle: dict, cdms: pd.DataFrame) -> dict:
    """Build events, features, predictions, interval and action."""
    events = build_events(cdms, require_target=False)
    if not events:
        raise ValueError(
            "no events with usable inputs (each event needs at least one "
            "CDM at least 2 days before TCA)"
        )
    X, y, ids = build_feature_table(events)
    X = X.reindex(columns=list(bundle["feature_names"]))
    details = bundle["model"].predict_details(X)
    point = details["point"].to_numpy(dtype=float)
    lo, hi = bundle["conformal"].interval(point)
    return {
        "events": events,
        "ids": ids,
        "y": np.asarray(y, dtype=float),
        "latest": details["latest_risk"].to_numpy(dtype=float),
        "point": point,
        "final": details["final"].to_numpy(dtype=float),
        "p_high": details["p_high_risk"].to_numpy(dtype=float),
        "lo": lo,
        "hi": hi,
        "action": recommend(hi),
    }


def event_plot(out: dict, pos: int):
    """Input risk path + forecast with 90% band at TCA (x reversed)."""
    event = out["events"][pos]
    inputs = event["inputs"]
    point = out["point"][pos]
    lo, hi = out["lo"][pos], out["hi"][pos]

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.plot(
        inputs["time_to_tca"],
        np.maximum(inputs["risk"], FLOOR),
        marker="o",
        markersize=3,
        linewidth=1.0,
        color="0.35",
        label="input CDMs",
    )
    ax.errorbar(
        0.0,
        point,
        yerr=[[max(point - lo, 0.0)], [max(hi - point, 0.0)]],
        fmt="D",
        markersize=5,
        color="black",
        elinewidth=1.5,
        capsize=4,
        label="forecast and 90% band",
    )
    ax.axhline(HIGH_RISK, color="black", linestyle="--", linewidth=1.0,
               label="high-risk threshold (-6)")
    y_true = out["y"][pos]
    if np.isfinite(y_true) and y_true >= FLOOR:
        ax.axhline(y_true, color="0.45", linestyle=":", linewidth=1.0,
                   label="true final risk")

    xmax = float(inputs["time_to_tca"].max())
    ax.set_xlim(xmax + 0.15 * xmax, -0.6)     # TCA on the right
    ax.set_xlabel("Time to closest approach (days, reversed)")
    ax.set_ylabel("Risk, log10(collision probability)")
    ax.set_title(str(event["event_id"]), fontsize=10)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def tab_forecasts(bundle: dict | None) -> None:
    st.header("Risk forecasts")
    if bundle is None:
        st.warning(
            "`outputs/model.joblib` not found. Train first, e.g.\n\n"
            "```\npython train.py --train "
            '"data/Collision Avoidance Challenge - Dataset/'
            'kelvins_competition_data/train_data.csv"\n```'
        )
        return

    uploaded = st.file_uploader("CDM CSV in Kelvins format", type=["csv"])
    if uploaded is None:
        st.info(
            "Upload a CDM csv (required columns: event_id, time_to_tca, risk) "
            "to see forecasts."
        )
        return

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = Path(tmp.name)
    try:
        out = run_forecasts(bundle, load_cdms(tmp_path))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        st.error(f"could not build forecasts: {exc}")
        return
    finally:
        tmp_path.unlink(missing_ok=True)

    n = len(out["ids"])
    n_plan = int(np.sum(out["action"] == ACTION_PLAN))
    n_monitor = int(np.sum(out["action"] == ACTION_MONITOR))
    m1, m2, m3 = st.columns(3)
    m1.metric("Events", n)
    m2.metric("PLAN MANOEUVRE", n_plan)
    m3.metric("MONITOR", n_monitor)

    table = pd.DataFrame(
        {
            "event_id": out["ids"],
            "latest_risk": out["latest"],
            "point_forecast": out["point"],
            "forecast_final_risk": out["final"],
            "p_high_risk": out["p_high"],
            "lower_90": out["lo"],
            "upper_90": out["hi"],
            "action": out["action"],
        }
    )
    if np.isfinite(out["y"]).any():            # only when labels exist
        table["true_final_risk"] = out["y"]
    table["_pos"] = np.arange(n)
    table = table.sort_values(
        "upper_90", ascending=False, kind="mergesort"
    ).reset_index(drop=True)

    show = table.drop(columns="_pos")
    st.dataframe(show, width="stretch", hide_index=True)

    sel = st.selectbox(
        "Event to plot",
        table.index,
        format_func=lambda i: str(table.loc[i, "event_id"]),
    )
    fig = event_plot(out, int(table.loc[sel, "_pos"]))
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


# --------------------------------------------------------------------------
# Tab 2: alert trade-off
# --------------------------------------------------------------------------
def tab_tradeoff() -> None:
    st.header("Alert trade-off")
    if not COST_PATH.exists():
        st.warning(
            "`outputs/cost_curve.csv` not found. Train first: "
            "`python train.py --train <cdm csv>`"
        )
        return
    curve = pd.read_csv(COST_PATH)
    best = best_threshold(curve)

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.plot(
        curve["false_alarms"],
        curve["missed_high_risk"],
        "-",
        color="0.6",
        linewidth=1.0,
        zorder=1,
    )
    ax.scatter(curve["false_alarms"], curve["missed_high_risk"],
               s=26, color="black", zorder=2)
    for _, row in curve.iterrows():
        ax.annotate(
            f"{row['alert_threshold']:.1f}",
            (row["false_alarms"], row["missed_high_risk"]),
            textcoords="offset points",
            xytext=(5, 3),
            fontsize=7,
            color="0.25",
        )
    ax.scatter(
        [best["false_alarms"]],
        [best["missed_high_risk"]],
        s=170,
        marker="*",
        color="black",
        zorder=3,
        label=f"best threshold {best['alert_threshold']:.1f}",
    )
    ax.set_xlabel("False alarms")
    ax.set_ylabel("Missed high-risk events")
    ax.set_title("Alert trade-off (point labels = alert threshold)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)

    def _highlight(row: pd.Series) -> list[str]:
        hit = "background-color: #ffd9d9" if row.name == best.name else ""
        return [hit] * len(row)

    st.dataframe(
        curve.style.apply(_highlight, axis=1),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        f"best_threshold(): alert at {best['alert_threshold']} "
        f"(missed {int(best['missed_high_risk'])}, "
        f"false alarms {int(best['false_alarms'])}, "
        f"total cost {int(best['total_cost'])})"
    )


# --------------------------------------------------------------------------
# Tab 3: live screening
# --------------------------------------------------------------------------
def tab_screening() -> None:
    st.header("Live screening")
    c1, c2, c3, c4 = st.columns(4)
    norad = c1.text_input("Primary NORAD ID", value="44804")
    group = c2.selectbox(
        "CelesTrak group",
        ["active", "last-30-days", "stations", "science", "visual"],
        index=0,
    )
    hours = c3.slider("Window (hours)", 1, 72, 24)
    sigma = c4.slider("Assumed sigma per object (km)", 0.05, 2.0, 0.5, 0.05)
    tle_file = st.file_uploader(
        "…or upload a TLE file (2-line or 3-line)", type=["tle", "txt"]
    )

    if st.button("Run screening", type="primary"):
        if not str(norad).strip().isdigit():
            st.error("Primary NORAD ID must be numeric.")
            return
        with st.spinner("Downloading TLEs, propagating and screening…"):
            try:
                if tle_file is not None:
                    text = tle_file.getvalue().decode("utf-8", errors="replace")
                    tles = parse_tle_text(text)
                else:
                    tles = cached_catalog(str(norad).strip(), group)
                if not tles:
                    st.error("No TLEs loaded for that input.")
                    return
                conjs = screen(
                    tles,
                    str(norad).strip(),
                    datetime.now(timezone.utc),
                    hours=float(hours),
                    sigma_km=float(sigma),
                )
            except ValueError as exc:
                st.error(str(exc))
                return
            except Exception as exc:  # noqa: BLE001 - surfaced in the UI
                st.error(f"screening failed: {exc}")
                return

        if not conjs:
            st.info(
                f"No conjunctions closer than the 5 km screen distance in "
                f"the next {hours:g} h."
            )
        else:
            df = pd.DataFrame(
                {
                    "TCA (UTC)": [
                        c.tca_utc.strftime("%Y-%m-%d %H:%M:%S") for c in conjs
                    ],
                    "secondary": [c.secondary for c in conjs],
                    "NORAD": [c.secondary_norad for c in conjs],
                    "miss km": [c.miss_km for c in conjs],
                    "rel km/s": [c.rel_speed_kms for c in conjs],
                    "Pc": [c.pc for c in conjs],
                    "log10 Pc": [c.log10_pc for c in conjs],
                }
            )
            st.dataframe(df, width="stretch", hide_index=True)

    st.info(SIGMA_NOTE)


# --------------------------------------------------------------------------
# page
# --------------------------------------------------------------------------
def main() -> None:
    st.title("Collision-risk forecaster for LEO satellites")
    bundle = load_bundle()
    tab1, tab2, tab3 = st.tabs(
        ["Risk forecasts", "Alert trade-off", "Live screening"]
    )
    with tab1:
        tab_forecasts(bundle)
    with tab2:
        tab_tradeoff()
    with tab3:
        tab_screening()


if __name__ == "__main__":
    main()
