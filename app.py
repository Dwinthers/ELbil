import io
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional
from zoneinfo import ZoneInfo
import base64

import pandas as pd
import requests
import streamlit as st


# -----------------------------
# Konstanter / tidszoner
# -----------------------------
DK_TZ = ZoneInfo("Europe/Copenhagen")
UTC_TZ = ZoneInfo("UTC")

ENERGI_API = "https://api.energidataservice.dk/dataset/DayAheadPrices"


# -----------------------------
# UI: baggrund (valgfrit)
# -----------------------------
def set_background(image_path: str) -> None:
    p = Path(image_path)
    if not p.exists():
        return
    img_bytes = p.read_bytes()
    b64 = base64.b64encode(img_bytes).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{b64}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        .block-container {{
            background: rgba(10, 10, 10, 0.55);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border-radius: 18px;
            padding: 1.5rem;
            color: #ffffff;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------
# Tariffer (alt manuelt/variabelt)
# -----------------------------
@dataclass
class Tariffer:
    # Default-setup (typisk DK):
    # - Spot: ekskl. moms
    # - Nettarif: inkl. moms
    # - Elafgift: ekskl. moms
    nettarif_kr_pr_kwh: float = 0.10
    elafgift_kr_pr_kwh: float = 0.80
    moms_pct: float = 25.0

    spot_er_ekskl_moms: bool = True
    nettarif_er_inkl_moms: bool = True
    elafgift_er_ekskl_moms: bool = True


# -----------------------------
# Upload parsing
# -----------------------------
def parse_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Læs CSV eller Excel. CSV prøves med , ; og tab som separator."""
    name = (uploaded_file.name or "").lower()

    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)

    raw = uploaded_file.getvalue()

    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=sep)
            if df.shape[1] > 1:
                return df
        except Exception:
            pass

    return pd.read_csv(io.BytesIO(raw))


def pick_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def robust_parse_datetime_utc(series: pd.Series) -> pd.Series:
    """
    Robust parsing af dato/tid. Input antages at være 'Started At (UTC time)'.
    Returnerer timezone-aware UTC timestamps.
    Håndterer både DK-format og ISO.
    """
    s = series.astype(str).str.strip()
    s = s.str.replace("\u00A0", " ", regex=False).str.strip()  # NBSP
    s = s.str.replace("UTC", "", regex=False).str.replace("Z", "", regex=False).str.strip()

    # Først dayfirst (dansk)
    dt = pd.to_datetime(s, errors="coerce", dayfirst=True)

    # Fallback formats
    mask = dt.isna()
    if mask.any():
        candidates = s[mask]
        fmts = [
            "%d.%m.%Y %H:%M",
            "%d.%m.%Y %H:%M:%S",
            "%d-%m-%Y %H:%M",
            "%d/%m/%Y %H:%M",
            "%Y-%m-%d %H:%M",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M:%S.%f",
        ]
        parsed = pd.Series([pd.NaT] * len(candidates), index=candidates.index, dtype="datetime64[ns]")
        for fmt in fmts:
            parsed = parsed.fillna(pd.to_datetime(candidates, format=fmt, errors="coerce"))
        dt.loc[mask] = parsed

    # Lokaliser/konverter til UTC
    if getattr(dt.dt, "tz", None) is None:
        dt = dt.dt.tz_localize(UTC_TZ, nonexistent="shift_forward", ambiguous="NaT")
    else:
        dt = dt.dt.tz_convert(UTC_TZ)

    return dt


# -----------------------------
# Spotpriser DK1 (DayAheadPrices)
# -----------------------------
@st.cache_data(ttl=60 * 60)
def fetch_spot_dk1_day_ahead(start_d: date, end_d: date) -> pd.DataFrame:
    """
    Henter DK1 spot for [start_d, end_d] inklusiv.
    Forventer kolonner: TimeDK, DayAheadPriceDKK (DKK/MWh)
    Returnerer: Dato, Time (0-23), Spot_kr_pr_kwh
    """
    start_str = start_d.strftime("%Y-%m-%d")
    end_str = (end_d + timedelta(days=1)).strftime("%Y-%m-%d")  # end eksklusiv

    params = {
        "offset": 0,
        "limit": 200000,
        "start": start_str,
        "end": end_str,
        "filter": json.dumps({"PriceArea": ["DK1"]}),
        "sort": "TimeDK ASC",
        "timezone": "dk",
    }

    r = requests.get(ENERGI_API, params=params, timeout=30)
    r.raise_for_status()
    payload = r.json()
    records = payload.get("records", [])
    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)

    if "TimeDK" not in df.columns or "DayAheadPriceDKK" not in df.columns:
        raise ValueError("API-respons mangler forventede kolonner (TimeDK og/eller DayAheadPriceDKK).")

    df["TimeDK"] = pd.to_datetime(df["TimeDK"], errors="coerce")
    df = df.dropna(subset=["TimeDK"])

    df["Spot_kr_pr_kwh"] = pd.to_numeric(df["DayAheadPriceDKK"], errors="coerce") / 1000.0
    df["Dato"] = df["TimeDK"].dt.date
    df["Time"] = df["TimeDK"].dt.hour

    return df[["Dato", "Time", "Spot_kr_pr_kwh"]]


def compute_nat_gns(priser: pd.DataFrame) -> pd.DataFrame:
    """Natinterval: 00:00 ≤ tid < 06:00 (DK tid). Gennemsnit pr. dato."""
    nat = priser[(priser["Time"] >= 0) & (priser["Time"] < 6)].copy()
    out = (
        nat.groupby("Dato", as_index=False)["Spot_kr_pr_kwh"]
        .mean()
        .rename(columns={"Spot_kr_pr_kwh": "Spot_nat_gns_kr_pr_kwh"})
    )
    return out


# -----------------------------
# Excel export
# -----------------------------
def build_excel(df_detaljer: pd.DataFrame, df_oversigt: pd.DataFrame) -> bytes:
    df_detaljer_x = df_detaljer.copy()
    df_oversigt_x = df_oversigt.copy()

    for df in (df_detaljer_x, df_oversigt_x):
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_datetime64tz_dtype(s):
                df[col] = s.dt.tz_localize(None)

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_oversigt_x.to_excel(writer, index=False, sheet_name="Oversigt")
        df_detaljer_x.to_excel(writer, index=False, sheet_name="Detaljer")
    return output.getvalue()


# -----------------------------
# Moms helper
# -----------------------------
def apply_moms(kr_pr_kwh: pd.Series | float, moms_pct: float) -> pd.Series | float:
    return kr_pr_kwh * (1.0 + moms_pct / 100.0)


# -----------------------------
# App
# -----------------------------
def main():
    st.set_page_config(page_title="Elbil-opladning (DK1 natpris)", layout="wide")
    set_background("assets/bg_g6.jpg")

    st.title("Elbil-opladning – DK1 natpris (00–06) + variable tariffer")
    st.caption("Du kan vælge enten en måned (fra dine data) eller en fri periode (dato fra/til).")

    with st.sidebar:
        st.header("Tariffer og afgifter (manuel)")
        nettarif = st.number_input("Nettarif (kr/kWh)", min_value=0.0, value=0.10, step=0.01)
        elafgift = st.number_input("Elafgift (kr/kWh)", min_value=0.0, value=0.80, step=0.01)
        moms = st.number_input("Moms (%)", min_value=0.0, value=25.0, step=0.1)

        st.divider()
        st.subheader("Hvad er inkl/ekskl moms?")
        spot_ex = st.checkbox("Spotpris er ekskl. moms", value=True)
        nett_incl = st.checkbox("Nettarif er inkl. moms", value=True)
        elafg_ex = st.checkbox("Elafgift er ekskl. moms", value=True)

        tar = Tariffer(
            nettarif_kr_pr_kwh=float(nettarif),
            elafgift_kr_pr_kwh=float(elafgift),
            moms_pct=float(moms),
            spot_er_ekskl_moms=spot_ex,
            nettarif_er_inkl_moms=nett_incl,
            elafgift_er_ekskl_moms=elafg_ex,
        )

        st.divider()
        st.subheader("Kørsel (EV)")
        km_i_perioden = st.number_input("Antal km i perioden (EV)", min_value=0.0, value=0.0, step=10.0)

        st.divider()
        st.subheader("Sammenligning: Dieselbil")
        diesel_km_l = st.number_input("Dieselbil: km/l", min_value=0.1, value=18.0, step=0.5)
        diesel_pr_l = st.number_input("Dieselpris: kr/l", min_value=0.0, value=15.0, step=0.1)

    uploaded = st.file_uploader("Upload ladehistorik (CSV eller Excel)", type=["csv", "xlsx", "xls"])
    if not uploaded:
        st.info("Upload en fil for at starte.")
        st.caption("Forventede kolonner: 'Consumed kWh' og 'Started At (UTC time)'.")
        return

    df_raw = parse_uploaded_file(uploaded)
    if df_raw.empty:
        st.error("Filen indeholder ingen data-rækker (kun overskrifter).")
        st.stop()

    with st.expander("Vis de første 10 rækker (rå data)"):
        st.dataframe(df_raw.head(10), use_container_width=True)

    col_kwh = pick_col(df_raw, ["Consumed kWh", "Consumed_kWh", "kWh", "Energy (kWh)"])
    col_start = pick_col(df_raw, ["Started At (UTC time)", "Started At (UTC)", "Started At", "Start", "StartedAtUTC"])

    if not col_kwh or not col_start:
        st.error("Jeg kunne ikke finde de nødvendige kolonner i filen.")
        st.write("Kolonner i filen:", list(df_raw.columns))
        st.stop()

    df = df_raw.copy()

    # kWh: håndtér decimal-komma
    df["Consumed_kWh"] = (
        df[col_kwh]
        .astype(str)
        .str.replace(",", ".", regex=False)
        .pipe(pd.to_numeric, errors="coerce")
    )

    df["StartedAt_UTC"] = robust_parse_datetime_utc(df[col_start])
    df = df.dropna(subset=["Consumed_kWh", "StartedAt_UTC"])
    df = df[df["Consumed_kWh"] > 0].copy()

    if df.empty:
        st.error("Efter oprydning er der ingen gyldige rækker (tjek kWh og datoformat).")
        st.stop()

    # UTC -> DK
    df["StartedAt_DK"] = df["StartedAt_UTC"].dt.tz_convert(DK_TZ)
    df["Dato"] = df["StartedAt_DK"].dt.date
    df["Klokkeslæt"] = df["StartedAt_DK"].dt.strftime("%H:%M")
    df["Time"] = df["StartedAt_DK"].dt.hour
    df["ÅrMåned"] = df["StartedAt_DK"].dt.strftime("%Y-%m")
    df["Starter_i_00_06"] = (df["Time"] >= 0) & (df["Time"] < 6)

    # ---------- Vælg måned eller periode ----------
    st.subheader("Vælg måned eller periode")
    mode = st.radio("Vælg filter", ["Måned", "Periode"], horizontal=True)

    df_sel: pd.DataFrame

    if mode == "Måned":
        months = sorted(df["ÅrMåned"].unique())
        valgt = st.selectbox("Vælg måned", months, index=len(months) - 1)
        df_sel = df[df["ÅrMåned"] == valgt].copy()
        periode_label = valgt
    else:
        min_all = df["Dato"].min()
        max_all = df["Dato"].max()
        c1, c2 = st.columns(2)
        with c1:
            fra = st.date_input("Fra dato", value=min_all, min_value=min_all, max_value=max_all)
        with c2:
            til = st.date_input("Til dato", value=max_all, min_value=min_all, max_value=max_all)

        if til < fra:
            st.error("Til-dato kan ikke være før Fra-dato.")
            st.stop()

        df_sel = df[(df["Dato"] >= fra) & (df["Dato"] <= til)].copy()
        periode_label = f"{fra.isoformat()} til {til.isoformat()}"

    if df_sel.empty:
        st.warning("Ingen rækker i den valgte måned/periode.")
        st.stop()

    min_d = df_sel["Dato"].min()
    max_d = df_sel["Dato"].max()

    # ---------- Hent spotpriser ----------
    try:
        priser = fetch_spot_dk1_day_ahead(min_d, max_d)
    except Exception as e:
        st.error(f"Kunne ikke hente spotpriser (DayAheadPrices): {e}")
        st.stop()

    if priser.empty:
        st.error("Spotpris-data kom tilbage tomt for den valgte periode.")
        st.stop()

    nat_gns = compute_nat_gns(priser)
    df_sel = df_sel.merge(nat_gns, on="Dato", how="left")

    if df_sel["Spot_nat_gns_kr_pr_kwh"].isna().any():
        st.warning("Nogle datoer mangler natpris (spotdata mangler). De rækker får NaN i beregninger.")

    # ---------- Prisberegning ----------
    df_sel["Spot_nat_kr_pr_kwh"] = df_sel["Spot_nat_gns_kr_pr_kwh"]
    if tar.spot_er_ekskl_moms:
        df_sel["Spot_nat_kr_pr_kwh"] = apply_moms(df_sel["Spot_nat_kr_pr_kwh"], tar.moms_pct)

    df_sel["Nettarif_kr_pr_kwh"] = tar.nettarif_kr_pr_kwh
    if not tar.nettarif_er_inkl_moms:
        df_sel["Nettarif_kr_pr_kwh"] = apply_moms(df_sel["Nettarif_kr_pr_kwh"], tar.moms_pct)

    df_sel["Elafgift_kr_pr_kwh"] = tar.elafgift_kr_pr_kwh
    if tar.elafgift_er_ekskl_moms:
        df_sel["Elafgift_kr_pr_kwh"] = apply_moms(df_sel["Elafgift_kr_pr_kwh"], tar.moms_pct)

    df_sel["Total_pris_kr_pr_kwh"] = (
        df_sel["Spot_nat_kr_pr_kwh"]
        + df_sel["Nettarif_kr_pr_kwh"]
        + df_sel["Elafgift_kr_pr_kwh"]
    )

    df_sel["Kr_pr_opladning"] = df_sel["Consumed_kWh"] * df_sel["Total_pris_kr_pr_kwh"]
    df_sel = df_sel.sort_values("StartedAt_DK")
    df_sel["Akkumuleret_kr"] = df_sel["Kr_pr_opladning"].cumsum()

    # ---------- Oversigt EV ----------
    total_kwh = float(df_sel["Consumed_kWh"].sum())
    total_kr = float(df_sel["Kr_pr_opladning"].sum())
    gns_kr_kwh = float(total_kr / total_kwh) if total_kwh else 0.0

    km_pr_kwh = float(km_i_perioden / total_kwh) if total_kwh and km_i_perioden else 0.0
    kr_pr_km_ev = float(total_kr / km_i_perioden) if km_i_perioden else 0.0

    # ---------- Diesel sammenligning ----------
    diesel_kr_pr_km = float(diesel_pr_l / diesel_km_l) if diesel_km_l else 0.0
    diesel_total_kr = float(diesel_kr_pr_km * km_i_perioden) if km_i_perioden else 0.0
    besparelse_kr = float(diesel_total_kr - total_kr) if km_i_perioden else 0.0

    st.subheader("Oversigt (EV + Diesel-sammenligning)")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("EV: kWh i alt", f"{total_kwh:.2f}")
    c2.metric("EV: Kr i alt", f"{total_kr:.2f}")
    c3.metric("EV: Gns. kr/kWh", f"{gns_kr_kwh:.3f}")
    c4.metric("EV: km/kWh", f"{km_pr_kwh:.2f}")
    c5.metric("EV: kr/km", f"{kr_pr_km_ev:.2f}")
    c6.metric("Diesel: kr/km", f"{diesel_kr_pr_km:.2f}")

    st.caption("Diesel: kr/km = dieselpris (kr/l) / km pr liter (km/l).")

    oversigt = pd.DataFrame(
        {
            "Periode": [periode_label],
            "km i perioden": [float(km_i_perioden)],
            "EV kWh i alt": [total_kwh],
            "EV kr i alt": [total_kr],
            "EV gns kr/kWh": [gns_kr_kwh],
            "EV km/kWh": [km_pr_kwh],
            "EV kr/km": [kr_pr_km_ev],
            "Diesel km/l": [float(diesel_km_l)],
            "Diesel kr/l": [float(diesel_pr_l)],
            "Diesel kr/km": [diesel_kr_pr_km],
            "Diesel kr i alt": [diesel_total_kr],
            "Besparelse (diesel - EV) kr": [besparelse_kr],
        }
    )
    st.dataframe(oversigt, use_container_width=True)

    # ---------- Detaljer ----------
    st.subheader("Detaljer (hver opladning)")
    df_show = df_sel[
        [
            "StartedAt_DK",
            "Dato",
            "Klokkeslæt",
            "Starter_i_00_06",
            "Consumed_kWh",
            "Spot_nat_gns_kr_pr_kwh",
            "Spot_nat_kr_pr_kwh",
            "Nettarif_kr_pr_kwh",
            "Elafgift_kr_pr_kwh",
            "Total_pris_kr_pr_kwh",
            "Kr_pr_opladning",
            "Akkumuleret_kr",
        ]
    ].copy()

    df_show = df_show.rename(
        columns={
            "StartedAt_DK": "Start (DK tid)",
            "Starter_i_00_06": "Starter i 00–06",
            "Consumed_kWh": "Forbrugt (kWh)",
            "Spot_nat_gns_kr_pr_kwh": "Spot nat gns (kr/kWh, rå)",
            "Spot_nat_kr_pr_kwh": "Spot nat (kr/kWh)",
            "Nettarif_kr_pr_kwh": "Nettarif (kr/kWh)",
            "Elafgift_kr_pr_kwh": "Elafgift (kr/kWh)",
            "Total_pris_kr_pr_kwh": "Total (kr/kWh)",
            "Kr_pr_opladning": "Pris pr. opladning (kr)",
            "Akkumuleret_kr": "Akkumuleret (kr)",
        }
    )

    st.dataframe(df_show, use_container_width=True, height=520)

    if (~df_sel["Starter_i_00_06"]).any():
        st.info("Nogle opladninger starter udenfor 00–06. De prissættes stadig med nattens gennemsnit for datoen.")

    # ---------- Download Excel ----------
    excel_bytes = build_excel(df_show, oversigt)
    st.download_button(
        label="Download Excel (oversigt + detaljer)",
        data=excel_bytes,
        file_name=f"opladning_{periode_label.replace(' ', '_')}_dk1_natpris.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


if __name__ == "__main__":
    main()