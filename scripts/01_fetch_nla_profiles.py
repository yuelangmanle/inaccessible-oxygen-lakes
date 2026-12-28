#!/usr/bin/env python3
"""
01_fetch_nla_profiles.py
Live acquisition, rigorous QC screening, and multi-cycle harmonization of ALL 4
US EPA National Lakes Assessment (NLA) surveys (2007, 2012, 2017, 2022) for:
  "When Oxygen Is Present but Inaccessible: Can Mixing Restore Cold-Water
   Refuges in Stratified Lakes?"

Outputs:
  - data/processed/nla_profiles_clean.csv   (QC-passed depth-T-DO profiles)
  - data/processed/nla_visits_metadata.csv  (harmonized site, morphometry, chemistry, trophic metadata)
  - data/nla_qc_summary.json                (step-by-step QC attrition & cycle/repeat-lake summary)
"""

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
QC_SUMMARY_PATH = BASE_DIR / "data" / "nla_qc_summary.json"

URLS = {
    "nla2022_profile.csv": "https://www.epa.gov/system/files/other-files/2024-08/nla2022_profile_wide.csv",
    "nla2022_siteinfo.csv": "https://www.epa.gov/system/files/other-files/2024-08/nla22_siteinfo.csv",
    "nla2022_waterchem.csv": "https://www.epa.gov/system/files/other-files/2024-08/nla22_waterchem_wide.csv",
    "nla2022_cond.csv": "https://www.epa.gov/system/files/other-files/2024-08/nla22_condition_combined_2024-08-13_0.csv",
    "nla2017_profile.csv": "https://www.epa.gov/sites/default/files/2021-04/nla_2017_profile-data.csv",
    "nla2017_siteinfo.csv": "https://www.epa.gov/sites/default/files/2021-04/nla_2017_site_information-data.csv",
    "nla2017_waterchem.csv": "https://www.epa.gov/sites/default/files/2021-04/nla_2017_water_chemistry_chla-data.csv",
    "nla2012_profile.csv": "https://www.epa.gov/system/files/other-files/2024-09/nla2012_profile_wide.csv",
    "nla2012_siteinfo.csv": "https://www.epa.gov/sites/default/files/2016-12/nla2012_wide_siteinfo_08232016.csv",
    "nla2012_waterchem.csv": "https://www.epa.gov/sites/default/files/2016-12/nla2012_waterchem_wide.csv",
    "nla2012_chla.csv": "https://www.epa.gov/sites/default/files/2016-11/nla2012_chla_wide.csv",
    "nla2007_profile.csv": "https://www.epa.gov/sites/default/files/2013-09/nla2007_profile_20091008.csv",
    "nla2007_siteinfo.csv": "https://www.epa.gov/sites/default/files/2014-01/nla2007_sampledlakeinformation_20091113.csv",
    "nla2007_waterchem.csv": "https://www.epa.gov/sites/default/files/2014-10/nla2007_chemical_conditionestimates_20091123.csv",
    "nla_all_pop.csv": "https://www.epa.gov/system/files/other-files/2024-08/nla2007-2022_data_forpopestimates_indexvisits_probsites_0.csv",
}

ECO9_NAMES = {
    "CPL": "Coastal Plains",
    "NAP": "Northern Appalachians",
    "NPL": "Northern Plains",
    "SAP": "Southern Appalachians",
    "SPL": "Southern Plains",
    "TPL": "Temperate Plains",
    "UMW": "Upper Midwest",
    "WMT": "Western Mountains",
    "XER": "Xeric",
}


def fetch_all(force=False):
    os.makedirs(RAW_DIR, exist_ok=True)
    for fn, url in URLS.items():
        dst = os.path.join(RAW_DIR, fn)
        if force or not os.path.exists(dst) or os.path.getsize(dst) == 0:
            print(f"[FETCH] {fn}")
            subprocess.run(["curl", "-fSL", "--retry", "3", url, "-o", dst], check=True)
        else:
            print(f"[CACHE] {fn} ({os.path.getsize(dst):,} B)")


def classify_trophic_chla(chla):
    """Standard US EPA NLA chlorophyll-a trophic state thresholds (ug/L)."""
    if pd.isna(chla) or chla < 0:
        return np.nan
    if chla <= 2.0:
        return "Oligotrophic"
    elif chla <= 7.0:
        return "Mesotrophic"
    elif chla <= 30.0:
        return "Eutrophic"
    else:
        return "Hypereutrophic"


def read_csv_safe(path):
    try:
        return pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, low_memory=False, encoding="latin1")


def load_cycle_2007():
    prof = read_csv_safe(os.path.join(RAW_DIR, "nla2007_profile.csv"))
    site = read_csv_safe(os.path.join(RAW_DIR, "nla2007_siteinfo.csv"))
    chem = read_csv_safe(os.path.join(RAW_DIR, "nla2007_waterchem.csv"))

    raw_rows = len(prof)
    prof["visit_no"] = pd.to_numeric(prof["VISIT_NO"], errors="coerce").fillna(1).astype(int)
    prof["visit_key"] = "2007_" + prof["SITE_ID"].astype(str) + "_V" + prof["visit_no"].astype(str)
    raw_visits = prof["visit_key"].nunique()

    # Screen suspect QA flags (exclude X, F1, F2, U; keep blank and K)
    flag_str = prof["FLAG_PROFILE"].fillna("").astype(str)
    bad_flag = flag_str.str.contains(r"X|F1|F2|U", regex=True)
    prof = prof[~bad_flag].copy()
    after_flag_rows = len(prof)

    p = pd.DataFrame({
        "visit_key": prof["visit_key"],
        "cycle": 2007,
        "site_id": prof["SITE_ID"].astype(str),
        "visit_no": prof["visit_no"],
        "depth_m": pd.to_numeric(prof["DEPTH"], errors="coerce"),
        "temp_c": pd.to_numeric(prof["TEMP_FIELD"], errors="coerce"),
        "do_mgl": pd.to_numeric(prof["DO_FIELD"], errors="coerce"),
        "index_site_depth_m": np.nan,
        "date_col": prof["DATE_PROFILE"].astype(str),
    })

    # Siteinfo harmonization
    site["visit_no"] = pd.to_numeric(site["VISIT_NO"], errors="coerce").fillna(1).astype(int)
    site["visit_key"] = "2007_" + site["SITE_ID"].astype(str) + "_V" + site["visit_no"].astype(str)
    site = site.drop_duplicates("visit_key")

    chem["visit_no"] = pd.to_numeric(chem["VISIT_NO"], errors="coerce").fillna(1).astype(int)
    chem["visit_key"] = "2007_" + chem["SITE_ID"].astype(str) + "_V" + chem["visit_no"].astype(str)
    chem = chem.drop_duplicates("visit_key")

    # 2007 NTL is in ug/L (check median; convert to mg/L if median > 50)
    ntl_raw = pd.to_numeric(chem["NTL"], errors="coerce")
    ntl_mgl = ntl_raw / 1000.0 if ntl_raw.median() > 50 else ntl_raw

    meta = pd.DataFrame({
        "visit_key": site["visit_key"],
        "cycle": 2007,
        "site_id": site["SITE_ID"].astype(str),
        "unique_id": np.nan,  # filled from nla_all_pop crosswalk
        "visit_no": site["visit_no"],
        "date_col": site["DATE_COL"].astype(str),
        "state": site["ST"].astype(str),
        "ag_eco9": site["WSA_ECO9"].astype(str),
        "lat": pd.to_numeric(site["LAT_DD"], errors="coerce"),
        "lon": pd.to_numeric(site["LON_DD"], errors="coerce"),
        "area_ha": pd.to_numeric(site["AREA_HA"], errors="coerce"),
        "max_depth_site_m": pd.to_numeric(site["DEPTHMAX"], errors="coerce"),
        "lake_origin": site["LAKE_ORIGIN"].astype(str),
        "wgt_tp": pd.to_numeric(site["WGT_NLA"], errors="coerce"),
    })
    chem_sub = pd.DataFrame({
        "visit_key": chem["visit_key"],
        "ptl_ugl": pd.to_numeric(chem["PTL"], errors="coerce"),
        "chla_ugl": pd.to_numeric(chem["CHLA"], errors="coerce"),
        "ntl_mgl": ntl_mgl,
    })
    meta = meta.merge(chem_sub, on="visit_key", how="left")
    return p, meta, {"raw_rows": raw_rows, "raw_visits": raw_visits, "after_qa_flag_rows": after_flag_rows}


def load_cycle_2012():
    prof = read_csv_safe(os.path.join(RAW_DIR, "nla2012_profile.csv"))
    site = read_csv_safe(os.path.join(RAW_DIR, "nla2012_siteinfo.csv"))
    chem = read_csv_safe(os.path.join(RAW_DIR, "nla2012_waterchem.csv"))
    chla = read_csv_safe(os.path.join(RAW_DIR, "nla2012_chla.csv"))

    raw_rows = len(prof)
    prof["visit_no"] = pd.to_numeric(prof["VISIT_NO"], errors="coerce").fillna(1).astype(int)
    prof["visit_key"] = "2012_" + prof["SITE_ID"].astype(str) + "_V" + prof["visit_no"].astype(str)
    raw_visits = prof["visit_key"].nunique()

    p = pd.DataFrame({
        "visit_key": prof["visit_key"],
        "cycle": 2012,
        "site_id": prof["SITE_ID"].astype(str),
        "visit_no": prof["visit_no"],
        "depth_m": pd.to_numeric(prof["DEPTH"], errors="coerce"),
        "temp_c": pd.to_numeric(prof["TEMPERATURE"], errors="coerce"),
        "do_mgl": pd.to_numeric(prof["OXYGEN"], errors="coerce"),
        "index_site_depth_m": pd.to_numeric(prof["INDEX_SITE_DEPTH"], errors="coerce"),
        "date_col": prof["DATE_COL"].astype(str),
    })

    site["visit_no"] = pd.to_numeric(site["VISIT_NO"], errors="coerce").fillna(1).astype(int)
    site["visit_key"] = "2012_" + site["SITE_ID"].astype(str) + "_V" + site["visit_no"].astype(str)
    site = site.drop_duplicates("visit_key")

    # Map UNIQUE_ID from profile if present
    uid_map = prof[["visit_key", "UNIQUE_ID"]].dropna().drop_duplicates("visit_key").set_index("visit_key")["UNIQUE_ID"]

    chem_sub = chem[["UID", "PTL_RESULT", "NTL_RESULT"]].drop_duplicates("UID").copy()
    chem_sub["ptl_ugl"] = pd.to_numeric(chem_sub["PTL_RESULT"], errors="coerce")
    chem_sub["ntl_mgl"] = pd.to_numeric(chem_sub["NTL_RESULT"], errors="coerce")

    chla_col = "CHLX_RESULT" if "CHLX_RESULT" in chla.columns else "CHLL_RESULT"
    chla_sub = chla[["UID", chla_col]].drop_duplicates("UID").copy()
    chla_sub["chla_ugl"] = pd.to_numeric(chla_sub[chla_col], errors="coerce")

    site = site.merge(chem_sub[["UID", "ptl_ugl", "ntl_mgl"]], on="UID", how="left")
    site = site.merge(chla_sub[["UID", "chla_ugl"]], on="UID", how="left")

    eco_col = "AGGR_ECO9_2015" if "AGGR_ECO9_2015" in site.columns else "FW_ECO9"
    state_col = "STATE" if "STATE" in site.columns else ("PSTL_CODE" if "PSTL_CODE" in site.columns else "ST")
    wgt_col = "WGT_ALL" if "WGT_ALL" in site.columns else ("WGT_NLA" if "WGT_NLA" in site.columns else None)

    meta = pd.DataFrame({
        "visit_key": site["visit_key"],
        "cycle": 2012,
        "site_id": site["SITE_ID"].astype(str),
        "unique_id": site["visit_key"].map(uid_map),
        "visit_no": site["visit_no"],
        "date_col": site["DATE_COL"].astype(str),
        "state": site[state_col].astype(str) if state_col in site.columns else np.nan,
        "ag_eco9": site[eco_col].astype(str),
        "lat": pd.to_numeric(site["LAT_DD83"], errors="coerce"),
        "lon": pd.to_numeric(site["LON_DD83"], errors="coerce"),
        "area_ha": pd.to_numeric(site["AREA_HA"], errors="coerce"),
        "max_depth_site_m": np.nan,
        "lake_origin": site["LAKE_ORIGIN"].astype(str) if "LAKE_ORIGIN" in site.columns else np.nan,
        "wgt_tp": pd.to_numeric(site[wgt_col], errors="coerce") if wgt_col else np.nan,
        "ptl_ugl": site["ptl_ugl"],
        "chla_ugl": site["chla_ugl"],
        "ntl_mgl": site["ntl_mgl"],
    })
    return p, meta, {"raw_rows": raw_rows, "raw_visits": raw_visits, "after_qa_flag_rows": raw_rows}


def load_cycle_2017():
    prof = read_csv_safe(os.path.join(RAW_DIR, "nla2017_profile.csv"))
    site = read_csv_safe(os.path.join(RAW_DIR, "nla2017_siteinfo.csv"))
    chem = read_csv_safe(os.path.join(RAW_DIR, "nla2017_waterchem.csv"))

    raw_rows = len(prof)
    prof["visit_no"] = pd.to_numeric(prof["VISIT_NO"], errors="coerce").fillna(1).astype(int)
    prof["visit_key"] = "2017_" + prof["SITE_ID"].astype(str) + "_V" + prof["visit_no"].astype(str)
    raw_visits = prof["visit_key"].nunique()

    # Screen suspect QA flags if present
    if "FLAG" in prof.columns:
        fstr = prof["FLAG"].fillna("").astype(str)
        prof = prof[~fstr.str.contains(r"NR|Q|X", regex=True)].copy()
    after_flag_rows = len(prof)

    p = pd.DataFrame({
        "visit_key": prof["visit_key"],
        "cycle": 2017,
        "site_id": prof["SITE_ID"].astype(str),
        "visit_no": prof["visit_no"],
        "depth_m": pd.to_numeric(prof["DEPTH"], errors="coerce"),
        "temp_c": pd.to_numeric(prof["TEMPERATURE"], errors="coerce"),
        "do_mgl": pd.to_numeric(prof["OXYGEN"], errors="coerce"),
        "index_site_depth_m": pd.to_numeric(prof["INDEX_SITE_DEPTH"], errors="coerce"),
        "date_col": prof["DATE_COL"].astype(str),
    })

    site["visit_no"] = pd.to_numeric(site["VISIT_NO"], errors="coerce").fillna(1).astype(int)
    site["visit_key"] = "2017_" + site["SITE_ID"].astype(str) + "_V" + site["visit_no"].astype(str)
    site = site.drop_duplicates("visit_key")

    # Pivot 2017 long-format waterchem for PTL, CHLA, NTL
    chem["RESULT_NUM"] = pd.to_numeric(chem["RESULT"], errors="coerce")
    c_sub = chem[chem["ANALYTE"].isin(["PTL", "CHLA", "NTL"])].pivot_table(
        index="UID", columns="ANALYTE", values="RESULT_NUM", aggfunc="first"
    ).reset_index()
    site = site.merge(c_sub, on="UID", how="left")

    state_col = "PSTL_CODE" if "PSTL_CODE" in site.columns else ("STATE" if "STATE" in site.columns else "STATE_NM")
    meta = pd.DataFrame({
        "visit_key": site["visit_key"],
        "cycle": 2017,
        "site_id": site["SITE_ID"].astype(str),
        "unique_id": site["UNIQUE_ID"].astype(str),
        "visit_no": site["visit_no"],
        "date_col": site["DATE_COL"].astype(str),
        "state": site[state_col].astype(str) if state_col in site.columns else np.nan,
        "ag_eco9": site["AG_ECO9"].astype(str),
        "lat": pd.to_numeric(site["LAT_DD83"], errors="coerce"),
        "lon": pd.to_numeric(site["LON_DD83"], errors="coerce"),
        "area_ha": pd.to_numeric(site["AREA_HA"], errors="coerce"),
        "max_depth_site_m": np.nan,
        "lake_origin": site["LAKE_ORGN"].astype(str),
        "wgt_tp": pd.to_numeric(site["WGT_TP_EXTENT"], errors="coerce"),
        "ptl_ugl": site["PTL"] if "PTL" in site.columns else np.nan,
        "chla_ugl": site["CHLA"] if "CHLA" in site.columns else np.nan,
        "ntl_mgl": site["NTL"] if "NTL" in site.columns else np.nan,
    })
    return p, meta, {"raw_rows": raw_rows, "raw_visits": raw_visits, "after_qa_flag_rows": after_flag_rows}


def load_cycle_2022():
    prof = read_csv_safe(os.path.join(RAW_DIR, "nla2022_profile.csv"))
    site = read_csv_safe(os.path.join(RAW_DIR, "nla2022_siteinfo.csv"))
    chem = read_csv_safe(os.path.join(RAW_DIR, "nla2022_waterchem.csv"))

    raw_rows = len(prof)
    prof["visit_no"] = pd.to_numeric(prof["VISIT_NO"], errors="coerce").fillna(1).astype(int)
    prof["visit_key"] = "2022_" + prof["SITE_ID"].astype(str) + "_V" + prof["visit_no"].astype(str)
    raw_visits = prof["visit_key"].nunique()

    # Screen suspect QA flags on OXYGEN or TEMPERATURE ('Q', 'NR')
    bad_o = prof["OXYGEN_NARS_FLAG"].fillna("").astype(str).isin(["Q", "NR"])
    bad_t = prof["TEMPERATURE_NARS_FLAG"].fillna("").astype(str).isin(["Q", "NR"])
    prof = prof[~(bad_o | bad_t)].copy()
    after_flag_rows = len(prof)

    p = pd.DataFrame({
        "visit_key": prof["visit_key"],
        "cycle": 2022,
        "site_id": prof["SITE_ID"].astype(str),
        "visit_no": prof["visit_no"],
        "depth_m": pd.to_numeric(prof["DEPTH"], errors="coerce"),
        "temp_c": pd.to_numeric(prof["TEMPERATURE"], errors="coerce"),
        "do_mgl": pd.to_numeric(prof["OXYGEN"], errors="coerce"),
        "index_site_depth_m": pd.to_numeric(prof["INDEX_SITE_DEPTH"], errors="coerce"),
        "date_col": prof["DATE_COL"].astype(str),
    })

    site["visit_no"] = pd.to_numeric(site["VISIT_NO"], errors="coerce").fillna(1).astype(int)
    site["visit_key"] = "2022_" + site["SITE_ID"].astype(str) + "_V" + site["visit_no"].astype(str)
    site = site.drop_duplicates("visit_key")

    chem_sub = chem[["UID", "PTL_RESULT", "CHLA_RESULT", "NTL_RESULT"]].drop_duplicates("UID").copy()
    chem_sub["ptl_ugl"] = pd.to_numeric(chem_sub["PTL_RESULT"], errors="coerce")
    chem_sub["chla_ugl"] = pd.to_numeric(chem_sub["CHLA_RESULT"], errors="coerce")
    chem_sub["ntl_mgl"] = pd.to_numeric(chem_sub["NTL_RESULT"], errors="coerce")
    site = site.merge(chem_sub[["UID", "ptl_ugl", "chla_ugl", "ntl_mgl"]], on="UID", how="left")

    state_col = "PSTL_CODE" if "PSTL_CODE" in site.columns else "STATES"
    meta = pd.DataFrame({
        "visit_key": site["visit_key"],
        "cycle": 2022,
        "site_id": site["SITE_ID"].astype(str),
        "unique_id": site["UNIQUE_ID"].astype(str),
        "visit_no": site["visit_no"],
        "date_col": site["DATE_COL"].astype(str),
        "state": site[state_col].astype(str),
        "ag_eco9": site["AG_ECO9"].astype(str),
        "lat": pd.to_numeric(site["LAT_DD83"], errors="coerce"),
        "lon": pd.to_numeric(site["LON_DD83"], errors="coerce"),
        "area_ha": pd.to_numeric(site["AREA_HA"], errors="coerce"),
        "max_depth_site_m": np.nan,
        "lake_origin": site["LAKE_ORGN"].astype(str),
        "wgt_tp": pd.to_numeric(site["WGT_TP_EXT_NLA"], errors="coerce"),
        "ptl_ugl": site["ptl_ugl"],
        "chla_ugl": site["chla_ugl"],
        "ntl_mgl": site["ntl_mgl"],
    })
    return p, meta, {"raw_rows": raw_rows, "raw_visits": raw_visits, "after_qa_flag_rows": after_flag_rows}


def harmonize_and_qc():
    loaders = {
        2007: load_cycle_2007,
        2012: load_cycle_2012,
        2017: load_cycle_2017,
        2022: load_cycle_2022,
    }
    profs, metas = [], []
    cycle_summary = {}
    for cyc, fn in loaders.items():
        p, m, aud = fn()
        profs.append(p)
        metas.append(m)
        cycle_summary[str(cyc)] = aud

    prof_all = pd.concat(profs, ignore_index=True)
    meta_all = pd.concat(metas, ignore_index=True).drop_duplicates("visit_key")

    # Enrich with official EPA 2007-2022 harmonized crosswalk (UNIQUE_ID, TROPHIC_STATE, WGT_TP, PTL, CHLA)
    pop = read_csv_safe(os.path.join(RAW_DIR, "nla_all_pop.csv"))
    pop["cycle"] = pd.to_numeric(pop["DSGN_CYCLE"], errors="coerce").astype("Int64")
    pop["visit_no"] = pd.to_numeric(pop["VISIT_NO"], errors="coerce").fillna(1).astype(int)
    pop["visit_key"] = pop["cycle"].astype(str) + "_" + pop["SITE_ID"].astype(str) + "_V" + pop["visit_no"].astype(str)
    pop_dedup = pop.drop_duplicates("visit_key").set_index("visit_key")

    # Fill missing UNIQUE_ID (especially 2007 & 2012!), trophic state, chemistry, state, eco9, wgt_tp
    meta_all["unique_id"] = meta_all["unique_id"].replace(["nan", "None", ""], np.nan)
    meta_all["unique_id"] = meta_all["unique_id"].fillna(meta_all["visit_key"].map(pop_dedup["UNIQUE_ID"]))
    # Also map 2007 SITE_ID -> UNIQUE_ID across visit_no=2 repeats via site_id match
    pop_site_uid = pop[["cycle", "SITE_ID", "UNIQUE_ID"]].dropna().drop_duplicates(["cycle", "SITE_ID"])
    pop_site_uid["cs_key"] = pop_site_uid["cycle"].astype(str) + "_" + pop_site_uid["SITE_ID"].astype(str)
    cs_map = pop_site_uid.set_index("cs_key")["UNIQUE_ID"]
    cs_key_meta = meta_all["cycle"].astype(str) + "_" + meta_all["site_id"].astype(str)
    meta_all["unique_id"] = meta_all["unique_id"].fillna(cs_key_meta.map(cs_map))
    meta_all["unique_id"] = meta_all["unique_id"].fillna("SITE_" + meta_all["site_id"])

    meta_all["trophic_state_epa"] = meta_all["visit_key"].map(pop_dedup["TROPHIC_STATE"])
    meta_all["wgt_tp_pop"] = pd.to_numeric(meta_all["visit_key"].map(pop_dedup["WGT_TP"]), errors="coerce")
    meta_all["wgt_tp"] = meta_all["wgt_tp_pop"].fillna(meta_all["wgt_tp"])
    meta_all["ptl_ugl"] = meta_all["ptl_ugl"].fillna(pd.to_numeric(meta_all["visit_key"].map(pop_dedup["PTL_RESULT"]), errors="coerce"))
    meta_all["chla_ugl"] = meta_all["chla_ugl"].fillna(pd.to_numeric(meta_all["visit_key"].map(pop_dedup["CHLA_RESULT"]), errors="coerce"))
    meta_all["ntl_mgl"] = meta_all["ntl_mgl"].fillna(pd.to_numeric(meta_all["visit_key"].map(pop_dedup["NTL_RESULT"]), errors="coerce"))
    meta_all["state"] = meta_all["state"].replace(["nan", "None", ""], np.nan).fillna(meta_all["visit_key"].map(pop_dedup["PSTL_CODE"]))
    meta_all["ag_eco9"] = meta_all["ag_eco9"].replace(["nan", "None", ""], np.nan).fillna(meta_all["visit_key"].map(pop_dedup["AG_ECO9"]))
    # Normalize 2007 WSA_ECO9 -> AG_ECO9 naming (identical 3-letter codes, strip whitespace)
    meta_all["ag_eco9"] = meta_all["ag_eco9"].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan})
    meta_all["trophic_state"] = meta_all["trophic_state_epa"].fillna(meta_all["chla_ugl"].apply(classify_trophic_chla))

    # --- RIGOROUS STEP-BY-STEP PROFILE QC ---
    n_total_raw_rows = int(len(prof_all))
    n_total_raw_visits = int(prof_all["visit_key"].nunique())

    # Step 1: Valid finite numeric (depth_m, temp_c, do_mgl) within physical limnological bounds
    valid_phys = (
        prof_all["depth_m"].notna() & (prof_all["depth_m"] >= 0.0) & (prof_all["depth_m"] <= 400.0) &
        prof_all["temp_c"].notna() & (prof_all["temp_c"] >= 0.0) & (prof_all["temp_c"] <= 45.0) &
        prof_all["do_mgl"].notna() & (prof_all["do_mgl"] >= 0.0) & (prof_all["do_mgl"] <= 25.0)
    )
    prof_v = prof_all[valid_phys].copy()
    n_after_phys_rows = int(len(prof_v))
    n_after_phys_visits = int(prof_v["visit_key"].nunique())

    # Step 2: Average exact duplicate depths within a visit & sort strictly ascending by depth_m
    idx_depth_map = prof_v.groupby("visit_key")["index_site_depth_m"].max()
    prof_agg = (
        prof_v.groupby(["visit_key", "cycle", "site_id", "visit_no", "depth_m"], as_index=False)
        .agg(temp_c=("temp_c", "mean"), do_mgl=("do_mgl", "mean"))
        .sort_values(["visit_key", "depth_m"])
    )
    n_after_dedup_rows = int(len(prof_agg))

    # Step 3: Profile structural completeness (>= 5 distinct depths, surface <= 2.0 m, max_depth >= 2.0 m)
    stats_v = prof_agg.groupby("visit_key").agg(
        n_depths=("depth_m", "count"),
        min_depth_m=("depth_m", "min"),
        profile_max_depth_m=("depth_m", "max"),
        t_surf=("temp_c", "first"),
        t_bot=("temp_c", "last"),
        do_surf=("do_mgl", "first"),
        do_bot=("do_mgl", "last"),
    ).reset_index()

    pass_ge5 = stats_v["n_depths"] >= 5
    pass_span = pass_ge5 & (stats_v["min_depth_m"] <= 2.0) & (stats_v["profile_max_depth_m"] >= 2.0)

    n_after_ge5 = int(pass_ge5.sum())
    n_after_span = int(pass_span.sum())

    valid_keys = set(stats_v.loc[pass_span, "visit_key"])
    prof_clean = prof_agg[prof_agg["visit_key"].isin(valid_keys)].copy()

    # Merge profile stats with metadata
    meta_clean = stats_v[pass_span].merge(meta_all, on="visit_key", how="left")
    # Fill missing cycle/site_id/visit_no for any profile visits absent from siteinfo
    prof_keys_meta = prof_clean[["visit_key", "cycle", "site_id", "visit_no"]].drop_duplicates("visit_key").set_index("visit_key")
    for col in ["cycle", "site_id", "visit_no"]:
        meta_clean[col] = meta_clean[col].fillna(meta_clean["visit_key"].map(prof_keys_meta[col]))
    meta_clean["cycle"] = meta_clean["cycle"].astype(int)
    meta_clean["visit_no"] = meta_clean["visit_no"].astype(int)

    # Best estimate of maximum depth: max(profile_max_depth_m, index_site_depth_m, max_depth_site_m)
    meta_clean["index_site_depth_m"] = meta_clean["visit_key"].map(idx_depth_map)
    meta_clean["max_depth_m"] = meta_clean[["profile_max_depth_m", "index_site_depth_m", "max_depth_site_m"]].max(axis=1)
    # Guard against typo extreme index_site_depth > 3*profile_max_depth (unless profile_max_depth is deep)
    suspect_z = meta_clean["max_depth_m"] > np.maximum(3.0 * meta_clean["profile_max_depth_m"], 20.0)
    meta_clean.loc[suspect_z, "max_depth_m"] = meta_clean.loc[suspect_z, "profile_max_depth_m"]

    meta_clean["delta_t"] = meta_clean["t_surf"] - meta_clean["t_bot"]
    meta_clean["delta_do"] = meta_clean["do_surf"] - meta_clean["do_bot"]

    # Attach unique_id back onto prof_clean
    prof_clean["unique_id"] = prof_clean["visit_key"].map(meta_clean.set_index("visit_key")["unique_id"])

    # Normalize lake_origin
    def norm_origin(x):
        s = str(x).upper()
        if "MAN" in s or "RES" in s:
            return "MAN_MADE"
        if "NAT" in s:
            return "NATURAL"
        return "UNKNOWN"
    meta_clean["lake_origin_std"] = meta_clean["lake_origin"].apply(norm_origin)

    # Save clean processed outputs
    os.makedirs(PROC_DIR, exist_ok=True)
    prof_clean.to_csv(os.path.join(PROC_DIR, "nla_profiles_clean.csv"), index=False)
    meta_clean.to_csv(os.path.join(PROC_DIR, "nla_visits_metadata.csv"), index=False)

    # Repeat-sampled lake summary across cycles (distinct cycles per unique_id)
    cyc_per_lake = meta_clean.groupby("unique_id")["cycle"].nunique()
    repeat_lakes_2plus = int((cyc_per_lake >= 2).sum())
    repeat_lakes_3plus = int((cyc_per_lake >= 3).sum())
    repeat_lakes_4 = int((cyc_per_lake == 4).sum())

    # Index visits (VISIT_NO == 1) vs all visits
    n_index_visits = int((meta_clean["visit_no"] == 1).sum())
    per_cycle_valid = meta_clean.groupby("cycle").agg(
        valid_visits=("visit_key", "count"),
        index_visits=("visit_no", lambda s: int((s == 1).sum())),
        unique_lakes=("unique_id", "nunique"),
        median_depths=("n_depths", "median"),
        median_max_depth_m=("profile_max_depth_m", "median"),
    ).to_dict(orient="index")

    qc_summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "US EPA National Aquatic Resource Surveys (NLA 2007, 2012, 2017, 2022)",
        "urls": URLS,
        "per_cycle_raw": cycle_summary,
        "qc_funnel": {
            "total_raw_profile_rows_post_flag": n_total_raw_rows,
            "total_raw_visits_post_flag": n_total_raw_visits,
            "after_physical_bounds_rows": n_after_phys_rows,
            "after_physical_bounds_visits": n_after_phys_visits,
            "after_duplicate_depth_averaging_rows": n_after_dedup_rows,
            "after_min_5_depths_visits": n_after_ge5,
            "after_surface_to_bottom_span_visits": n_after_span,
            "final_clean_profile_rows": int(len(prof_clean)),
            "final_index_visits_v1": n_index_visits,
            "final_unique_lakes": int(meta_clean["unique_id"].nunique()),
            "repeat_lakes_2plus_cycles": repeat_lakes_2plus,
            "repeat_lakes_3plus_cycles": repeat_lakes_3plus,
            "repeat_lakes_all4_cycles": repeat_lakes_4,
            "n_states": int(meta_clean["state"].dropna().nunique()),
            "n_ecoregions": int(meta_clean["ag_eco9"].dropna().nunique()),
            "ecoregion_counts": meta_clean["ag_eco9"].value_counts().to_dict(),
            "missing_area_ha_visits": int(meta_clean["area_ha"].isna().sum()),
            "missing_ptl_visits": int(meta_clean["ptl_ugl"].isna().sum()),
            "missing_chla_visits": int(meta_clean["chla_ugl"].isna().sum()),
        },
        "per_cycle_valid": {str(k): v for k, v in per_cycle_valid.items()},
    }
    with open(QC_SUMMARY_PATH, "w") as f:
        json.dump(qc_summary, f, indent=2)

    print("\n=== EPA NLA 2007-2022 MULTI-CYCLE DATA QC SUMMARY ===")
    print(f"Total QC-passed lake visits : {n_after_span:,} ({n_index_visits:,} index visits, {len(prof_clean):,} depth obs)")
    print(f"Unique lakes tracked        : {meta_clean['unique_id'].nunique():,}")
    print(f"Repeat-sampled across cycles: >=2 cycles: {repeat_lakes_2plus:,} | >=3 cycles: {repeat_lakes_3plus:,} | all 4 cycles: {repeat_lakes_4:,}")
    print(f"Spatial coverage            : {meta_clean['state'].dropna().nunique()} US states, {meta_clean['ag_eco9'].dropna().nunique()} EPA ecoregions")
    print("\nPer-cycle breakdown:")
    for cyc, d in sorted(per_cycle_valid.items()):
        print(f"  NLA {cyc}: {d['valid_visits']:4d} valid visits ({d['index_visits']:4d} index), "
              f"{d['unique_lakes']:4d} unique lakes, median {d['median_depths']:.0f} depths, median z_max={d['median_max_depth_m']:.1f} m")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    fetch_all(force=args.fetch)
    harmonize_and_qc()


if __name__ == "__main__":
    main()
