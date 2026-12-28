# Real-World Empirical Anchor Validation Summary Tables

## Table 1. Matched-Depth Measured Bathymetry $A(z)$ vs. Assumed Paraboloid ($p=1.0$) Across 15 U.S. Lakes (Primary Guild: 18°C, 5 mg L$^{-1}$, $v_B=20\%$)
*Both measured $A(z)$ and power-law $p$ are evaluated on the exact same full-basin depth horizon $[0, z_{\max,\mathrm{matched}}]$ ($z_{\max,\mathrm{matched}} = \max(z_{\mathrm{hypso}}, z_{\mathrm{prof}})$), extending the bottommost CTD reading cleanly to $z_{\max,\mathrm{matched}}$.*

| Lake (State) | Origin | $z_{\max,\mathrm{matched}}$ (m) | $p_{\mathrm{eff}}$ | $T_{B,0}$ (°C) | $O_{B,0}$ (mg/L) | $O_{\mathrm{loc}}^*$ Meas. | $O_{\mathrm{loc}}^*$ ($p=1$) | $\Delta O_{\mathrm{loc}}^*$ | $O_{\mathrm{glob}}^*$ Meas. | $\Pi_O$ Meas. | Regime (Meas.) | Regime ($p=1$) | $M_{\mathrm{O_2,min}}$ Meas. (kg) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| Lake Mendota (WI) | NATURAL | 24.4 | 0.92 | 11.96 | 0.29 | 4.70 | 4.74 | +0.04 | 5.45 | 1.07 | Regime II (Reversal) | Regime II (Reversal) | 29,798 |
| Lake Monona (WI) | NATURAL | 22.5 | 1.57 | 12.24 | 0.33 | 4.48 | 4.54 | +0.05 | 5.26 | 1.12 | Regime II (Reversal) | Regime II (Reversal) | 11,916 |
| Trout Lake (WI) | NATURAL | 33.5 | 1.18 | 6.12 | 8.04 | 10.07 | 10.11 | +0.03 | 11.83 | N/A | Adequate | Adequate | — |
| Big Muskellunge Lake (WI) | NATURAL | 21.3 | 1.85 | 11.45 | 8.70 | 9.64 | 9.08 | -0.56 | 11.22 | N/A | Adequate | Adequate | — |
| Crystal Lake (WI) * | NATURAL | 19.8 | 0.89 | 5.50 | 6.45 | 10.34 | 10.75 | +0.40 | 12.85 | N/A | Adequate | Adequate | — |
| Sparkling Lake (WI) | NATURAL | 18.3 | 0.66 | 5.77 | 6.10 | 9.58 | 10.24 | +0.65 | 12.33 | N/A | Adequate | Adequate | — |
| Allequash Lake (WI) | NATURAL | 7.0 | 1.17 | 11.20 | 1.17 | 4.99 | 4.95 | -0.04 | 5.35 | 1.00 | Regime II (Reversal) | Regime II (Reversal) | 12 |
| Trout Bog (WI) | NATURAL | 7.6 | 0.37 | 4.79 | 0.10 | 1.82 | 2.40 | +0.58 | 4.06 | 2.86 | Regime III (Deficit) | Regime III (Deficit) | 38 |
| Falling Creek Reservoir (VA) | MAN-MADE | 9.3 | 2.51 | 12.54 | 1.34 | 6.52 | 5.66 | -0.87 | 8.82 | 0.71 | Regime I (Not Excl.) | Regime I (Not Excl.) | — |
| Beaverdam Reservoir (VA) * | MAN-MADE | 13.0 | 1.80 | 11.85 | 0.14 | 3.37 | 3.21 | -0.16 | 4.31 | 1.51 | Regime III (Deficit) | Regime III (Deficit) | 411 |
| Carvins Cove Reservoir (VA) | MAN-MADE | 23.0 | 1.47 | 11.78 | 3.37 | 6.25 | 5.98 | -0.27 | 7.91 | 0.57 | Regime I (Not Excl.) | Regime I (Not Excl.) | — |
| Crampton Lake (WI) | NATURAL | 19.0 | 2.69 | 6.55 | 2.37 | 7.39 | 5.47 | -1.92 | 10.54 | 0.52 | Regime I (Not Excl.) | Regime I (Not Excl.) | — |
| Little Rock Lake (WI) | NATURAL | 10.0 | 2.35 | 10.54 | 4.43 | 6.33 | 5.96 | -0.37 | 7.90 | 0.30 | Regime I (Not Excl.) | Regime I (Not Excl.) | — |
| Toolik Lake (AK) | NATURAL | 25.4 | 2.45 | 7.09 | 8.60 | 8.86 | 8.39 | -0.47 | 9.23 | N/A | Adequate | Adequate | — |
| Lake Sunapee (NH) | NATURAL | 34.5 | 1.82 | 9.24 | 7.85 | 8.47 | 8.04 | -0.43 | 9.09 | N/A | Adequate | Adequate | — |

*Note*: Asterisk (`*`) indicates sites that also have a separate EPA NLA survey visit (Crystal Lake WI `2007_NLA06608-1166_V1` and Beaverdam Reservoir VA `2017_NLA17_VA-HP003_V1`); the tabulated and Fig. 7a plotted values above use each site's monitoring-program summer profile (e.g., Beaverdam Reservoir LakeBeD profile, not its separate 2017 NLA visit). One non-physical sensor spike in raw Toolik Lake data (`z=8.0 m`, `DO=93.0 mg/L > 25 mg/L`) was removed by the standard Stage-2 physical QC filter.

## Table 2. Matched-Depth Bathymetry Approximation Accuracy Across Hypsographic Exponents and Ecological Guilds ($N=15$ Real U.S. Lakes)

| Ecological Guild | Exponent $p$ | MAE (mg/L) | MedAE (mg/L) | Bias ($p - \mathrm{meas}$) | Pearson $r$ | Binary Excl. Match | Full Regime Match | Hypoxic 3-Regime Match |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Cold Salmonids (18C, 5 mg/L) | $p=0.0$ | 1.48 | 1.31 | -1.48 | 0.934 | 11/15 (73.3%) | 7/15 (46.7%) | 5/9 (55.6%) |
| Cold Salmonids (18C, 5 mg/L) | $p=0.5$ | 0.67 | 0.45 | -0.65 | 0.960 | 14/15 (93.3%) | 11/15 (73.3%) | 8/9 (88.9%) |
| Cold Salmonids (18C, 5 mg/L) | $p=1.0$ | 0.46 | 0.40 | -0.22 | 0.971 | 15/15 (100.0%) | 15/15 (100.0%) | 9/9 (100.0%) |
| Cold Salmonids (18C, 5 mg/L) | $p=2.0$ | 0.48 | 0.19 | +0.27 | 0.972 | 14/15 (93.3%) | 13/15 (86.7%) | 7/9 (77.8%) |
| Lake Trout (15C, 6 mg/L) | $p=0.0$ | 1.18 | 1.07 | -1.10 | 0.956 | 14/15 (93.3%) | 7/15 (46.7%) | 7/9 (77.8%) |
| Lake Trout (15C, 6 mg/L) | $p=0.5$ | 0.60 | 0.45 | -0.51 | 0.977 | 14/15 (93.3%) | 10/15 (66.7%) | 7/9 (77.8%) |
| Lake Trout (15C, 6 mg/L) | $p=1.0$ | 0.42 | 0.38 | -0.14 | 0.984 | 14/15 (93.3%) | 13/15 (86.7%) | 7/9 (77.8%) |
| Lake Trout (15C, 6 mg/L) | $p=2.0$ | 0.47 | 0.30 | +0.19 | 0.987 | 14/15 (93.3%) | 13/15 (86.7%) | 7/9 (77.8%) |
| Cool-Water Fish (22C, 5 mg/L) | $p=0.0$ | 2.02 | 1.96 | -2.02 | 0.927 | 8/15 (53.3%) | 4/15 (26.7%) | 2/9 (22.2%) |
| Cool-Water Fish (22C, 5 mg/L) | $p=0.5$ | 1.04 | 0.99 | -1.03 | 0.943 | 12/15 (80.0%) | 9/15 (60.0%) | 6/9 (66.7%) |
| Cool-Water Fish (22C, 5 mg/L) | $p=1.0$ | 0.66 | 0.56 | -0.35 | 0.949 | 14/15 (93.3%) | 14/15 (93.3%) | 8/9 (88.9%) |
| Cool-Water Fish (22C, 5 mg/L) | $p=2.0$ | 0.58 | 0.31 | +0.41 | 0.952 | 15/15 (100.0%) | 14/15 (93.3%) | 8/9 (88.9%) |
| Cisco/Tullibee (20C, 3 mg/L) | $p=0.0$ | 1.83 | 1.85 | -1.83 | 0.938 | 14/15 (93.3%) | 9/15 (60.0%) | 6/7 (85.7%) |
| Cisco/Tullibee (20C, 3 mg/L) | $p=0.5$ | 0.87 | 0.74 | -0.86 | 0.953 | 15/15 (100.0%) | 13/15 (86.7%) | 7/7 (100.0%) |
| Cisco/Tullibee (20C, 3 mg/L) | $p=1.0$ | 0.51 | 0.46 | -0.28 | 0.964 | 15/15 (100.0%) | 14/15 (93.3%) | 7/7 (100.0%) |
| Cisco/Tullibee (20C, 3 mg/L) | $p=2.0$ | 0.46 | 0.20 | +0.30 | 0.967 | 14/15 (93.3%) | 13/15 (86.7%) | 5/7 (71.4%) |

*Profile-capped horizon check ($[0, z_{\mathrm{prof,max}}]$ for both measured $A(z)$ and $p=1.0$, primary 18°C/5 mg L$^{-1}$ guild)*: MAE = 0.36 mg/L, MedAE = 0.15 mg/L, Bias = -0.06 mg/L, $r = 0.979$, Full match = 15/15, Hypoxic 3-regime match = 9/9.

### Table 2b. Outside-Gray-Zone Concordance ($|O_{\mathrm{loc},p=1}^* - O_c| > 0.5\,\mathrm{mg\,L^{-1}}$) Across All 4 Ecological Guilds ($N=15$ Lakes)

| Ecological Guild | All-15 Full Match | All-15 Binary Excl. | In $\pm 0.5$ Gray Zone | Outside Gray Zone Full Match | Outside Gray Zone Binary Excl. | Outside-Gray-Zone Mismatches |
|---|---:|---:|---:|---:|---:|---|
| Cold Salmonids (18C, 5 mg/L) | 15/15 (100.0%) | 15/15 (100.0%) | 4 | 11/11 (100.0%) | 11/11 (100.0%) | None |
| Lake Trout (15C, 6 mg/L) | 13/15 (86.7%) | 14/15 (93.3%) | 0 | 13/15 (86.7%) | 14/15 (93.3%) | Falling Creek Reservoir ($p_{\mathrm{eff}}=2.51$), Crampton Lake ($p_{\mathrm{eff}}=2.69$) |
| Cool-Water Fish (22C, 5 mg/L) | 14/15 (93.3%) | 14/15 (93.3%) | 2 | 12/13 (92.3%) | 12/13 (92.3%) | Beaverdam Reservoir ($p_{\mathrm{eff}}=1.80$) |
| Cisco/Tullibee (20C, 3 mg/L) | 14/15 (93.3%) | 15/15 (100.0%) | 0 | 14/15 (93.3%) | 15/15 (100.0%) | Little Rock Lake ($p_{\mathrm{eff}}=2.35$) |
| **Pooled (4 guilds × 15 lakes)** | **56/60 (93.3%)** | **58/60 (96.7%)** | **6** | **50/54 (92.6%)** | **52/54 (96.3%)** | 3 steep conical basins + 1 $O_{B,0}$ boundary shift |

## Table 3. Retrospective Screening of 5 Documented Historical Field Cases

| Lake (Location) | Profile Date & State | Bathymetry | $T_{B,0}$ (°C) | $O_{B,0}$ (mg L$^{-1}$) | $O_{\mathrm{loc}}^*$ / $O_{\mathrm{glob}}^*$ (18°C, 5) | $O_{\mathrm{loc}}^*$ / $O_{\mathrm{glob}}^*$ (15°C, 6) | $\Pi_O$ (18°C, 5 / 15°C, 6) | Regime (18°C, 5) | Regime (15°C, 6) | $M_{\mathrm{O_2,min}}$ (kg)† | Published Field Outcome & Primary DOI |
|---|---|---|---:|---:|---|---|---|---|---:|---|
| Greifensee (Canton Zürich, Switzerland) | 2008-08-11 (Pre-intervention anoxic) | volume_matched_p=0.825 | 6.38 | 0.10 | 3.45 / 8.12 | 3.45 / 6.09 | 1.46 / 1.76 | Regime II (Reversal) | Regime II (Reversal) | 45,781 (18/5) | Profile: Canton Zürich AWEL / Eawag Datalakes (dataset 1470, file 2945144). Canton Zürich rejected destratification and installed a localized HOx fish refuge in 2009 (depletion context: `10.1021/es301422r`). |
| Greifensee (Canton Zürich, Switzerland) | 2019-08-05 (Pelagic station (post-2009 local HOx)) | volume_matched_p=0.825 | 7.03 | 0.38 | 4.55 / 7.57 | 4.55 / 5.63 | 1.11 / 1.35 | Regime II (Reversal) | Regime III (Deficit) | 13,290 (18/5) | Profile: Canton Zürich AWEL / Eawag Datalakes (dataset 1470, file 2945145). Pelagic station outside localized 2009 HOx refuge remains hypoxic (depletion context: `10.1021/es301422r`, `10.1038/s41598-019-54486-3`). |
| Falling Creek Reservoir (FCR) (Vinton, Virginia, USA) | 2014-08-04 (Brief HOx-OFF experiment) | measured_A(z) | 13.97 | 3.70 | 6.30 / 6.74 | 4.60 / 4.63 | 0.50 / 2.56 | Regime I (Not Excl.) | Regime III (Deficit) | 90 (15/6) | Brief experimental HOx shutoff (residual DO at 6–7 m); side-stream HOx restored bottom DO 0.21→7.40 mg/L at 10–12°C (`10.1016/j.watres.2014.09.002`). |
| Falling Creek Reservoir (FCR) (Vinton, Virginia, USA) | 2013-08-28 (Active HOx) | measured_A(z) | 13.50 | 4.70 | 7.21 / 8.15 | 6.19 / 6.30 | 0.12 / 0.87 | Regime I (Not Excl.) | Regime I (Not Excl.) | — | Consistent with active HOx (25 kg O2/d) during summer stratification (`10.1016/j.watres.2014.09.002`). |
| Carvins Cove Reservoir (CCR) (Roanoke County, Virginia, USA) | 2023-07-05 (Active HOx era (since 2005)) | measured_A(z) | 11.78 | 3.37 | 6.25 / 7.91 | 5.60 / 6.12 | 0.57 / 1.18 | Regime I (Not Excl.) | Regime II (Reversal) | 1,838 (15/6) | Profile: Water Quality Portal (`21VASWCB-4ACRV006.19`). Consistent with active pure-O2 bubble-plume HOx era (since 2005); induced HOD documented (`10.1016/j.watres.2008.12.053`). |
| Crystal Lake (Vilas County, Wisconsin, USA (NTL-LTER)) | 2011-08-24 (Pre-mixing adequate refuge) | measured_A(z) | 6.57 | 6.65 | 9.49 / 11.87 | 9.49 / 11.87 | N/A / N/A | Adequate | Adequate | — | Natural pre-mixing cold refuge before 2012–2013 GELI mechanical destratification (`10.1139/cjfas-2014-0346`). |
| Crystal Lake (Vilas County, Wisconsin, USA (NTL-LTER)) | 2012-08-22 (Active mechanical destratification) | measured_A(z) | 21.36 | 5.89 | N/A / N/A | N/A / N/A | N/A / N/A | Warm (No Refuge) | Warm (No Refuge) | — | GELI mechanical mixing raised 18 m DO 2.8→5.2 mg L⁻¹ while warming refuge 6.6→21.4 °C; reported ~90% cold-water smelt mortality (`10.1139/cjfas-2014-0346`). |
| Lake Hallwil (Hallwilersee) (Canton Aargau / Canton Lucerne, Switzerland) | 2015-08-12 (Active HOx era (since 1986)) | volume_matched_p=0.661 | 5.69 | 5.80 | 9.71 / 16.86 | 9.71 / 16.86 | N/A / 0.05 | Adequate | Regime I (Not Excl.) | — | Profile: Canton Aargau / Eawag Datalakes (dataset 1323, file 2919323). Consistent with active post-1986 HOx (5.7 °C whitefish refuge; no pre-1986 digital CTD available; context: `10.1021/es980418l`, `10.1021/es301422r`). |

†*$M_{\mathrm{O_2,min}}$ criterion tag*: `(18/5)` evaluates the ideal net dissolved oxygen inventory lower bound under the primary 18 °C / 5 mg L$^{-1}$ criterion; `(15/6)` evaluates the stricter 15 °C / 6 mg L$^{-1}$ lake-trout criterion where the primary criterion is met (Falling Creek 2014-08-04: 90 kg; Carvins Cove 2023-07-05: 1,838 kg). Under 15 °C / 6 mg L$^{-1}$, Falling Creek (2014-08-04) has ceilings 4.60 / 4.63 mg L$^{-1}$ and Carvins Cove (2023-07-05) has ceilings 5.60 / 6.12 mg L$^{-1}$, matching the markers plotted in Fig. 7b.
