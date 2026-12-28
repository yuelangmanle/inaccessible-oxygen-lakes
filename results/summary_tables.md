# Verified Quantitative Summary Tables — US EPA NLA 2007–2022 Continental Feasibility Analysis

## Table 1. Co-Headline Continental Regime Breakdown Across 4 Hypsographic Bathymetry Models
*Baseline cold-water salmonid refuge standard: $T_c = 18^\circ\text{C}$, $O_c = 5.0\text{ mg L}^{-1}$, bottom refuge volume $v_B = 20\%$.*

| Hypsographic Shape ($A(z) \propto (1 - z/z_{\max})^p$) | Hypoxic Cold Candidates ($N$) | Regime I: Locally Mixable (%) | Regime II: Inaccessible Reversal (%) | Regime III: Global Deficit (%) | Reversal Rate among Globally Feasible $R_2/(R_1+R_2)$ (%) | Total Locally Impossible (%) | EPA-Weighted Impossible (%) | Median $M_{\mathrm{O_2,min}}$ (kg; kg/ha) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Paraboloid ($p=1.0$, Co-Headline Primary)** | 811 | 363 (44.8%) | 151 (18.6%) | 297 (36.6%) | 29.4% (wgt 32.4%) | 55.2% | 59.6% | 387 kg (15.3) |
| **Cylindrical ($p=0.0$, Co-Headline)** | 1,250 | 402 (32.2%) | 363 (29.0%) | 485 (38.8%) | 47.5% (wgt 53.4%) | 67.8% | 75.6% | 916 kg (35.2) |
| Ellipsoid ($p=0.5$) | 1,017 | 422 (41.5%) | 219 (21.5%) | 376 (37.0%) | 34.2% (wgt 39.2%) | 58.5% | 66.6% | 577 kg (22.1) |
| Conical ($p=2.0$) | 469 | 239 (51.0%) | 62 (13.2%) | 168 (35.8%) | 20.6% (wgt 20.8%) | 49.0% | 50.7% | 272 kg (9.7) |

**1,000-Resample Unique-Lake Bootstrap 95% CIs (Paraboloid $p=1.0$, $n=608$ unique hypoxic lakes)**:
- Regime I: 44.8% [41.1%, 48.4%]
- Regime II (Inaccessible Reversal): 18.6% [15.8%, 21.3%]
- Regime III (Global Deficit): 36.6% [33.0%, 40.4%]
- Reversal Rate among Globally Feasible: 29.4% [25.2%, 33.4%]
- Total Locally Impossible: 55.2% [51.6%, 58.9%]

**Cylindrical $p=0.0$ Bootstrap 95% CIs**: Reversal/Globally Feasible = 47.5% [43.9%, 51.5%]; Total Impossible = 67.8% [65.1%, 70.9%].

**Harmonized Unique-Lake Latest-Visit Ideal Net DO Inventory Sum** (latest visit per unique lake selected first by `(cycle, visit_no)` matching Table 1, then summed across excluded latest visits with area):
- Paraboloid ($p=1.0$): **3,199.1 tonnes O$_2$** across **309** unique excluded latest-visit lakes (visit-level median across 448 excluded visits = 387 kg O$_2$, 15.3 kg ha$^{-1}$).
- Cylindrical ($p=0.0$): **8,760.5 tonnes O$_2$** across **586** unique excluded latest-visit lakes.

**Repeat-Lake Next-Observed-Cycle Exclusion Persistence (1,000-Resample Lake-Cluster Bootstrap 95% CIs)**:
- Paraboloid ($p=1.0$): **55.4%** (62/112 pairs across 98 unique lakes), lake-cluster bootstrap 95% CI **[45.9%, 65.0%]** (Wilson CI [46.1%, 64.2%]).
- Cylindrical ($p=0.0$): **64.4%** (143/222 pairs across 193 unique lakes), lake-cluster bootstrap 95% CI **[57.5%, 70.5%]**.

## Table 2. Null-Model Screening Error Benchmark (Paraboloid $p=1.0$, $N=811$ Hypoxic Cold-Water Lakes)

| Conventional Screening Method | TP | FP (Falsely Approved Impossible Lakes!) | FN (Missed Mixable Lakes) | TN | False Positive Rate (% of Impossible) | False Discovery Rate (% of Approved Failing!) | False Negative Rate (% of Mixable Missed) | Overall Accuracy (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Whole-Lake Mean (T_lake<=Tc & O_lake>=Oc) | 200 | 0 | 163 | 448 | 0.0% | 0.0% | 44.9% | 79.9% |
| Whole-Lake Oxygen Only (O_lake>=Oc) | 362 | 202 | 1 | 246 | 45.1% | 35.8% | 0.3% | 75.0% |
| Unconstrained Global Mixing (O_glob*>=Oc) | 363 | 151 | 0 | 297 | 33.7% | 29.4% | 0.0% | 81.4% |
| Osgood Index Heuristic (OI < 6) | 62 | 147 | 301 | 301 | 32.8% | 70.3% | 82.9% | 44.8% |

## Table 3. EPA Ecoregional Breakdown (Paraboloid $p=1.0$)

| EPA Ecoregion | Hypoxic Cold ($N$) | Regime I (%) | Regime II Reversal (%) | Regime III Deficit (%) | Total Impossible (%) | Reversal / Globally Feasible (%) |
|---|---:|---:|---:|---:|---:|---:|
| UMW | 265 | 37.7% | 23.4% | 38.9% | 62.3% | 38.3% |
| WMT | 167 | 67.1% | 20.4% | 12.6% | 32.9% | 23.3% |
| NAP | 120 | 56.7% | 13.3% | 30.0% | 43.3% | 19.0% |
| SAP | 100 | 35.0% | 7.0% | 58.0% | 65.0% | 16.7% |
| TPL | 78 | 14.1% | 24.4% | 61.5% | 85.9% | 63.3% |
| XER | 47 | 53.2% | 25.5% | 21.3% | 46.8% | 32.4% |
| CPL | 13 | 23.1% | 0.0% | 76.9% | 76.9% | 0.0% |
| SPL | 13 | 7.7% | 7.7% | 84.6% | 92.3% | 50.0% |
| NPL | 8 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## Table 4. Climate-Warming Counterfactuals (+0 to +3 C, Paraboloid $p=1.0$, $N=3,385$ Visits)

| Warming Scenario | $\Delta T$ | Total Cold Refuges ($T_{B,0} \le 18^\circ$C) | Already Adequate | Hypoxic Cold Candidates | Regime I (%) | Regime II Reversal (%) | Regime III Deficit (%) | Total Excluded (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform_fixed_do | +0 C | 1,442 | 631 | 811 | 44.8% | 18.6% | 36.6% | 55.2% |
| uniform_fixed_do | +1 C | 1,282 | 546 | 736 | 41.4% | 17.5% | 41.0% | 58.6% |
| uniform_fixed_do | +2 C | 1,159 | 495 | 664 | 39.8% | 14.8% | 45.5% | 60.2% |
| uniform_fixed_do | +3 C | 1,040 | 433 | 607 | 37.6% | 13.2% | 49.3% | 62.4% |
| epilimnion_amplified_fixed_do | +0 C | 1,442 | 631 | 811 | 44.8% | 18.6% | 36.6% | 55.2% |
| epilimnion_amplified_fixed_do | +1 C | 1,359 | 584 | 775 | 42.6% | 16.9% | 40.5% | 57.4% |
| epilimnion_amplified_fixed_do | +2 C | 1,280 | 545 | 735 | 40.3% | 15.8% | 43.9% | 59.7% |
| epilimnion_amplified_fixed_do | +3 C | 1,210 | 519 | 691 | 38.8% | 14.6% | 46.6% | 61.2% |
| uniform | +0 C | 1,442 | 631 | 811 | 44.8% | 18.6% | 36.6% | 55.2% |
| uniform | +1 C | 1,282 | 531 | 751 | 42.1% | 16.6% | 41.3% | 57.9% |
| uniform | +2 C | 1,159 | 473 | 686 | 38.6% | 14.7% | 46.6% | 61.4% |
| uniform | +3 C | 1,040 | 408 | 632 | 35.8% | 13.6% | 50.6% | 64.2% |
| epilimnion_amplified | +0 C | 1,442 | 631 | 811 | 44.8% | 18.6% | 36.6% | 55.2% |
| epilimnion_amplified | +1 C | 1,359 | 573 | 786 | 41.9% | 16.7% | 41.5% | 58.1% |
| epilimnion_amplified | +2 C | 1,280 | 530 | 750 | 39.1% | 14.8% | 46.1% | 60.9% |
| epilimnion_amplified | +3 C | 1,210 | 500 | 710 | 36.8% | 14.6% | 48.6% | 63.2% |

## Table 5. 1D Finite-Volume PDE Verification & Biogeochemical SOD Stress-Test
- **Conservative PDE Verification**: 2,400 randomized mixing protocols across 60 real NLA lakes.
- **Zero Violations**: 0 violations of $O_{\mathrm{loc}}^*$ (max $O_{\mathrm{PDE}} - O_{\mathrm{loc}}^* = -1.69e-06\text{ mg/L}$; max mass-conservation error $= 5.91e-09$).
- **Tightness Ratio by Protocol Class**: Best sampled protocol (max over all 40 runs) = **93.6%** (IQR 87.0%–98.1%); Uniform = **84.0%**; Localized Plume = **87.7%**; Two-Cutoff Slab = **78.5%**; Pulsed = **75.9%**.
- **Open-Column Reaeration Bound Verification**: 0 violations exceeding $10^{-6}\text{ mg/L}$ of $O_{\mathrm{loc}}^* + \Delta O_{\mathrm{surf,tot}}$ across 15,120 forced simulations (max numerical residual $= +3.72e-12\text{ mg/L}$).

| Duration (d) | SOD ($\text{g O}_2\text{ m}^{-2}\text{ d}^{-1}$) | Boundary Mode | Median Shift vs $O_{\mathrm{loc}}^*$ (mg/L) | Scenario Share Still $< O_c$ (%) | Open Bound Violations |
|---:|---:|---|---:|---:|---:|
| 7 | 0.0 | Closed_SOD_Only | -0.05 | 100.0% | 0 |
| 7 | 0.5 | Closed_SOD_Only | -0.32 | 100.0% | 0 |
| 7 | 0.5 | Open_Reaeration_Plus_Heating | -0.15 | 80.0% | 0 |
| 7 | 1.0 | Closed_SOD_Only | -0.52 | 100.0% | 0 |
| 7 | 1.0 | Open_Reaeration_Plus_Heating | -0.22 | 82.5% | 0 |
| 7 | 2.0 | Closed_SOD_Only | -0.87 | 100.0% | 0 |
| 30 | 0.0 | Closed_SOD_Only | -0.03 | 100.0% | 0 |
| 30 | 0.0 | Open_Reaeration_Plus_Heating | +0.20 | 72.5% | 0 |
| 30 | 0.5 | Closed_SOD_Only | -0.32 | 100.0% | 0 |
| 30 | 0.5 | Open_Reaeration_Plus_Heating | -0.15 | 72.5% | 0 |
| 30 | 1.0 | Closed_SOD_Only | -0.52 | 100.0% | 0 |
| 30 | 1.0 | Open_Reaeration_Plus_Heating | -0.22 | 72.5% | 0 |
| 30 | 2.0 | Closed_SOD_Only | -0.87 | 100.0% | 0 |
| 30 | 2.0 | Open_Reaeration_Plus_Heating | -0.64 | 77.5% | 0 |
