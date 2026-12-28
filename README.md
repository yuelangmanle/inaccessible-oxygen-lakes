# When Oxygen Is Present but Inaccessible: Can Mixing Restore Cold-Water Refuges in Stratified Lakes?

Reproducibility code, curated public datasets, and numerical outputs accompanying:

> **When Oxygen Is Present but Inaccessible: Can Mixing Restore Cold-Water Refuges in Stratified Lakes?**  
> Zijie Deng, Yu Xia, Jiyang Yu, and Zhenyu Liao  
> *Journal of Environmental Management* (submitted)

## Overview

A thermally stratified lake can hold enough dissolved oxygen in its water column to support cold-water fish while still preventing conventional mixing from restoring a cold bottom refuge. Because conservative vertical exchange between adjacent layers transports heat and oxygen together and constrains layer-to-refuge source weights to be non-increasing from bed to surface, any observed vertical temperature–oxygen profile $(T(z), O(z))$ and basin hypsography $A(z)$ define two zero-parameter upper bounds on the refuge mean dissolved oxygen achievable without exceeding a temperature threshold $T_c$ over bottom volume fraction $v_B$:

- **Local-exchange ceiling ($O_{\mathrm{loc}}^*$):** maximum refuge dissolved oxygen attainable under monotone adjacent-layer mixing.
- **Global-blending ceiling ($O_{\mathrm{glob}}^*$):** maximum refuge dissolved oxygen attainable if water could be selectively transferred from any depth.

Comparing $O_{\mathrm{loc}}^*$ and $O_{\mathrm{glob}}^*$ against an oxygen target $O_c$ separates hypoxic cold-water refuges into three management regimes:

- **Regime I ($O_{\mathrm{loc}}^* \ge O_c$):** Not excluded by local mixing; site-specific hydrodynamic and engineering evaluation is warranted.
- **Regime II ($O_{\mathrm{loc}}^* < O_c \le O_{\mathrm{glob}}^*$):** *Inaccessible oxygen reversal* — enough oxygen exists in the water column, but adjacent-layer exchange fails through either **dilution** across intervening oxygen-poor layers (Sub-regime IIa: 102 of 151 NLA reversals, 67.5%) or **overheating** above $T_c$ before reaching $O_c$ (Sub-regime IIb: 49 of 151 reversals, 32.5%). Selective bypass transfer or direct hypolimnetic oxygenation (HOx) should be evaluated instead of destratification.
- **Regime III ($O_{\mathrm{glob}}^* < O_c$):** *Global deficit* — even selective cross-layer transfer cannot meet both targets without external oxygen addition (lower-bounded by ideal net oxygen mass $M_{\mathrm{O_2,min}}$) and watershed load control.

When screening lakes without surveyed bathymetry using a paraboloidal approximation ($p = 1.0$), profiles with $|O_{\mathrm{loc}}^* - O_c| \le 0.5\,\mathrm{mg\,L^{-1}}$ fall inside a **$\pm 0.5\,\mathrm{mg\,L^{-1}}$ bathymetry gray zone** (133 of 811 NLA candidate visits, 16.4%), where repeating the vertical profile and checking basin geometry against surveyed contours is recommended before selecting an engineering intervention.

Across 3,385 summer profiles from the U.S. EPA National Lakes Assessment (2007–2022) under the baseline cold-water salmonid criterion ($T_c = 18\,^\circ\mathrm{C}$, $O_c = 5.0\,\mathrm{mg\,L^{-1}}$, $v_B = 20\%$, paraboloid $p = 1.0$), local exchange excludes 448 of 811 hypoxic cold visits (55.2%; EPA survey-weighted 59.6%) and reverses 151 of 514 globally feasible visits (29.4%; weighted 32.4%). Across 15 U.S. lakes with measured bathymetry and four ecological guilds, the paraboloid screen matches measured-bathymetry classifications in 56 of 60 tests (15/15 under the primary salmonid criterion).

## Repository Layout

```text
inaccessible-oxygen-lakes/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── 01_fetch_nla_profiles.py            # Download, QC, and harmonize EPA NLA 2007–2022 profiles
│   ├── 02_compute_mixing_bounds.py         # LP & convex-hull ceilings, 3-regime screen, 48-cell grid
│   ├── 03_run_fv_simulations.py            # 1D finite-volume PDE checks, SOD/reaeration, warming runs
│   ├── 04_validate_bathymetry_and_cases.py # 15 measured-bathymetry lakes, 5 historical cases, Fig. 7
│   ├── 05_generate_figures.py              # Figures 1–6 (SVG, PDF, and 300-DPI PNG)
│   └── 06_draw_graphical_abstract.py       # Programmatic vector Graphical Abstract (SVG, PDF, PNG)
├── data/
│   ├── bathymetry_sources_verified.json    # Measured hypsography & summer profiles for 15 U.S. lakes
│   ├── historical_cases_verified.json      # Profiles & morphometry for 5 historical restoration cases
│   ├── nla_qc_summary.json                 # EPA NLA 2007–2022 QC attrition and cycle summary
│   ├── external/
│   │   └── us_states_contiguous.geojson    # Contiguous U.S. state boundaries for mapping
│   └── processed/
│       ├── nla_profiles_clean.csv          # 37,390 QC-passed depth observations (3,385 visits)
│       └── nla_visits_metadata.csv         # Site, morphometry, chemistry, and survey weight metadata
└── results/
    ├── verified_metrics.json               # Master summary of continental, PDE, and warming metrics
    ├── feasibility_analysis_results.json   # Detailed regime breakdowns, diagnostics, and CIs
    ├── nla_feasibility_paraboloid_p1.0.csv # Visit-level ceilings and regimes (p = 1.0)
    ├── nla_feasibility_cylindrical_p0.0.csv# Visit-level ceilings and regimes (p = 0.0)
    ├── sensitivity_grid_48cells.csv        # 4 guilds x 3 refuge fractions x 4 basin shapes
    ├── pde_verification_runs.csv           # 2,400 conservative 1D finite-volume mixing runs
    ├── pde_lake_tightness_by_protocol.csv  # Per-lake tightness ratios across mixing protocols
    ├── sod_stress_details.csv              # Open-column reaeration and SOD stress-test outputs
    ├── real_anchors_validation.json        # Measured-bathymetry and historical-case validation
    ├── real_anchors_tables.md              # Summary tables for bathymetry and historical cases
    └── summary_tables.md                   # Summary tables for continental and numerical analyses
```

## Public Data Sources

All observational inputs derive from open public repositories:

- **U.S. EPA National Lakes Assessment (2007, 2012, 2017, 2022):** [National Aquatic Resource Surveys Data Portal](https://www.epa.gov/national-aquatic-resource-surveys/data-national-aquatic-resource-surveys) (raw CSV downloads are gitignored under `data/raw/` and fetched automatically by `scripts/01_fetch_nla_profiles.py`; QC-cleaned tables are included in `data/processed/` for offline reproduction).
- **North Temperate Lakes LTER (NTL-LTER):** [lter.limnology.wisc.edu](https://lter.limnology.wisc.edu/) and [NTLlakeloads bathymetry](https://github.com/hdugan/NTLlakeloads).
- **Environmental Data Initiative (EDI):** Reservoir bathymetry and CTD monitoring packages ([portal.edirepository.org](https://portal.edirepository.org/), including Falling Creek Reservoir DOI `10.6073/pasta/352735344150f7e77d2bc18b69a22412`).
- **U.S. Water Quality Portal (WQP):** [waterqualitydata.us](https://www.waterqualitydata.us/) (e.g., Carvins Cove Reservoir monitoring profiles).
- **Eawag Datalakes:** [datalakes-eawag.ch](https://www.datalakes-eawag.ch/) (Canton Zürich AWEL profiles for Greifensee and Canton Aargau profiles for Lake Hallwil).

## Environment Setup

Requires Python 3.9 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional system tools: `curl` (used by `scripts/01_fetch_nla_profiles.py --fetch` to download raw EPA NLA CSVs), plus LibreOffice (`soffice`) and Poppler (`pdftoppm`) for `scripts/06_draw_graphical_abstract.py` PDF/PNG conversion from SVG. Without LibreOffice/Poppler, the script still exports the editable vector `figures/graphical_abstract.svg`.

## Reproducing the Workflow

Because QC-cleaned EPA NLA profiles and curated bathymetry/case JSONs are included under `data/`, steps 2–6 run completely offline. To re-download and re-process raw EPA NLA CSVs from scratch, start at step 1 with `--fetch`.

```bash
# 1. (Optional) Download raw EPA NLA 2007–2022 CSVs and rebuild data/processed/
python3 scripts/01_fetch_nla_profiles.py --fetch

# 2. Compute LP & convex-hull ceilings, 3-regime classifications, CIs, and 48-cell sensitivity grid
python3 scripts/02_compute_mixing_bounds.py

# 3. Run 1D finite-volume conservative checks, SOD/reaeration stress tests, warming counterfactuals, and bootstraps
python3 scripts/03_run_fv_simulations.py

# 4. Run 15-lake measured-bathymetry validation, 5 historical field cases, and render Figure 7
python3 scripts/04_validate_bathymetry_and_cases.py

# 5. Render Figures 1–6 (SVG, PDF, and 300-DPI PNG into figures/)
python3 scripts/05_generate_figures.py

# 6. Render vector Graphical Abstract (SVG, PDF, and 300-DPI PNG into figures/)
python3 scripts/06_draw_graphical_abstract.py
```

## License

This repository is released under the [MIT License](LICENSE).

## Citation and Archive

Zenodo archive (Concept DOI, resolves to the latest release): [https://doi.org/10.5281/zenodo.25720962](https://doi.org/10.5281/zenodo.25720962)

If you use this code or derived outputs, please cite:

```bibtex
@article{deng2026inaccessible,
  title   = {When Oxygen Is Present but Inaccessible: Can Mixing Restore Cold-Water Refuges in Stratified Lakes?},
  author  = {Deng, Zijie and Xia, Yu and Yu, Jiyang and Liao, Zhenyu},
  journal = {Journal of Environmental Management},
  year    = {2026},
  note    = {Manuscript submitted for publication}
}
```
