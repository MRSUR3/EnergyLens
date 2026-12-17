# Data attribution and licensing

## Original dataset

EnergyLens uses the Appliances Energy Prediction dataset from the UCI Machine
Learning Repository.

**Citation:** Candanedo, L. (2017). *Appliances Energy Prediction* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5VC8G.

- Creator: Luis Candanedo
- Dataset page: https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction
- Dataset license: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- Full license terms: https://creativecommons.org/licenses/by/4.0/legalcode

## Changes made in EnergyLens

The original appliance energy measurements were aggregated from ten-minute
intervals into hourly consumption totals. The project also constructed lagged
and cyclical time features, used chronological splits for model development
and evaluation, and generated sample or reference extracts, predictions and
evaluation tables. EnergyLens is an independent project and is not endorsed
by the original dataset creator or UCI.

Where the files in `data/` or `evaluation/` contain or adapt material from
the UCI dataset, that material is available under CC BY 4.0, with the
attribution above and an indication of modifications. Preserve this attribution
and the license link when redistributing dataset-derived material. The
original dataset remains subject to its original license.

Synthetic test fixtures do not represent actual household measurements and
are not attributed to the UCI dataset as original observations.

## Scope of the application license

The root [MIT License](LICENSE) applies to EnergyLens's original source code
and associated original software documentation, not to the UCI dataset,
dataset-derived material, third-party software or the trained model artifacts
in `models/`.

The trained model and its associated artifacts are included for the
reproducibility of the forecasting demonstration. No separate model
redistribution license is specified by this notice. This distinction does
not restrict any existing rights granted by CC BY 4.0, other applicable
licenses or law. Third-party dependencies retain their own licenses.

For the complete CC BY 4.0 terms, refer to the legal code linked above.
