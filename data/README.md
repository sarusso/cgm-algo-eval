# Demo data

`BUT_CGM_155002.csv` is a real Dexcom G7 recording (one glucose value every 5 minutes, about ten days) from a healthy adult, taken from the BUT CGM database on PhysioNet. It is participant 155, measurement 2.

## Source and license

Šaclová, L., Nemcova, A., Goldschmidt, T., Kralik, M., Chlíbková, D., Smital, L., Smisek, R., & Hubálek, J. (2026). *Brno University of Technology Continuous Glycaemia, ECG, Activity and Food Intake Database (BUT CGM)* (version 1.0.0). PhysioNet. https://doi.org/10.13026/hv8f-3w60

PhysioNet: Pollard, T., Moody, B. E., Lehman, L., Gow, B., Fernandes, C., Xie, C., Johnson, A., Mark, R. G., & Heldt, T. (2026). PhysioNet as a global platform for biomedical research. *Nature Health*. https://doi.org/10.1038/s44360-026-00096-z

The data is licensed under the [Creative Commons Attribution 4.0 International Public License](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0). The file here is derived from it and is shared under the same license.

## Changes from the original file

The file comes from `155002/155002_CGM.csv` of the original database, with these changes:

- Columns renamed from `Timestamp;Glycemia` to `timestamp,mg/dL`, and the separator changed from semicolon to comma.
- Glucose converted from mmol/L to mg/dL (multiplied by 18.016, rounded to one decimal). The original values have a resolution of 0.1 mmol/L, so the mg/dL values move in steps of about 1.8 mg/dL.
- Timestamps rewritten as `YYYY-MM-DDTHH:MM:SS`, with the values unchanged.

No samples were added, removed or resampled. The dates are in the year 2151 because the original database shifts all dates into the future to protect the participants.
