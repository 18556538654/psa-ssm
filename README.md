# Prostate Surveillance Landmarks

At the start of each year of active surveillance, what does the record so far tell us about the risk of a biopsy-confirmed grade increase over the next 24 months? This package fits a selective state-space model to longitudinal prostate surveillance records. It reads PSA measurements, MRI findings and biopsy results alongside the orders that prompted them and the time between visits. Treatment before a documented upgrade is a competing event.

## Prepare a cohort

Each cohort occupies one directory with two CSV files. Include every header shown below. Use an empty field for a missing measurement and a numeric zero for a measured zero.

**followup.csv** contains one row per participant.

```csv
key,site,region,entry_month,age,entry_grade,end_month,end
```

| Field | Meaning |
| --- | --- |
| `key` | Unique nonnegative integer study identifier shared by both tables. |
| `site`, `region` | Site and region labels used for stratification and transport analyses. |
| `entry_month` | Month of enrolment on a common study calendar. |
| `age`, `entry_grade` | Age in years, which may be missing, and entry biopsy grade group, either 1 or 2. |
| `end_month`, `end` | Months from entry to the end of follow-up and the reason follow-up ended. Use 0 for censoring, 1 for the first biopsy-confirmed grade increase, and 2 for treatment before an upgrade. |

**encounters.csv** contains one row per participant and visit month.

```csv
key,month,orders,psa,volume,cores,involvement,image_score,lesions_ge3,diameter_mm,biopsy_grade
```

Start each history at month zero. Record PSA in ng/mL, prostate volume in mL, maximum core involvement as a percentage, and lesion diameter in millimetres. The imaging fields hold the suspicion score from 1 to 5, the count of lesions scored at least 3, and the largest diameter. The biopsy fields hold the core count, maximum involvement and observed grade group. For an upgrade, the first biopsy above the entry grade must occur at `end_month`.

The `orders` field accepts `scheduled`, `for_cause`, `rising_psa_image`, `confirmatory`, `protocol_biopsy` and `image_prompted`. Separate multiple orders at the same visit with a vertical bar.

## Fit the annual landmark model

Use Python 3.11 or later. Run the commands from the project root so the default profile resolves. Here, `records` is the directory containing the two input tables.

```sh
python -m pip install .
python -m surveillance describe records cohort_summary.json
python -m surveillance study records runs/full
```

The cohort summary reports participant counts, events, follow-up and measurement availability. Add `--paper-cohort internal` or `--paper-cohort external` to `describe` to compare those counts with the corresponding published aggregates.

At each landmark, the model uses only the history available by that month. The endpoint biopsy stays outside the input sequence. The default profile splits participants by site and event status in a 70/15/15 ratio, uses a 15% label budget within development, and reserves one fifth of that budget for calibration. It fits 20 baseline imputations and averages the estimated risks at 12, 24 and 60 months.

Supply a separate cohort for optional pretraining or external evaluation. Use disjoint participant identifiers across directories.

```sh
python -m surveillance study records runs/transfer --pretraining-cohort pretraining --external external
```

The profile separates study settings under `protocol` from model and optimizer settings under `engineering`. Select another file with `--profile`, or change individual values with repeated `--set` arguments, such as `--set engineering.batch_size=16`. Use a new output directory when changing inputs or settings. [Annual landmark profile](design/annual_landmarks.yaml)

## Read and compare results

Open `runs/full/landmark_analysis.json` for horizon-specific discrimination, censoring-weighted Brier scores, calibration and subgroup estimates. The accompanying `internal_landmarks.csv` and `third_partition_landmarks.csv` contain one risk estimate per participant, landmark, model and horizon. Supplying an external cohort also produces `external_landmarks.csv`.

To measure the contribution of clinical orders, fit the same model with its order channel disabled. Pair the two ledgers on the same held-out visits and use the full model's fitting follow-up to estimate censoring weights.

```sh
python -m surveillance contrast records runs/no_orders no_actions
python -m surveillance pair runs/full/model_landmarks.csv runs/full/internal_landmarks.csv runs/no_orders/internal_landmarks.csv
python -m surveillance archive paired runs/full runs/paired.json --model selective_full_w32_d2_labels0.15
```

The model identifier above corresponds to the default profile. For a different configuration, use the identifier in the ledger's `model` column. Other contrasts include `blind` for removing both order and missingness information, `site_transport` for held-out sites, and `period_transport` for earlier-to-later and later-to-earlier accrual comparisons.

For a conventional benchmark, run `python -m surveillance traditional records runs/conventional.json`. It fits landmark logistic, time-varying Cox and joint longitudinal-survival models and evaluates a fixed biopsy trigger. The `archive` command also supports risk intervals, biopsy policies, encounter logs and reader decisions using the corresponding research tables. Run `python -m surveillance archive --help` to list these analyses.
