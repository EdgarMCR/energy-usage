# energy-usage

Weather-normalised comparison of gas heating demand before/after a refurbishment.

```bash
uv sync
cp config.example.toml config.toml   # then set your approximate latitude/longitude
uv run energy-usage --gas data/gas.csv \
  --baseline 2024-11-01:2025-03-31 --comparison 2026-10-01:2026-11-30 \
  --baseline-label "Winter 24/25" --comparison-label "Winter 26/27" \
  --out reports/winter24_vs_winter26
# Full heating seasons once available:
#   --baseline 2024-11-01:2025-03-31 --comparison 2026-10-01:2027-04-30
# Extra regressors: --features hdh hdh_prev wind_mean solar_kwh_m2
```

Personal files are git-ignored: `data/` (meter exports), `reports/`, `cache/` and `config.toml`
(location). Only `config.example.toml`, which holds placeholder coordinates, is committed.

Hourly weather comes from the Open-Meteo archive (ERA5) and is cached in `cache/`.

## Analysis flow

```mermaid
flowchart TD
    subgraph Inputs
        CSV["Octopus gas CSV<br/>half-hourly kWh"]
        CFG["config.toml<br/>approx. latitude/longitude"]
        API["Open-Meteo archive (ERA5)<br/>hourly temp, wind, sun"]
    end

    CSV -->|meter.load_consumption| GAS["Half-hourly gas<br/>(Europe/London time)"]
    CFG -->|config.resolve_location| LOC[Location]
    LOC --> WX
    API -->|"weather.OpenMeteoClient<br/>+ CachedWeatherSource (cache/)"| WX["Hourly weather"]

    GAS -->|meter.daily_totals| DG["Daily gas<br/>(complete days only)"]
    WX -->|features.daily_features| DF["Daily features<br/>hdh = Σ max(0, 15.5 °C − T_h)<br/>t_min, wind, sun, weekend"]
    WX -->|features.daily_temperature_profiles| PR["24-hour temperature<br/>profile per day"]

    DG --> DT["Daily table"]
    DF --> DT
    DT -->|"periods.Period.mask<br/>before / after"| SPLIT{{"Baseline period | Comparison period"}}

    SPLIT -->|model.fit_linear| SIG["Energy signature per period<br/>Gas(d) = a + b·hdh(d)"]
    SIG -->|"model.estimate_saving<br/>baseline model on comparison weather<br/>+ bootstrap 95% CI"| SAV["Weather-normalised saving"]
    PR --> MATCH
    SPLIT -->|"matching.match_days<br/>3 nearest by RMS °C, same day type"| MATCH["Matched days"]

    SIG --> CHK["checks.all_warnings<br/>coverage, extrapolation"]
    SAV --> RES(["analysis.ComparisonResult"])
    MATCH --> RES
    CHK --> RES
    GAS --> RES
    WX --> RES

    RES -->|report.write_report| HTML["reports/&lt;name&gt;/report.html<br/>intro, model equation, results,<br/>charts, matched-days table"]
    RES -->|annex.write_annex| ANNEX["annex/*.png<br/>each day vs closest match:<br/>gas, temperature, sun, wind"]
    ANNEX --> HTML
    RES -->|cli| OUT["Console summary + warnings"]
```

Everything between the inputs and `ComparisonResult` is pure; files are read or written only by
`meter`, `weather`, `config`, `report`/`annex` and `cli`. A GUI would call
`analysis.compare_periods(...)` and reuse the chart functions in `report`/`annex`.

## Method
- **Heating degree-hours (HDH)**: `sum(max(0, 15.5 °C − T_hour))` per local day, so the shape of the
  day matters, not just its mean.
- **Energy signature**: `gas/day = baseload + k·HDH` fitted per period; `k` ≈ heat-loss rate.
- **Weather-normalised saving**: the baseline model predicts comparison-period use from that
  period's actual weather; bootstrap gives a 95% CI.
- **Matched days**: each comparison day is paired with the 3 baseline days (same weekday/weekend
  type) whose 24-hour temperature profiles are closest (RMS °C).

## Interpreting the comparison

### What is compared
- **Energy (kWh), not cost.** Tariffs change between periods; kWh isolates how much heat the
  house needed.
- **Whole local days (00:00–24:00, Europe/London).** Days with missing meter intervals are dropped.
  DST days (23/25 h) are handled.
- **Periods.** Currently November 2024 (before) vs November 2026 (after). The refurbishment ran
  April 2025 – April 2026, so that window is never used. Later the comparison will use full
  heating seasons (October–April).

### Reading the outputs
| Output | Meaning | Refurbishment should show as |
|---|---|---|
| `k` (kWh per degree-hour) | extra gas per degree-hour below 15.5 °C ≈ heat-loss rate | lower in the after period |
| baseload (kWh/day) | weather-independent use: hot water, cooking, boiler losses, and anything the model can't attribute to HDH | roughly unchanged |
| weather-normalised saving | after-period actual vs what the *before* model predicts for the *after* weather, with a bootstrap 95% CI | positive, CI above 0 |
| matched days | each after-day vs the 3 most similar before-days by hourly temperature | after below before |

The report and CLI print **data warnings** in two cases. The first is when a period has complete
data for fewer than 90% of its requested days; the gas export starts on 1 Nov 2024, so October
2024 is empty. The second is when more than 10% of after-period days have weather outside the
range seen in the before period, so the saving relies on extrapolating the model. Treat results
with warnings as provisional.

If the CI includes 0, the data can't yet distinguish a saving from noise. One month gives a wide
interval; a full season narrows it a lot. Matched days are easy to interpret but biased when one
period is colder than the other: cold days get matched to warmer ones. Treat the regression as the
primary result.

### Known confounders
- **Thermostat schedule and setpoints.** These dominate. The current schedule is 16 °C overnight,
  rising to 18 °C at 04:00. The 2024 settings are unknown. The meter profile suggests heating then
  started around 05:30 with a large 18:00–23:00 peak. As a rule of thumb, each 1 °C of setpoint
  difference changes heating gas by about 6–10%, so a 1 °C warmer 2024 setting would make the true
  refurbishment saving roughly that much *smaller* than the reported one, and a 1 °C cooler setting
  that much *larger*.
- **Why not restrict to e.g. 07:00–22:00?** Insulation changes *when* gas is burnt, not only how
  much. Nov 2024 → Nov 2026: 22:00–04:00 fell 374 → 117 kWh (the house holds heat better), while
  the 04:00–07:00 warm-up rose 330 → 498 kWh (heat stored for the day). A daytime window would
  drop the night saving and leave out the warm-up that pre-heats the day, so it would be biased in
  both directions. Whole-day totals count all the gas a given schedule needs. The gas-profile chart
  shows the time-of-day shifts.
- **Occupancy, hot-water habits and boiler changes.** These all move baseload or `k`. According to
  the occupants, none of these changed.
- **Weather beyond temperature.** Wind and sun affect heat loss. Add
  `--features hdh wind_mean solar_kwh_m2` (or `hdh_prev` for thermal lag) as a sensitivity check.
  Extra regressors need many days of data, so use them on full seasons.
- **Weather data** is ERA5 reanalysis on a ~25 km grid near the house, not an on-site sensor. This
  is fine for comparing day to day, but absolute temperatures may differ slightly from local
  readings.

### Getting a cleaner answer
- Use full October–April seasons.
- If the 2024 schedule is known or can be reconstructed, run the current schedule for a test period
  and compare like with like.
- Note setpoint changes from now on, so they can later be added as a model feature.

## Layout
`config` (private location) · `checks` (data warnings) · `annex` (per-day comparison figures) ·
`periods` · `meter` (CSV → series) · `weather` (`WeatherSource` protocol, Open-Meteo client, cache)
· `features` · `model` · `matching` · `analysis` (pure `compare_periods` → `ComparisonResult`; the
API a GUI should call) · `report` (chart functions draw on a given matplotlib `Axes`) · `cli`.

## Quality checks
```bash
uv run pytest          # with coverage
uv run ruff check .    # includes McCabe complexity ≤ 5
uv run mypy            # strict
```
