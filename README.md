# WZ-TFRA

Core code for *WZ-TFRA: Paired-simulation assessment of highway work-zone operations*.

The forecasting branch estimates cumulative downstream crossings from recent traffic, weather availability and a notice. The GMTRF branch scores vehicle interactions from trajectories, object geometry and surface-specific braking data. It does not infer vehicle trajectories from predicted counts.

## Run the offline example

From the repository root with Python 3.10 or later:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

Python 3.12 and NumPy 2.3.5 were used to check this release. The demo requires neither a simulator nor a model server. It uses invented counts, a fictional maintenance notice, a preselected sentence and two illustrative braking curves. Its outputs are arithmetic examples, not the paper's performance estimates.

## From trajectories to counts

[First crossings](wztfra/crossings.py) takes time-ordered samples of the form
`(time_s, vehicle_id, direction, x_m)` plus section coordinates for E and W.
It interpolates the first directed crossing per vehicle, rejects time gaps over
0.21 s and counts only complete 300 s bins. Open and restricted runs must share
the arrival sequence and the pre-switch history.

## Forecasting

1. [Notice interpretation](wztfra/notices.py) uses an evidence selector and a deterministic parser. The selector returns a sentence from the original notice. The parser reads its lane counts, direction, dates and speed. The Chinese prompt and parsing patterns correspond to the study's notice format. For optional local inference, serve Qwen3-VL 4B Instruct under the alias `qwen3-vl-4b` at `http://127.0.0.1:18087/v1/chat/completions` with JSON schema support. In the demo substitute `notices.select_site(NOTICE)` for the supplied clause. No weights are bundled.
2. [Forecasting](wztfra/forecast.py) uses one or two completed 5-minute bins. Its six channels are crossings, scheduled arrivals, admissions, cumulative backlog, lagged precipitation and weather availability. A missing weather record and a recorded dry interval have distinct encodings. Fit the multi-output ridge model on training days only. The intercept is unpenalised.
3. Form one matched training pair per issue time and demand class. The adjustment is half the open-minus-restricted count difference for each future bin. At inference, recent mean demand selects the class. A bin ending in the active period receives a positive sign for three open eastbound lanes or a negative sign for one eastbound lane under the specified 20 km/h closure. Other conditions leave the numerical estimate unchanged.
4. Clip negative predictions to zero and sum the first 1, 3 and 6 bins for 5, 15 and 30 minutes. The default ridge penalty and correction weight are the manuscript settings. Keep source days separate across training, validation and testing. Paired branches from a day belong in the same split.

## Vehicle and facility risk

[Geometry](wztfra/geometry.py) and [GMTRF](wztfra/risk.py) use a common planar coordinate system, metres, seconds and radians. The example shows the object schema. Vehicle centres use `s,d`, heading is measured from the positive first axis, and length and width are full dimensions. Facilities are stationary. Supply a speed-ordered curve of (speed in m/s, positive effective deceleration in m/s²) for the vehicle and surface.

- Spatial proximity uses body clearance and closing speed. Facility closing speed is projected onto the Euclidean separation direction.
- The temporal score uses the first entry into a 0.5 m pair buffer within 3 s at constant velocity and heading. Spatial and temporal maxima retain their own object IDs.
- The stopping deficit is the positive part of required minus available distance, with a default reaction time of 1 s. A missing deficit means no eligible approach. Zero denotes an eligible approach with sufficient distance under the model. These scores are not collision probabilities.

## Data and scope

This release includes the core calculations, unit tests and synthetic examples. Full CARLA assets and orchestration, trained weights, baseline training pipelines, enterprise records and trial-level results are excluded. The synthetic example cannot regenerate the paper's tables. Requests for additional research code and simulated records can be addressed to the corresponding author. Access to the original operator data requires the data provider's approval.
