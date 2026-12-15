# AI-Based Traffic Management System

A team capstone project at San Francisco Bay University, Summer 2024, for [CONFIRM course name].

It is a Streamlit app for a four-way intersection. You upload one video for each approach (North, East, South and West). YOLOv8 counts the vehicles in the frames, scikit-learn regressors predict traffic from past data and suggest a green time for each side, and the counts and green times are saved in a SQLite database.

## How it works
- **Detection** (`Yolo` class in `utilities.py`). Each frame goes through two YOLOv8 models: a stock model picked in the app (yolov8n, s, m, l or x, default yolov8s) and a model fine-tuned on emergency vehicles. Where a fine-tuned box overlaps a stock box with IoU above 0.5, the fine-tuned box is kept. Detections above 0.5 confidence are counted as car, bus, truck, motorcycle, bicycle, fire truck, ambulance or police.
- **Traffic prediction** (`Halo` class). Predicts car, bus, truck, bicycle and motorcycle counts for a side from the date, time and side. The model choices are random forest, SVR, gradient boosting, k-nearest neighbors and extra trees, fitted on the `detections` table.
- **Green time** (`Jelo` class). Predicts the green time for a side from the vehicle counts, the side and the timestamp. The model choices are decision tree, ridge, lasso, elastic net and Bayesian ridge, fitted on the `detections` and `lights` tables joined, with 20% held out for the metrics shown in the app.
- **Weighting.** The counts passed to `Jelo` mix the YOLO counts and the `Halo` prediction. A slider sets the weight of the real (YOLO) counts and the prediction gets the rest. Each vehicle type also has its own weight. The red time for a side is the sum of the green times of the other three sides.
- **Storage.** For every processed frame, the YOLO counts go into the `detections` table and the predicted green time into the `lights` table.

## Files
- `run.py`: entry point. Opens the database and starts the app with `app.run(frameRate=8)`, so every 8th frame is processed. Commented-out lines refill the database with random data or fine-tune a YOLO model.
- `utilities.py`: the `Database` (SQLite), `Yolo`, `Halo`, `Jelo` and `elight` (the Streamlit page) classes.
- `requirements.txt`: opencv-python-headless, pandas, numpy, streamlit, ultralytics and scikit-learn, with no versions pinned.
- `DB/historical.db`: the SQLite database. It has 10,371 rows in `detections`, dated 2024-04-22 to 2024-08-14. In 8,644 of them the green time equals `int(10 + 0.5 * total)`, the formula `Database.fillRandom` uses when it generates random data (`utilities.py` line 137).
- `sans_haze_object_only.v1i.yolov8.zip`: the emergency vehicle dataset used for fine-tuning, a Roboflow export in YOLOv8 format with 30 classes and train, valid and test splits. `DS/` holds an identical copy and a placeholder file `a`.
- `ast/traffic.png`: page icon.
- `Capstone Final Report.pdf` and `Capstone Final Report.docx`: the project report.
- `Presentation_Screenshot.Jpg`: overview of the presentation slides.

## Run
Run from the repo folder, since every path is built from the working directory.

```bash
pip install -r requirements.txt
streamlit run run.py
```

In the app, pick the date and time, upload all four MP4 videos, pick a YOLO model, a Halo model and a Jelo model, set the weights and press **Start Analysis**. The Halo and Jelo models have to be picked first, because their `predict` methods raise an error when no model was fitted (`utilities.py` lines 710 to 711 and 844 to 845). All four videos are needed because the red time step indexes four sides (lines 1158 to 1161).

### Missing files and path problems
- **Model weights are not in the repo.** `Yolo.__init__` loads `md/<model>.pt` (stock YOLOv8 weights) and `pt/yolov8sFinetuned.pt` (the fine-tuned model) for every model choice (`utilities.py` lines 405 to 413). The page creates `Yolo('yolov8s')` as soon as it loads (line 1025), so it needs at least `md/yolov8s.pt` and `pt/yolov8sFinetuned.pt`. The fine-tuned file is not included anywhere in this repo. `Yolo.finetune` saves its result as `<model>Finetuned.pt` in the working folder (line 590), not in `pt/`, and the fine-tuning lines in `run.py` also go through `Yolo.__init__`, so they need the fine-tuned file to exist too.
- **Folder name case.** `run.py` line 4 opens `db/historical.db`, but the folder in the repo is `DB/`. The commented fine-tuning line (`run.py` line 16) reads `ds/data.yaml`, but the folder is `DS/` and `data.yaml` is still inside the zip. This works on Windows, where file names are not case sensitive, but on Linux the folders have to be renamed or the paths changed.

## Dataset
The emergency vehicle images come from [sans_haze_object_only](https://universe.roboflow.com/emergencyvehicles/sans_haze_object_only) (version 1) on Roboflow Universe, provided by a Roboflow user under the CC BY 4.0 license, as stated in `README.dataset.txt` and `data.yaml` inside the zip.
