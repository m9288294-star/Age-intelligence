# iWise London — Age Estimation

## MiVOLO v2 demo

The default server now uses YuNet and the bundled MiVOLO v2 age-only
ONNX export on CPU. On the presentation PC run START-WINDOWS.bat.
On another Windows x64 PC use Python 3.11 and the virtual environment
commands below with requirements-demo.txt instead of requirements.txt.
Open http://127.0.0.1:8000/ and check /health for mivolo-tuned.onnx.
On a new Windows PC with Python 3.11 run INSTALL-DEMO.bat first.
The supplied modified model changes only the age regression row and bias.
For the baseline set MODEL_PATH=models/mivolo-v2.onnx before running uvicorn directly.
For a live demo use one clear, front-facing portrait in even light.

The model uses a tight face crop letterboxed to 384 square and a black
body input, both normalized with ImageNet statistics. The model estimates
apparent age. No photograph is sent to an external inference service.
Weights: https://huggingface.co/Sam-Apostel/mivolo-v2-age-onnx
Original: https://huggingface.co/iitolstykh/mivolo_v2 (Apache 2.0).
Credit: Kuprashevich, Alekseenko and Tolstykh, arXiv:2403.02302.

The CNN training, evaluation and ensemble settings below describe the
legacy version. Use MODEL_PATH=age-trained.keras to restore it with the
full requirements. For MiVOLO run python benchmark_mivolo.py ARCHIVE
with the original UTKFace gzip archive.

A single-server web app for estimating apparent age from a portrait. The browser interface and FastAPI backend are served by the **same Python server**. It does not establish or verify a person's actual age. Do not use age estimates for access, eligibility, identity, or consequential decisions.

## Contents

- `app.py` — FastAPI server, web page routes, health check, and `/predict` endpoint.
- `age_pipeline.py` — safe image decoding, YuNet/Haar face detection, face crops, and Keras model inference.
- `static/index.html`, `static/style.css`, `static/script.js` — user interface. JavaScript uploads a selected image or camera frame to `POST /predict` and displays the response.
- `age-trained.keras` — the fine-tuned age CNN, loaded by default. `moddel.keras` preserves the original weights for comparison or rollback.
- `age_cnn.py` — CPU inference from these archives with NumPy. TensorFlow is optional.
- `train_age.py` — reproducible head fine-tuning with age-stratified training, validation and test splits.
- `models/face_detection_yunet_2023mar.onnx` — bundled YuNet **face detector**, not the age model; `models/YUNET-LICENSE` accompanies its weights.
- `evaluate.py` — evaluation report generator for your labeled portraits.
- `requirements.txt` — Python package requirements.
- `REPORT.md` — test summary and how to create a real accuracy report.
- `tests/` — automated tests.

## Run locally

Use 64-bit Python 3.11 (Windows x64, Linux x64, or Apple Silicon macOS) and an internet connection to install dependencies. Work in a **terminal**, not inside the Python `>>>` interpreter. No model download, retraining, or dataset is needed after dependency installation.

### Windows PowerShell

Extract the ZIP and open PowerShell inside the `age-estimator-trained` folder (where `app.py` and `age-trained.keras` are). Run the following commands. Using the virtual environment's Python directly avoids activation-policy errors:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

### macOS / Linux

```bash
cd /path/to/age-estimator-trained
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Visit <http://127.0.0.1:8000/>. Keep the server terminal open. Stop it with **Ctrl+C**. The live camera needs permission and a secure context: `localhost` works locally; other computers typically require HTTPS.

Check <http://127.0.0.1:8000/health>. `model_loaded` must be `true` before age predictions work. Open <http://127.0.0.1:8000/docs> for the automatically generated API documentation. If port 8000 is in use, change `--port` and use the same new port in the browser.

## Is the UI connected to the backend?

**Yes.** FastAPI serves `static/index.html` at `/`, `static/style.css` at `/static/style.css`, and `static/script.js` at `/static/script.js`. The UI checks `GET /health` and submits the selected image/camera frame as a multipart `file` to `POST /predict`; it then displays the returned age. Since these routes share one origin, you do not need a separate frontend server or CORS setup for local use. Open the UI at `http://127.0.0.1:8000/`—not as a `file://` page—and use the same host/port consistently.

The interface remains accessible if the file is missing or fails to initialize. In those cases it shows **MODEL MISSING** or **MODEL LOAD ERROR**, respectively, and inference returns HTTP 503. For a load error, check the Uvicorn terminal. Cross-origin API access is off by default; `ALLOWED_ORIGINS` is optional for deployments with an intentionally separate frontend.

## Bundled model and preprocessing

`age-trained.keras` reuses the original CNN encoder and fine-tunes the two dense layers. The input remains 128×128 RGB in [0, 1] and the scalar output is in years. In the default face mode, its estimate is averaged with the Cydral age model from `age-and-gender`. This combination reduced error on the available holdout, but was selected using that same holdout and has not been validated on independent people or ordinary camera portraits. The external model covers ages 0–80 and may underestimate older people. `moddel.keras` is the unchanged original. For another compatible, trusted Keras model, install `requirements-tensorflow.txt`, set `AGE_RUNTIME=tensorflow` and `MODEL_PATH` before startup, and match its preprocessing. See `REPORT.md` for the measured trade-offs.

## Match preprocessing to training

Settings must match the age model's original training pipeline. Do not assume face crops always improve accuracy; full photographs may be correct for a model trained on full photographs.

| Environment variable | Default | Use |
| --- | --- | --- |
| `AGE_IMAGE_MODE` | `face` | `face` uses one square, padded face crop; `full` uses the entire photo. |
| `AGE_FACE_DETECTOR` | `yunet` | `yunet` uses the bundled ONNX detector and picks a detection size based on the image; `haar` selects the previous detector. Relevant to face mode. |
| `AGE_VIEWS` | `single` | `flip` averages original and mirrored estimates; adds inference cost and only helps if validation shows lower error. |
| `AGE_ENSEMBLE` | `on` | Average with the Cydral model for the bundled model in face mode; set to `off` to use the CNN alone. |
| `AGE_INPUT_RANGE` | `zero_one` | Input scaling: `zero_one`, `raw` (0–255), or `minus_one_one` (−1 to 1). Match training, including any in-model rescaling layer. |
| `AGE_OUTPUT_MULTIPLIER` | `1` | Apply only the known multiplier needed to reverse training-target scaling. |
| `AGE_OUTPUT_OFFSET` | `0` | Apply only the known offset needed to reverse training-target scaling. |
| `MODEL_PATH` | `./age-trained.keras` | Path to the trained age model. To restore the original, set `MODEL_PATH` to `moddel.keras`. |
| `AGE_RUNTIME` | `numpy` | Inference for the bundled CNN; use `tensorflow` for other compatible models after installing the optional requirements. |

Example in PowerShell (before starting the app):

```powershell
$env:AGE_IMAGE_MODE = 'full'
$env:AGE_INPUT_RANGE = 'zero_one'
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Example in macOS/Linux:

```bash
AGE_IMAGE_MODE=full AGE_INPUT_RANGE=zero_one .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## Generate a meaningful accuracy report

`REPORT.md` documents the report and its limits. To measure age-estimation error, provide consented, held-out portraits and a verified label giving each person's age **on the date that particular photograph was taken**. Use only images you are authorized to process. Keep subjects in the evaluation data out of model training. Create `labels.csv` with paths relative to the CSV:

```csv
image,age
photos/portrait-a.jpg,26
photos/portrait-b.png,53
```

With the model and dependencies installed, run the command below from this directory using the virtual environment's Python (`.\.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on macOS/Linux):

```bash
python evaluate.py labels.csv --model age-trained.keras
```

The command evaluates full image, Haar crop and YuNet crop, with and without a horizontal flip. It reports mean absolute error (MAE), signed bias, number of evaluated images, and coverage, overall and in age bands. Compare **paired MAE change on shared images** as well as coverage; lower is better on those shared images. The separately provided `UTKFace.tar (2).gz` has an incomplete gzip stream and is not bundled. This does not prevent inference with the uploaded weights, but the incomplete archive cannot reproduce the original training or held-out split. Use a complete, independently held-out, authorized evaluation set; choose settings on validation data before measuring final performance.

## Re-run fine-tuning

Use an authorized UTKFace archive or folder. The trainer reads complete JPEG files, removes byte-identical copies, extracts frozen features, fits robust age heads, and selects one configuration on the validation split before evaluating the held-out split. It does not download a dataset or perform end-to-end CNN training.

```bash
python -m pip install -r requirements-training.txt
python train_age.py /path/to/UTKFace.tar.gz --output age-retrained.keras
```

The input archive is not bundled. Training writes a `.keras` model, a metrics JSON and a prediction CSV alongside it. Retain the original model and check an independent set before releasing a retrained version. A tuned model may help older faces without improving all age ranges.

## Run tests

```bash
python -m pip install httpx
python -m unittest discover -s tests -v
node --check static/script.js
```

Use the virtual environment's Python for these commands. The tests cover decoding and orientation, bundled YuNet detection, face handling, API behavior, model loading and inference settings. TensorFlow-dependent tests are skipped if the runtime is not installed. The end-to-end inference tests confirm that outputs are usable by the API, not that ages are accurate.

## Face detector licence

The included YuNet March 2023 weights are from [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) under the included MIT licence (`models/YUNET-LICENSE`). Model SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.


🌐 **Repository Link:** [Age-Intelligence Repository](https://github.com/m9288294-star/Age-Intelligence)
