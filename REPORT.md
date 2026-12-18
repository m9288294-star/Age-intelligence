# MiVOLO v2 | CPU demo

## Modified age head (current demo)

Source: nlphuji/utk_faces, utk_faces_images.zip (23,708 JPEGs).
The seeded sample excluded the 390 prior test hashes and exact duplicates.
Six age bands (0–12, 13–19, 20–34, 35–49, 50–64, 65+) each contributed
30 training, 10 validation and 10 test images. Only the age row and bias
of the final linear layer changed. PyTorch CPU L-BFGS minimized Huber loss
with validation-selected regularization toward the original weights.
MAE on the same 60 test images: 4.242 years before and 4.032 after.
The youngest and 20–34 bands regressed slightly. See tuning.json.
The sample is small and identities and pretraining overlap are unknown.
For reproduction install torch, onnx and safetensors alongside demo requirements.
Place the source archive as utk.zip and iitolstykh/mivolo_v2 model.safetensors
as models/original.safetensors. Run tune_mivolo.py in a separate copy.
The app verifies the released file hash; a fresh export may differ.

## Original baseline on a different sample

All 390 unique recorded UTKFace test digests matched before the partial
archive ended. Mean absolute error: 3.570 years versus 5.677 for the
previous system. Median absolute error: 2.801 years. Within 5 years:
293/390; within 10 years: 371/390. Median local decode and prediction
time: 0.981 seconds. This is a reused face-chip benchmark; pretraining
overlap is unknown. It does not establish webcam or competition accuracy.

# Legacy fine-tuned age model: training and verification

## Additional preprocessing comparison

`compare_holdout.py` matches images in the supplied UTKFace archive to the
recorded holdout by their image digest and compares predictions on the same
images. On 390 matched images, the trained model had an MAE of 6.270 years
with the default face crop, 6.396 with a mirrored-view average, and 6.270 with
the full image. This archive contains already-cropped face chips; these results
do not establish which preprocessing works best on ordinary photos. The
archive is truncated and the holdout may overlap the original model's
pretraining. These results are exploratory and not an independent test.
The default remains the measured single-view face crop.

## Two-model comparison

The default adds a robust linear correction to the 60/40 estimate using
the 81 Cydral probabilities. Set AGE_FUSION=off for the previous version.
Five-fold selection on 390 validation images chose penalty 100. On the
previously inspected 390 test images MAE changed from 5.687 to 5.677,
within-five counts from 223 to 227 and within-ten from 325 to 324.
This small difference does not demonstrate improvement on new people.

The previous default used 60% CNN and 40% Cydral. Among CNN weights
0.40 through 0.75 in steps of 0.05, this minimized validation MAE
(5.197 to 5.169 years, 390 images). On the previously inspected 390
test images MAE changed from 5.697 to 5.687, a very small difference.

The earlier face-mode prediction equally averaged the original fine-tuned CNN
and the Cydral age predictor from `age-and-gender` 2.0.0. On the same 390
recorded holdout face chips, their paired mean absolute errors were 6.270 and
6.644 years respectively; the equal-weight average was 5.697 years. This
combination was chosen after looking at this holdout, so this is an exploratory
result, not an unbiased estimate of its accuracy on new people. The training
data of the external model could also overlap these images. Its predictions
cover ages 0 to 80, so the average can underestimate ages over 80. Test on an
independent, identity-disjoint set before making accuracy claims.

The external age weights are by Cydral Technology, converted to ONNX in the
`age-and-gender` package, and dedicated to the public domain under CC0 1.0.
The package supplies its license and model notices. Set `AGE_ENSEMBLE=off`
before startup to use only the prior model. The combination is used only for
the bundled `age-trained.keras` in face mode; other model paths and full-image
mode retain their original behavior.

To repeat the comparison from this folder after installing `requirements.txt`:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe compare_holdout.py 'C:\path\to\UTKFace.tar.gz'
```

## Method

The supplied gzip archive ends prematurely. The trainer recovered and used 1,952 readable, single-face UTKFace images after validation and byte-identical deduplication. The raw photos are not included. The trained head used 1,172 photos, configuration selection used 390, and a separate 390 were evaluated after selection; the split was stratified by labeled age. The original CNN's four convolutional blocks were frozen. Twelve heads were fitted with a robust loss and regularization toward the original weights. The validation criterion averaged overall MAE and the mean of age-band MAEs; it selected fine-tuning both dense layers with regularization 0.2 and age-band weight exponent 0.5.

## Paired holdout results

| Labeled age | Test photos | Original MAE (years) | Fine-tuned MAE (years) |
|---|---:|---:|---:|
| All | 390 | 6.40 | 6.27 |
| 0–12 | 53 | 3.90 | 3.75 |
| 13–19 | 20 | 7.86 | 7.79 |
| 20–34 | 165 | 4.13 | 4.72 |
| 35–49 | 68 | 5.80 | 6.24 |
| 50–64 | 49 | 9.95 | 8.56 |
| 65+ | 35 | 16.27 | 13.37 |

Both models produced valid outputs on all 390 photos. The fine-tuned model was within five years on 210 photos versus 213 for the original, and within ten years on 304 versus 311. The overall paired improvement was small (fine-tuned minus original: −0.13 years; approximate paired image-bootstrap 95% interval −0.38 to +0.11 years). The larger reductions were in the older age bands, with a trade-off for ages 20–49. The old model remains bundled for comparison and rollback. At least one 80-year-old test subject was estimated at 52.8 by the new app. These estimates must not be used to verify age or make consequential decisions.

The holdout was not used to tune this new head, but may overlap the original CNN's pretraining or contain the same people in different splits. No performance claims are made for new people or unconstrained photos. Use an external, consented, identity-disjoint set before choosing a production model. `age-trained.metrics.json` contains validation and holdout results; `age-trained.predictions.csv` contains paired holdout predictions without raw photos.

## Packaging verification

The asynchronous FastAPI app loaded the exact bundled `age-trained.keras` through the NumPy runtime. Six labeled holdout images (one from each age band) were submitted to `/predict` using the normal YuNet crop; all returned HTTP 200 and matched the evaluation predictions to API rounding. Automated suite: 12 passed, 2 optional TensorFlow tests skipped; JavaScript syntax check passed. The optional TensorFlow runtime was not verified in this environment.
