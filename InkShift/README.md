# InkShift

**Can a failing evaluation pipeline look healthy?** A frozen digit classifier scored **95.3%** on a clean batch. Exchanging two label codes in the evaluator cut its measured accuracy to **77.2%**. The inputs, predictions and mean confidence were identical.

Open [docs/index.html](docs/index.html) locally in a browser after downloading this repository. It runs offline with no Python installation. Select **Labels delayed**, compare **Clean batch** with **Swapped labels**, then restore **Labels available**. Switch to **Scanner shift** to see a failure that is visible from the inputs alone.

## Results on 360 held-out rows

| Scenario | Input ROC AUC | Mean confidence | Accuracy | Set coverage | Errors accepted at 90% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.464 | 94.2% | 95.3% | 89.4% | 2 of 296 |
| Swapped codes 3 and 8 | 0.464 | 94.2% | 77.2% | 71.9% | 59 of 296 |
| Half-pixel shift | 0.953 | 85.6% | 83.3% | 68.6% | 12 of 212 |
| Both faults | 0.953 | 85.6% | 70.6% | 57.8% | 49 of 212 |

The swap is an intentional bug in the scoring dictionary. The underlying recognizer has exactly the same ability to read digits. Monitoring only features and prediction scores cannot detect a fault that leaves both intact. A real service could check known input–label pairs at each release, version the label dictionary, then reconcile delayed outcomes by model and schema version.

[All ten benchmark rows](docs/results.csv) include five horizontal offsets, each evaluated with both label dictionaries. The dashboard also exports individual decisions. Delayed mode omits the label and correctness columns from exports. The demo bundles all outcomes, so the display switch is a teaching aid and provides no data security.

## How it works

1. **Split once.** The 1,797 digit samples bundled with scikit-learn are divided into 1,078 training, 359 reference and 360 evaluation rows. The stratified row splits use seeds 42 and 43. Scale the 64 intensities by 16 and fit a multinomial logistic classifier only to the training rows.
2. **Replay against a fixed model.** Interpolate between each pixel and its left neighbour at offsets of 0, 0.25, 0.5, 0.75 and 1 pixel. The left border uses zeros. Run inference once per offset. Reuse the same probabilities when interchanging codes 3 and 8 in the evaluator.
3. **Score input shift without outcomes.** A second logistic classifier predicts reference versus replay membership from pixel features. Report the mean of five held-out ROC AUC scores. A value near 0.5 suggests the detector has little separation power for this batch. Scores below 0.5 are possible. A high value signals distinguishable inputs and says nothing on its own about prediction quality.
4. **Check prediction sets.** For reference size n and target coverage 0.90, sort true-class probabilities from high to low and take rank ceil((n + 1) × 0.90). Include each class at or above this cutoff. The set can be empty. Split conformal coverage is a marginal property under exchangeability. A particular sample can miss its target, and shifted batches can break that assumption.
5. **Test a review policy.** Predictions at or above the chosen confidence threshold are accepted. The remainder go to review. Compare the number of accepted errors with the workload. Thresholding changes the selection of cases. The model and prediction sets remain fixed.

## Reproduce

Use Python 3.12. From the InkShift directory, create and activate an environment, then install the dependencies. The commands below use a Windows PowerShell activation line. On Linux or macOS use `source .venv/bin/activate` instead.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m inkshift.build
```

The build writes the standalone HTML and the benchmark CSV to `docs/`. With Node.js 22 or later, run `node tests/report.test.cjs` to check the dashboard calculations against Python, exercise the review controls, and verify both CSV formats. This uses a small in-memory DOM stub. Visual layout is outside its scope.

## Local serving API

Run `python -m uvicorn inkshift.api:app` and open [interactive API documentation](http://127.0.0.1:8000/docs). The service trains once at startup. No external model downloads or keys are needed.

| Method | Route | Request | Response |
| --- | --- | --- | --- |
| POST | /predict | pixels, 64 row-major numbers in [0, 16] | best digit, confidence and prediction set |
| POST | /monitor | samples, 25–1,000 rows with 64 values each | batch size, domain AUC, mean confidence and mean set size |

With the server running, try these requests in a second terminal from the same Python environment.

```python
import httpx
from sklearn.datasets import load_digits
from inkshift.experiment import split_rows, translate

x, y = load_digits(return_X_y=True)
_, _, test = split_rows(y)
batch = translate(x[test], 0.5).tolist()
with httpx.Client(base_url="http://127.0.0.1:8000", timeout=30, trust_env=False) as client:
    print(client.post("/predict", json={"pixels": batch[0]}).raise_for_status().json())
    print(client.post("/monitor", json={"samples": batch}).raise_for_status().json())
```

## Scope and limitations

The project uses controlled faults and one row split of the dataset packaged by scikit-learn. This split does not isolate writers or represent a live scanner. The AUC detector can miss nonlinear drift. Softmax confidence can be poorly calibrated. Reusing the same test cases supports paired comparisons, and the ten trials should not be treated as independent. The local API fits the detector per batch and has no authentication or rate limiting. Keep it on localhost.

## Data and implementation credits

E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dashboard uses a subset from [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). It contains selected digit features and simulated translations and label-code changes. Original labels remain available for comparison.

This project was developed with AI assistance. The benchmark table comes from executing the included experiment. The Python tests and JavaScript checks cover the split, mapping, perturbations, scoring, API and report.
