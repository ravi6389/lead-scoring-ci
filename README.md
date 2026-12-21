# Lead-scoring model with a CI/CD quality gate

A Random Forest that scores sales leads, wrapped in a pipeline that
retrains and re-checks it automatically on every change.

## What happens on every push

1. GitHub picks up the change
2. Installs Python and the libraries
3. Retrains the model on `data/leads.csv`
4. **Fails the build if test AUC drops below 0.75**
5. Saves the trained model and its metrics as a downloadable artifact

Step 4 is the point. The model cannot silently get worse.

## Run it on your machine first

```
pip install -r requirements.txt
python src/make_data.py      # only needed once; creates data/leads.csv
python src/train.py          # prints the AUC
pytest tests/ -v             # runs the gate
```

## Put it on GitHub

```
git init
git add .
git commit -m "Lead scoring model with CI gate"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo>.git
git push -u origin main
```

Then open the repo on github.com and click the **Actions** tab.
The pipeline will already be running.

## Prove the gate works

This is the part worth doing — it is what makes the story real.

1. Create a branch: `git checkout -b weaken-model`
2. In `src/train.py`, change `max_depth=8` to `max_depth=1`
3. Commit and push, then open a pull request
4. Watch the pipeline run, fail, and **block the merge**

A crippled model cannot reach the repository. That is a quality gate.

## Files

| File | What it does |
|---|---|
| `src/make_data.py` | Creates the sample dataset. Swap in your own CSV later. |
| `src/train.py` | Trains the model, writes `artifacts/metrics.json` |
| `tests/test_model.py` | The gate: AUC floor, model file exists, hot lead scores above cold lead |
| `.github/workflows/ci.yml` | The pipeline |

## Using your own data

Replace `data/leads.csv` with your own file, keep the target column named
`converted`, and delete `src/make_data.py`. Nothing else changes.

## Adding Azure ML later

Add one step after the tests pass that registers the model in an Azure ML
workspace. The gate stays where it is — only models that clear the floor
ever get registered.
