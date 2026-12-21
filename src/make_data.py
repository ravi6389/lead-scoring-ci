"""Creates a sample lead dataset. Run once. Replace with your real CSV later."""
import numpy as np, pandas as pd, pathlib

rng = np.random.default_rng(42)
n = 5000

company_size   = rng.integers(10, 5000, n)
pages_viewed   = rng.integers(1, 40, n)
emails_opened  = rng.integers(0, 15, n)
demo_requested = rng.integers(0, 2, n)
days_since     = rng.integers(0, 120, n)

# hidden rule the model has to learn
score = (0.0004*company_size + 0.08*pages_viewed + 0.12*emails_opened
         + 1.4*demo_requested - 0.02*days_since - 5.0)
prob = 1/(1+np.exp(-score))
converted = (rng.random(n) < prob).astype(int)

df = pd.DataFrame({
    "company_size": company_size,
    "pages_viewed": pages_viewed,
    "emails_opened": emails_opened,
    "demo_requested": demo_requested,
    "days_since_first_touch": days_since,
    "converted": converted,
})
pathlib.Path("data").mkdir(exist_ok=True)
df.to_csv("data/leads.csv", index=False)
print(f"Wrote data/leads.csv  rows={len(df)}  conversion rate={df.converted.mean():.1%}")
