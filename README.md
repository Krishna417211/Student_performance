# 🎓 Student Performance API

Predict a student's composite **Total Score** from their math, reading, and writing
exam scores — served over a clean **FastAPI**.

Originally the `Student_Performance_predictor.ipynb` notebook, refactored into a
reproducible project with a **pre-trained model that ships ready to run**.

---

## ✨ Highlights

- 🚀 **FastAPI** with interactive Swagger docs at `/docs`.
- 📦 **Pre-trained model committed** — clone, install, run.
- 🔁 **Reproducible** — dataset auto-downloads, one command retrains.
- ✅ **Typed & validated** requests (scores 0–100; bad input → `422`).

---

## 🚀 Quickstart

```bash
git clone https://github.com/Krishna417211/Student_performance.git
cd Student_performance
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000/docs**.

---

## 📡 API reference

| Method | Path             | Description                        |
|--------|------------------|------------------------------------|
| `GET`  | `/health`        | Liveness + model-loaded flag       |
| `GET`  | `/model/info`    | Version, training date, metrics    |
| `POST` | `/predict`       | Predict Total Score for one student|
| `POST` | `/predict/batch` | Predict for many students at once  |

### Example — `curl`

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"math_score":72,"reading_score":72,"writing_score":74}'
```

```json
{ "total_score": 7.2742, "model_version": "1.0.0" }
```

### Example — Python

```python
import requests
r = requests.post("http://127.0.0.1:8000/predict",
                  json={"math_score": 72, "reading_score": 72, "writing_score": 74})
print(r.json())
```

---

## 🧠 The model

```
[math score, reading score, writing score]
        │
   StandardScaler ──▶ PolynomialFeatures ──▶ LinearRegression   (target: Total Score)
```

**Dataset:** the [Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)
dataset (1000 students). Downloads automatically from a public mirror on first run.

**Test performance (this build):** R² ≈ 0.99.

### ⚠️ Honest note

The notebook defines the target as `Total Score = (math + reading + writing) / 30`,
i.e. a **deterministic function of the three inputs**. The model therefore essentially
rediscovers that formula (R² ≈ 1) rather than learning anything predictive. The API is
faithful to the notebook; treat it as a scoring/aggregation service, not a forecast.

---

## 🔁 Reproduce / retrain

```bash
PYTHONPATH=src python -m student_performance.train
```

---

## 🛠️ Tech stack

FastAPI · Uvicorn · scikit-learn · pandas · NumPy · Pydantic · joblib
