"""ILRS — Information Leakage Risk Score engine.

Public package for scoring the information-leakage risk of an LLM deployment
configuration. Produces one comparable 0-100 score built from five weighted
sub-scores (DCR, IPR, PLR, RCR, TDR).

Module boundaries (important for the academic design):
    schema.py       feature definitions, enums, defaults, validation
    labeller.py     TRANSPARENT config -> 5 sub-scores. Used ONLY to build the
                    synthetic training set and in tests. NEVER imported at
                    inference time.
    datagen.py      synthetic dataset generator (imports labeller)
    model.py        sklearn preprocessing pipeline + swappable estimator
    aggregation.py  weight normalisation, residual floor, ILRS = sum(w_i * R_i)
    scoring.py      loads the trained model, predicts sub-scores, aggregates
    db.py           SQLAlchemy models (Assessment, WeightProfile)
    app.py          Flask REST API
"""

__version__ = "0.1.0"
