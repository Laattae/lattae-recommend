"""reco-ml-v3 ranking: collaborative-filtering embeddings + a learned ranker.

- cf.py: implicit-feedback matrix factorization (pure-Python SGD) -> user/item embeddings.
- features.py: feature extraction shared by training and serving.
- model.py: logistic-regression learning-to-rank over [cf, tag, freshness, position], with
  position carried at train time and zeroed at serving time for position-bias correction.
"""
