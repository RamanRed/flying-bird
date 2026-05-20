# Changelog

## 2026-05-20

- Added local data/model path defaults and environment-variable overrides for running outside Kaggle.
- Fixed SED training so the EfficientNet backbone receives gradients from the species classification loss while Perch distillation remains an auxiliary objective.
- Added robust parsing for soundscape segment start times stored either as numeric seconds or timedelta-like strings.
- Changed SED soundscape supervision to train and validate only on files with expert labels, avoiding accidental treatment of fully unlabeled soundscapes as all-negative examples.
- Hardened macro AUC evaluation to skip classes without both positive and negative examples in a fold.
- Made the SED scheduler work when debug mode sets warmup epochs to zero.
- Changed Stage 2 SSM training to fail clearly when real cached embeddings, scores, labels, or metadata are missing instead of writing checkpoints trained on random mock data.
- Fixed SWA serialization for LightProtoSSM so inference can load a plain model state dict.
- Kept inference post-processing in probability space before priors, confidence scaling, and rank gates; residual SSM corrections are now applied to probabilities.
- Made inference fail clearly when the required Perch ONNX model is unavailable.
