# Model Card

## Intended Use

This project is intended for research engineering, portfolio demonstration, and
reproducible experimentation around physiological pain intensity classification.
It is not intended for clinical diagnosis, treatment decisions, or direct
patient monitoring.

## Inputs

Trial-level ECG, EDA/GSR, and EMG signal segments with pain intensity labels.

## Outputs

The pipeline produces trial-level pain intensity predictions and evaluation
metrics such as accuracy and macro F1 score.

## Limitations

- Synthetic demo outputs are not biomedical evidence.
- Physiological pain responses vary substantially across individuals.
- Dataset collection context, sensor placement, participant filtering, and
  split strategy can strongly affect reported performance. The original
  cross-validation was subject-dependent; see
  [evaluation_protocol.md](./evaluation_protocol.md) for why the leave-one-subject-out
  columns are the defensible numbers.
- Conventional feature-based classifiers may miss temporal patterns that are
  better captured by sequence models.
- Stronger validation is required before any real-world deployment.

## Ethical Considerations

Pain recognition systems can be sensitive because they infer internal human
states from physiological measurements. Any real deployment would require clear
consent, privacy protection, bias analysis, careful clinical governance, and a
well-defined human review process.
