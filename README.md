# Where depression shows in the EEG

Recordings of brain waves from two labs, 180 people. Two questions: which part of the head differs in people with depression, and can a model spot it in someone it has never seen?

![Three heads seen from above. In each one the depressed group has more beta waves, strongest around the centre in the second lab.](brain_map.png)

## What I found

**The depressed group has more beta waves over the centre of the head.** It showed in one lab, then in other people at a second lab, then in those same people an hour later.

| Check, eyes closed | Result |
|---|---|
| Second lab, first recording | gap of 0.69 standard deviations, p = 0.0004 |
| After adjusting for sex, age and file type | 0.60, p = 0.002 |
| Same people an hour later | 0.58, p = 0.003 |
| Does each person's value stay the same? | yes, correlation 0.90 |

The test on the first recording was [written down before looking at the signal](PLAN.md).

**It is not strong enough to diagnose anyone.** On people the model never met (50% is guessing):

| Detector | Second lab |
|---|---|
| Centre beta alone, one number | **66.5%** |
| CNN and PCA + LDA together | 60.7% |
| PCA + LDA, 456 measures | 60.0% |
| CNN on the raw signal | 55.2% |

One number did better than the deep model. The one number was tried after the plan, so it counts as extra. The combined model is not clearly better than luck: with shuffled labels it gave 47% to 65%.

## Why high scores can mislead

- **The same person in training and testing.** The related paper reports 98.6%. That test split rows at random, and each person has about 23 rows. On people not seen in training, the same three designs score 43% to 55%.
- **The recording gives it away.** In the first lab a model reaches 90% on unseen people. But the number of signals in the file, with no brain data at all, gives 87%.
- **Copies.** The first archive holds two people twice, under different numbers. They are left out here.

## Limits

- EEG is measured on the scalp. It shows areas of the head, not exact structures inside the brain.
- Part of the beta difference may be muscle. After adjusting for muscle activity in the first recording it is 0.49 (p = 0.015).
- In the second lab, depressed means a high score on a questionnaire (BDI 14 or more), not a diagnosis. Medication is not known.
- For research only, not for diagnosis.

## Run it

```bash
pip install numpy scipy torch matplotlib pandas pytest
python check_area.py second_lab_folder        # the brain area
python brain_map.py first_folder second_folder brain_map.png
python cnn.py second_lab_folder               # the combined model
python models.py first_folder second_folder   # simpler models, both labs
python people.py first_folder                 # the recording check
python evaluate.py Normalizedfeatures_60.csv --in-order   # the paper's three designs
pytest
```

Data: [first lab](https://figshare.com/articles/dataset/EEG_Data_New/4244171) (W. Mumtaz) and [second lab](https://openneuro.org/datasets/ds003478) (J. F. Cavanagh). Neither is copied here. Put the files of one dataset in one folder.

Others have shown the recording problem in the first archive too: [Brain Sciences, 2026](https://www.mdpi.com/2076-3425/16/11/1275).

## The paper

“Impact of Feature Variability and Perturbation on Time Series Models for EEG-based Depression Classification”, accepted at IEEE ICCCNT 2025. Its notebooks: [LSTM](Models/LSTM_MODEL.ipynb), [CNN-LSTM](Models/CNN_LSTM_Model_RP.ipynb), [Transformer](Models/Transformer_Model_.ipynb).
