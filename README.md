# Depression Detection from EEG

Three deep learning models that classify major depressive disorder from EEG features, and a check of whether they work on new people.

The related research paper was **accepted at IEEE ICCCNT 2025**.

## Main finding

**The high scores do not carry over to new people.** The data has 1,458 rows from 64 people, about 23 rows each. The original random split put the same people in training and testing, so a model could recognise the person and not the illness.

| Model | Random split | People not seen in training |
|---|---|---|
| LSTM | 97.6% | 43.4% |
| Transformer | 98.0% | 45.0% |
| CNN-LSTM | 87.4% | 55.4% |
| Logistic regression | 92.4% | 42.2% |
| Always guessing the bigger group | 51.2% | 51.2% |

On new people, no model is reliably better than guessing. Results vary a lot between folds (by 8 to 19 points), because each fold tests only about 13 people.

The paper reports 98.6% for the LSTM and the Transformer. The runs saved in the notebooks give 98.3% for the LSTM, 97.9% for the Transformer and 85.3% for the CNN-LSTM. The notebooks use the random split.

## How it works

1. Load 1,458 samples with 204 EEG features each
2. Scale the features and drop those that barely change
3. Make a second copy with Gaussian noise added
4. Train on 80% of the samples and test on the other 20%

## How the fair test works

`evaluate.py` rebuilds the three designs in PyTorch, with some training settings changed for speed.

- The file with rows in their original order keeps each person's rows together, but does not say where one person ends. So each test part is one unbroken stretch, and 60 rows on each side are left out.
- Scaling is learned from the training rows only.
- Models train on clean data and are tested with rising noise. The noise in the notebooks was 1% of a feature's spread and changed nothing. With noise as large as the spread, the LSTM drops from 97.6% to 84.2% on the random split.

Two checks on this result:

- **Wider gaps.** Testing one or two people at a time, the LSTM scores 91% with no gap, 68% with 15 rows, 50% with 30 and 47% with 60. The score falls until the gap is longer than one person's rows.
- **A planted signal.** With a real difference added to the depressed group, the same test finds it (87% to 93%).

One limit: the features were scaled, and some were learned by an autoencoder, before this test. That was done on everyone together.

```bash
pip install numpy pandas torch pytest
python evaluate.py Normalizedfeatures_60.csv --in-order
pytest
```

The tests use made-up data. If your file has a column that names the person, use `--person column_name`.

## A new detector, from raw recordings

`people.py` starts again from raw EEG: a [public dataset](https://figshare.com/articles/dataset/EEG_Data_New/4244171) with 32 depressed and 29 healthy people. The archive holds two people twice under different numbers; the copies are left out. It measures brain wave power and how brain areas work together, and gives one answer per person.

| Tested on people not seen in training | Accuracy |
|---|---|
| Detector | **83.2%** (finds 85% of depressed, clears 81% of healthy) |
| Shuffled labels | 52% |
| Only the number of signals in the file | 86.9% |
| Only frequencies from 45 Hz up, mostly mains hum and muscle | 84.9% |

**This does not prove that it detects depression.** The two groups were mostly recorded in different months and with different settings, so the settings alone give the same score.

### The same detector on a second dataset

[OpenNeuro ds003478](https://openneuro.org/datasets/ds003478), second recording: 118 people from one lab, 45 with a high depression score (BDI 14 or more) and 73 with a low one (under 7). The method was fixed before this test. Balanced accuracy counts both groups equally, so guessing gives 50%.

| Tested on people not seen in training | Balanced accuracy |
|---|---|
| Detector | **53.6%** |
| Shuffled labels | 49% (42% to 60%) |
| Trained on the first dataset, tested on this one | 50.5% |
| Trained on this one, tested on the first | 53.8% |

**On this data the detector is no better than guessing**, and what it learned on one dataset does not work on the other. Models with richer measures, below, carry over a little.

Limits: a high BDI score is a questionnaire result, not a diagnosis. The author of the data says the second recording was never checked. The first recording was not tested here.

```bash
pip install scipy
python people.py folder_with_recordings
```

## Which part of the head shows it

![Two heads seen from above. Beta waves are higher in the depressed group in both datasets, most in the centre and front middle in the second.](brain_map.png)

With eyes closed, the depressed group has a larger share of **beta waves**, mostly over the **centre and front middle** of the head. The centre was the strongest place in the first dataset. The same difference is there in the second (0.5 standard deviations, p = 0.009; after adjusting for sex, age and file type, p = 0.02).

This is a difference between group averages, too small to tell for one person. Three limits:

- EEG is measured on the scalp. It shows areas of the head, not exact structures inside the brain.
- After also adjusting for muscle activity it is weaker (p = 0.07), so part of it may be muscle.
- In the second dataset it comes mostly from one of the two kinds of recording file.

## Other models

`models.py` gives each person 456 measures. Balanced accuracy on people not seen in training:

| Model | First dataset | Second dataset | Trained on first, tested on second | Trained on second, tested on first |
|---|---|---|---|---|
| PCA + LDA | 89.4% | 57.2% | 57.8% | 75.4% |
| RBF kernel | 90.0% | 54.0% | 64.0% | 65.4% |
| Small neural network | **90.1%** | 53.0% | 60.8% | 67.6% |
| Ridge | 76.5% | 47.9% | 54.4% | 50.9% |

**The 90% is only for the first dataset**, where recording settings differ between the groups and can lift the score. On the second dataset the best of these four is 57%. With several models tried, the best one always looks a little better than it is.

```bash
pip install matplotlib
python models.py first_folder second_folder
python brain_map.py first_folder second_folder brain_map.png
```

## Notebooks

- [LSTM](Models/LSTM_MODEL.ipynb)
- [CNN-LSTM](Models/CNN_LSTM_Model_RP.ipynb)
- [Transformer](Models/Transformer_Model_.ipynb)

The notebooks read `s_Normalizedfeatures.csv` from Google Drive, with an `MDD` column as the label. Install the libraries with `pip install -r Requirements.txt`.

Built with TensorFlow, Keras and scikit-learn. For research only, not for diagnosis.
