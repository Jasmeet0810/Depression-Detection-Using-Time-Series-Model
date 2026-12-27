# Depression Detection from EEG

Three deep learning models that classify major depressive disorder from EEG features, tested with and without added noise.

The related research paper was **accepted at IEEE ICCCNT 2025**.

## Results

The accepted paper reports 98.6% accuracy for the LSTM. The table shows the runs saved in these notebooks, on 292 test samples:

| Model | Clean features | With added noise |
|---|---|---|
| **LSTM** | **98.3%** | **98.3%** |
| Transformer | 97.9% | 98.3% |
| CNN-LSTM | 85.3% | 86.0% |

**Read these scores with care.** The notebooks split the rows at random. If one person gave several rows, the same person can be in both training and testing, which makes scores look higher than they are. The added noise is also small, about 1% of each feature's own spread.

![LSTM confusion matrix: 5 mistakes in 292 samples](docs/lstm-confusion-matrix.png)

## How it works

1. Load 1,458 samples with 204 EEG features each
2. Scale the features and drop those that barely change
3. Make a second copy with Gaussian noise added
4. Train on 80% of the samples and test on the other 20%

## Fair test

`evaluate.py` checks the same three designs, rebuilt in PyTorch, more strictly:

- Everyone's rows stay together, so models are tested only on people they have never seen
- Models train on clean data and are tested with rising noise, up to twice a feature's own spread
- Five folds, next to logistic regression and always guessing the bigger group

```bash
pip install numpy pandas torch pytest
python evaluate.py s_Normalizedfeatures.csv --person subject_id
```

If each person's rows are together in the file, use `--rows-per-person 12` with the right number instead. Run `pytest` for the tests, which use made-up data. **Results on the real data are not in yet.**

## Notebooks

- [LSTM](Models/LSTM_MODEL.ipynb)
- [CNN-LSTM](Models/CNN_LSTM_Model_RP.ipynb)
- [Transformer](Models/Transformer_Model_.ipynb)

The notebooks read `s_Normalizedfeatures.csv` from Google Drive, with an `MDD` column as the label. Install the libraries with `pip install -r Requirements.txt`.

Built with TensorFlow, Keras and scikit-learn. For research only, not for diagnosis.
