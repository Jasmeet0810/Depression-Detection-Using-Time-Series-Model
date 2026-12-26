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

![LSTM confusion matrix: 5 mistakes in 292 samples](docs/lstm-confusion-matrix.png)

## How it works

1. Load 1,458 samples with 204 EEG features each
2. Scale the features and drop those that barely change
3. Make a second copy with Gaussian noise added
4. Train on 80% of the samples and test on the other 20%

## Notebooks

- [LSTM](Models/LSTM_MODEL.ipynb)
- [CNN-LSTM](Models/CNN_LSTM_Model_RP.ipynb)
- [Transformer](Models/Transformer_Model_.ipynb)

The notebooks read `s_Normalizedfeatures.csv` from Google Drive, with an `MDD` column as the label. Install the libraries with `pip install -r Requirements.txt`.

Built with TensorFlow, Keras and scikit-learn. For research only, not for diagnosis.
