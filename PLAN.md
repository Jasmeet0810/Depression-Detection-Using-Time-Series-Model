# Plan for the first recording of ds003478

Written on 27 December 2026, before looking at any brain signal in these recordings. Only the event markers and lengths had been read. All earlier results used only the second recording.

1. **Brain area.** Beta share (13 to 30 Hz), eyes closed, average of C3, Cz and C4. Expected: higher in the depressed group. Adjusted for sex, age and file type. One test, two-sided.
2. **Does it last?** The same number for the same person, first recording against second, about an hour apart. Reported as a correlation.
3. **Model.** The average of two models: PCA + LDA on the 456 measures, and a small CNN on the raw signal. Trained on both recordings of the training people, tested on people not seen in training. Settings stay as they were. Main score: balanced accuracy over 3 repeats of 5 folds.
4. **Is it luck?** The model score is compared with the same model on shuffled labels.

Anything else that is tried is reported as extra, not as the main result.
