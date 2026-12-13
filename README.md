# Predicting Steam ratings from tags

How much can you learn about a game's rating from its tags alone? This was one of my earlier machine learning projects. I started with a neural network and a desktop interface. I later added a simpler comparison that anyone can run on the data in this repository.

## Reproduce the baseline

The [NumPy script](baseline.py) uses the two numeric arrays already in the repository. You can run it without TensorFlow, a spreadsheet reader or a GUI.

```sh
python -m pip install numpy
python baseline.py
python -m unittest discover -s tests -v
```

The feature matrix has **11,060 rows and 437 binary tag indicators**. For this comparison I grouped identical tag combinations before splitting the data. Otherwise two games with exactly the same model input could land on opposite sides of the split.

## Results

With seed 11, the script holds out 15% of the distinct tag combinations. This gives 1,663 test rows in the bundled dataset.

| Prediction | Mean absolute error | Within five points |
| --- | ---: | ---: |
| Training set mean | 12.49 | 21.6% |
| Ridge regression on tags | 10.75 | 28.5% |

Tags improve the average prediction, but most estimates still miss by more than five points. These numbers describe this split and the two baselines only. The neural network in the original experiment used a different split.

## Files

- [baseline.py](baseline.py) builds the grouped split, fits the model on the training rows and evaluates both predictions.
- [Tests](tests/test_baseline.py) check group separation, array alignment, missing values, duplicate columns and the five-point boundary.
- [prediction_code.ipynb](prediction_code.ipynb) opens with the NumPy comparison. The original neural network and desktop experiments follow in a separate section. Only those later cells need the optional packages in [requirements-research.txt](requirements-research.txt).
