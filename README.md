# house-prices-pytorch

A neural network for the Kaggle competition [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques): predict the price of a house in Ames, Iowa from 79 features.

## How it works

- train and test are joined, missing values filled with 0, categorical columns turned into one-hot (`pd.get_dummies`) -> 310 features
- MLP 310 -> 256 -> 128 -> 64 -> 1 with BatchNorm and dropout
- loss is MSE between `log1p(prediction)` and `log1p(price)`. Kaggle scores this competition by RMSE of logarithms,
  so an error of $10k on a cheap house costs more than on an expensive one, like in the metric

## Files

| File | |
|---|---|
| `code_house_prices.py` | the code |
| `train.csv` | train data with prices |
| `test.csv` | test data, prices are hidden |
| `sample_submission.csv` | example of a submission |
| `data_description.txt` | what every column means |

## Usage

```
pip install torch pandas
python code_house_prices.py
```

`1` - train 100 epochs, `2` - predict prices for `test.csv` and save `submission.csv` for Kaggle.
