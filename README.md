# Lagos house rent predictor

A Streamlit app that estimates the annual rent of a property in Lagos from its type, area and number of bedrooms.

Try it here: https://lagos-house-rent-predictor-byknxmaplsnsy4apvhrhyq.streamlit.app/

You pick a property type and an area. For homes you also pick the number of bedrooms. For offices, shops and commercial property you can add the floor area instead.

The app shows an estimate, a rough range, and the median rent of similar listings in the data with how many listings that median comes from.

| Home | Commercial |
|---|---|
| ![3-bedroom flat in Ikoyi](docs/screenshots/home_3bed_flat_ikoyi.png) | ![200 sqm office in Ikeja](docs/screenshots/commercial_office_ikeja_200sqm.png) |

## Data

The listings come from the Kaggle dataset [Investigating Housing Prices in Lagos, Nigeria](https://www.kaggle.com/datasets/thedevastator/investigating-housing-prices-in-lagos-nigeria). The file is `rent.csv`, with 9,853 rows. The date of the listings is unknown.

The file isn't in this repo. [data/README.md](data/README.md) explains where to get it and where to put it.

Cleaning (`src/clean.py`) takes the 9,853 rows down to 9,454. The main decisions:

- The property type comes from the site's own category label, the text before "for rent". Earlier versions searched the whole listing for keywords, so "1 bedroom mini flat Self Contain" became a mini flat and a house near Shoprite became a shop.
- The area is the site's own area field, the last words before "Lagos" in the address. That gives 36 areas instead of 16, and no catch-all "other". Ikorodu Road in Ilupeju now counts as Ilupeju, not Ikorodu.
- Prices per square metre, per square foot or per day are dropped. So are land listings.
- Prices under ₦50,000 a year are dropped. Most of them look like monthly or per-sqm prices, and the true annual rent can't be recovered.
- Prices with no unit are treated as annual. Their quartiles match the ones marked "/ year".
- Outliers are trimmed on log price within each area and property type, using IQR fences. This happens only on training data. Test data is scored untrimmed, so the results below include the messy listings too.

The final model is trained on 9,172 rows after the trim.

## Results

The model is a random forest in a scikit-learn pipeline, trained on log price. It uses property type, area, bedrooms and floor area where the listing gives one.

It's compared with a median lookup by area and type, and with the old approach from the notebook (one-hot columns and a default random forest on raw price). All three were scored on the same 20% holdout of 1,891 listings, untrimmed.

| Model | Segment | MdAPE % | MAE (₦) | R2 (log) |
|---|---|---|---|---|
| Random forest pipeline | all | 25.3 | 1,071,098 | 0.715 |
| Old approach | all | 26.4 | 1,131,412 | 0.692 |
| Median by area and type | all | 27.3 | 1,140,032 | 0.685 |
| Random forest pipeline | homes | 24.0 | 955,618 | 0.762 |
| Old approach | homes | 25.9 | 988,691 | 0.758 |
| Median by area and type | homes | 25.0 | 1,015,366 | 0.736 |
| Random forest pipeline | commercial | 53.3 | 2,515,422 | 0.290 |
| Old approach | commercial | 70.7 | 2,916,447 | 0.103 |
| Median by area and type | commercial | 60.0 | 2,699,250 | 0.230 |

MdAPE is the median absolute percentage error. A home estimate is typically about 24% off. Commercial means office space, shop and commercial property.

The range in the app is the estimate multiplied by fixed factors, worked out from the model's out-of-fold errors on the training split:

| Segment | Low | High | Holdout rents inside the range |
|---|---|---|---|
| Homes | 0.623 × estimate | 1.662 × estimate | 80.4% |
| Commercial | 0.252 × estimate | 3.968 × estimate | 82.9% |

The full tables, including 5-fold cross-validation and a LightGBM comparison, are in [reports/results.md](reports/results.md). `python src/train.py` writes that file, so the numbers above can be checked against it.

## Limits

The model beats a median lookup by only a few points. For homes, the typical error drops from 25.0% to 24.0%. Type, area and bedrooms don't say much beyond what the area and type medians already capture.

Commercial estimates are weak. The typical error is 53.3% on the holdout, and the range runs from a quarter of the estimate to four times it. The app shows a warning with every commercial estimate.

There's no size information for most homes. Only 34 of 8,801 home listings give a floor area, against 138 of 653 commercial ones.

The listing dates are unknown, so the estimates may not match current rents.

## A fix from the first PR

The original app built column names like `property_type_flat`, while the model had been trained on `Property_Type_flat`. The names never matched, so the app ignored property type and area and returned ₦1,201,657 for every 3-bedroom input.

## Project structure

```
lagos_app.py                        Streamlit app
src/clean.py                        cleaning rules, writes data/rent_clean.csv
src/train.py                        compares models, writes models/ and reports/
src/predict.py                      helpers the app uses
models/model.joblib                 saved model, group medians and range factors
reports/results.md                  full results tables (generated)
reports/results.csv                 the same numbers as CSV
tests/                              pytest tests
data/README.md                      how to get rent.csv
docs/screenshots/                   screenshots used above
Lagos House Rent Prediction.ipynb   original exploration notebook
requirements.txt                    what the app needs, pinned
requirements-dev.txt                adds LightGBM and pytest for training and tests
```

## Setup

Use Python 3.12. The model was trained on 3.12, and the pinned numpy has no wheels for 3.13.

```bash
git clone https://github.com/Shikamaru-n/lagos-house-rent-predictor.git
cd lagos-house-rent-predictor
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
```

To run the app, install `requirements.txt` only. The app reads everything from `models/model.joblib` and doesn't need the data.

```bash
pip install -r requirements.txt
streamlit run lagos_app.py
```

To retrain or run the tests, install the dev requirements and put `rent.csv` in `data/` first (see [data/README.md](data/README.md)).

```bash
pip install -r requirements-dev.txt
python src/train.py      # takes about two minutes; rewrites models/ and reports/
pytest -q
```

Without `data/rent.csv`, the three tests that read it are skipped and the rest still run.

## Author

Malachy Ugwu ([github.com/Shikamaru-n](https://github.com/Shikamaru-n))
