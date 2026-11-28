# market-data-service

Streams live BTC/USDT trades from Binance, turns them into features (VWAP
distance, buy/sell imbalance, trading volume rate), and tests whether a small
neural network can predict short-term price direction better than simple
baselines.

> **Status:** the data pipeline, labelling, and a first evaluation are done.
> Both a logistic regression and a small neural network score a few points
> above a coin flip, a small effect that needs more data to confirm
> (see [Results](#results)).

## How it works

1. Connects to Binance's public trade stream (no API key needed).
2. Keeps a sliding window of the 1,000 most recent trades.
3. Computes features over that window and writes a row to `data/features.csv`
   about once per second. Reconnects automatically if the connection drops.
4. Labels each row: is the price higher or lower 10 seconds later?
5. Splits the data in time order, then compares baselines with a small neural
   network.

### Features

| Column | Meaning |
| --- | --- |
| `time_ms` | Time of the latest trade (Unix milliseconds) |
| `last_price` | Price of the latest trade |
| `vwap` | Volume-weighted average price over the window |
| `price_vs_vwap` | How far the latest price is above/below VWAP, as a fraction |
| `imbalance` | `(buy volume - sell volume) / total volume`, from -1 (all selling) to +1 (all buying) |
| `volume_rate` | BTC traded per second across the window |

Buy and sell volume use Binance's own flag for which side started each trade,
not a guess from price movement.

## Setup

Requires Python and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/rohans-git1107/market-data-service.git
cd market-data-service
uv sync
```

## Usage

Run these from the project's top folder.

Start logging features (stop with Ctrl+C):

```bash
uv run python -m market_data_service.stream
```

Label a copy of the data, then train and compare models:

```bash
cp data/features.csv data/snapshot.csv
uv run python -m market_data_service.label_data data/snapshot.csv data/labelled.csv
uv run python -m market_data_service.train data/snapshot.csv
```

Run the tests:

```bash
uv run python -m pytest
```

The `data/` folder is not tracked by git, so run the logger to generate your
own data.

## Method

- **Label:** 1 if the price is higher 10 seconds later, 0 if lower. Rows in the
  first 5 minutes after each logger start, rows with no price 10 seconds ahead
  (e.g. across a gap), and ties are dropped. Labels never look across a gap.
- **Split:** in time order, not randomly. The earliest 60% of rows train the
  models, the next 20% validate, and the latest 20% test, with a 5-minute
  buffer between the parts. This matters because neighbouring rows share most
  of their 1,000-trade window, so a random split would leak the test period
  into training. The cut is by row count rather than elapsed time, because the
  logger was off for long stretches and a time-based cut can land entirely
  inside a gap.
- **Models:** always predict the more common training label; logistic
  regression; a small PyTorch network (two hidden layers of 32 units). Inputs
  are standardised using training data only, and `volume_rate` is log-scaled.
  The network keeps the epoch with the best validation loss.

## Results

78,859 rows logged in 9 unbroken stretches (roughly one to two days of logging,
with gaps between stretches), 70,540 usable after labelling (35,337 up, 35,203
down; always guessing the majority class scores 0.501). Accuracy at predicting
price direction 10 seconds ahead, with 42,324 training, 14,014 validation and
13,922 test rows:

| Model | Validation | Test |
| --- | --- | --- |
| Majority class | 0.485 | 0.507 |
| Logistic regression | 0.540 | 0.549 |
| Neural network | 0.541 | 0.542 |

**Interpretation:** both models score about 0.54 to 0.55 on validation and
test, a few points above a coin flip (0.500). The neural network performs the
same as logistic regression, and its validation loss starts rising after about
five epochs, so it overfits; whatever signal exists appears to be simple. This
should be treated as preliminary: neighbouring rows overlap heavily, so the
effective sample size is much smaller than the row count; the data covers only
a short period in one market regime; and the results ignore fees and spread,
so they do not imply a profitable strategy.

## Project layout

```
src/market_data_service/
    features.py     # feature calculation (pure functions, unit tested)
    stream.py       # Binance websocket client and CSV logging
    label_data.py   # labels rows with future price direction
    train.py        # time-ordered split, baselines and neural network
tests/
    test_stream.py
    test_label_data.py
    test_train_split.py
```

## Notes and limitations

- The first few minutes after each start are a warm-up period: the window
  holds few trades, so features are unreliable. These rows are dropped when
  labelling. A reconnect also starts a fresh window.
- Rows are logged when a trade arrives after the interval has passed, so
  spacing is roughly 1 to 3 seconds, not exactly 1.
- Short-horizon crypto price prediction is very noisy. The aim of this project
  is a clean pipeline and honest evaluation, not a profitable strategy.

## Roadmap

- [x] Live trade stream with sliding window
- [x] Feature calculation with unit tests
- [x] CSV logging with automatic reconnect
- [x] Label rows (price up or down after 10 seconds)
- [x] Baselines: majority class and logistic regression
- [x] Small PyTorch neural network with a time-ordered train/validation/test split
- [ ] Add an uncertainty estimate (e.g. bootstrap over blocks of time)
- [ ] Collect several more days of data and re-evaluate once
- [ ] Add features over shorter windows (last 20 to 50 trades, last 10 seconds)