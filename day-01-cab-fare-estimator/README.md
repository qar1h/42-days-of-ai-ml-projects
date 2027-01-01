# Day 1: Cab Fare Estimator

> Predicts a taxi fare with linear regression built from scratch.

**Stage:** Core machine learning  
**Status:** Done

## About

How much should this ride cost? This project predicts the meter fare of a New York yellow cab from the distance, the day, the hour and the number of passengers. The learning step is written in plain NumPy, so every part of how a model improves is visible: make a guess, measure the error, adjust, repeat.

On 515,050 trips it had never seen, the model was off by **$2.84** on average. Always guessing the average fare was off by $8.72.

## Try it

The trained model is included, so you can estimate a fare straight away. There is no data to download first.

**1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/)**, the tool that sets up Python and the packages. On Windows, run this in PowerShell, then close and reopen PowerShell:

```powershell
winget install --id=astral-sh.uv -e
```

**2. Get the project.** This step needs [Git](https://git-scm.com/downloads). If you don't have it, run `winget install --id Git.Git -e`, then close and reopen PowerShell.

```powershell
git clone https://github.com/qar1h/42-days-of-ai-ml-projects.git
cd 42-days-of-ai-ml-projects/day-01-cab-fare-estimator
```

**3. Estimate a fare:**

```powershell
uv run estimate.py --distance 3 --day friday --hour 18 --passengers 2
```

```text
Estimated meter fare: $19.39
Trip: 3 miles, Friday, 18:00, 2 passengers
On trips it had not seen, the model was off by $2.84 on average.
Meter fare only: tips, tolls, taxes and surcharges are not included.
Standard city rate only: not for airport flat fares.
```

The first run takes longer, because uv installs what the project needs into a private `.venv` folder.

| Option | What you can type |
| :- | :- |
| `--distance` | Miles, from 0.1 to 30 |
| `--day` | A day of the week, such as `friday` or `fri` |
| `--hour` | Hour of pickup, a whole number from 0 to 23 |
| `--passengers` | A whole number from 1 to 6 |

## Train it yourself

You only need this to see the learning happen. Run both commands in the same folder:

```powershell
uv run download.py
uv run train.py
```

`download.py` gets one month of real trips, about 65 MB. `train.py` cleans the data, trains the model, prints the results, and saves the model and the charts. It took about 15 seconds on the laptop this was built on. After that, `estimate.py` uses your own model.

On another computer, the last decimal places of the model may come out slightly different. Git may then show `model/fare_model.json` or the charts as changed, even though the fares are practically the same.

To run the tests:

```powershell
uv run pytest
```

## Results

Each method was scored on the same 515,050 trips, which were kept aside and never used for learning.

| Method | Average miss |
| :- | -: |
| Always guess the average fare | $8.72 |
| Our training, distance only | $2.99 |
| **Our training, all inputs** | **$2.84** |
| NumPy's exact solution, all inputs | $2.84 |

- **Distance does most of the work.** The hour, the weekend and the passengers together save only about 15 cents more per trip.
- **Our training matches the exact answer.** Linear regression can also be solved directly, so we used NumPy's exact solution as a check. The two average misses are 0.05% apart.

### The error falls as the model learns

![Line chart: the mean squared error falls quickly from 448, then levels off at 16.3 after 35 steps](charts/training_error.png)

The model starts by guessing $0 for every trip. Most of the improvement comes in the first 10 steps. Training stops after 35, when another step barely helps.

### The learning rate decides the size of each step

![Line chart of four learning rates: 0.01 is slow, 0.1 and 0.3 settle at a low error, and 0.9 grows off the chart](charts/learning_rates.png)

With 0.01, the model is still far off after 25 steps. With 0.9, each step overshoots, and after a short fall the error grows out of control. This project uses 0.1. On this data 0.3 is faster and ends in the same place.

### Predicted and real fares

![Scatter chart of 5,000 trips: most dots lie close to the perfect guess line, and they spread out as fares rise](charts/predicted_vs_real.png)

Each dot is one trip. A perfect guess would land on the dashed line.

## How it works

1. **Clean.** Of 3,837,248 trips, 2,575,247 are kept. The rest have missing, impossible or extreme values, or don't use the standard city rate. `train.py` prints how many were dropped for each reason.
2. **Split.** 80% of the kept trips are for learning. The other 20% are kept aside for the score.
3. **Prepare.** Each trip becomes five numbers: miles, passengers, two for the hour, and one for the weekend. The hour is placed on a 24-hour clock face, so that 23:00 and 00:00 are neighbours. All five are then scaled to a similar size.
4. **Learn.** The model guesses every fare, measures the error, works out which way to adjust each weight, adjusts, and repeats. This is gradient descent.
5. **Estimate.** The fare is a starting amount plus each input times its weight.

This is what the model learned:

| Part of the fare | Amount |
| :- | -: |
| Starting amount | $5.87 |
| Each mile | $3.97 |
| Each passenger | $0.33 |
| Weekend | $0.79 less |
| Hour | from $1.85 less (around 02:00) to $1.85 more (around 14:00) |

These are patterns in the data, not causes. For example, an extra passenger doesn't make the meter run faster. Trips with more passengers just cost slightly more on average.

To read the code, start with [`learning.py`](learning.py). It holds the whole learning step and knows nothing about cabs.

| File | Its job |
| :- | :- |
| [`download.py`](download.py) | Downloads the trips |
| [`train.py`](train.py) | Runs the training and prints the results |
| [`estimate.py`](estimate.py) | Estimates one fare |
| [`trips.py`](trips.py) | Cleans and splits the trips |
| [`learning.py`](learning.py) | Learns: guess, measure, adjust, repeat |
| [`fare_model.py`](fare_model.py) | Prepares the inputs, predicts, and saves the model |
| [`charts.py`](charts.py) | Draws the charts |

## Limits

- **Meter fare only.** Tips, tolls, taxes and surcharges are not included.
- **Standard city rate only.** Airport flat fares and other special rates were left out.
- **June 2026 only.** The model knows nothing about other seasons or later fare changes.
- **Less accurate on long trips.** On the 1,344 kept-aside trips of 20 to 30 miles, the saved model was off by $9.22 on average, and its guesses were $7.59 too high on average. One straight line can't fit both short and long trips well. This was measured separately, so `train.py` doesn't print it.
- **It can't see traffic.** A slow ride costs more, but nobody knows the traffic before the ride, so it isn't an input.

## Concepts covered

- Linear regression
- Loss
- Gradient descent
- Learning rate

## Tools

Python, NumPy, pandas, PyArrow, Matplotlib, pytest, uv, Git

## Data

[Public New York City taxi trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), yellow cabs, June 2026. The data file is not stored in this repository. `download.py` gets it.

---

[Back to all projects](../README.md)
