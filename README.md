# QRT Stock Return Prediction: predicting tomorrow's winners from 20 days of history

My solution to the [QRT Stock Return Prediction challenge](https://challengedata.ens.fr/challenges/23) (Challenge Data, ENS).

| | Accuracy (public leaderboard) |
|---|---|
| QRT benchmark (random forest) | 51.31 % |
| **This solution** | **52.30 %** |

- Short summary of the approach and results: [`qrt_summary.pdf`](qrt_summary.pdf) (12 slides)
- Full, runnable solution with explanations: [`solution.ipynb`](solution.ipynb)

**Contents:**
[1. What are we asked to predict?](#1-what-are-we-asked-to-predict-precisely) ·
[2. Validation](#2-validation-how-i-decided-what-works) ·
[3. The signal](#3-understanding-the-signal-first) ·
[4. Augmentation](#4-less-noise-shifted-window-augmentation) ·
[5. Stock profile](#5-new-information-a-long-run-profile-of-each-stock) ·
[6. Daily context](#6-new-information-the-market-of-the-day) ·
[7. Final model](#7-the-final-model) ·
[8. Results](#8-results) ·
[9. Reproduce](#9-how-to-reproduce)

---

## 1. What are we asked to predict, precisely?

Each row is one stock on one date. For this stock we know:

- `RET_1 ... RET_20`: its residual returns over the previous 20 days (`RET_1` = yesterday),
- `VOLUME_1 ... VOLUME_20`: its relative traded volumes over the same days,
- `SECTOR`, `INDUSTRY_GROUP`, `INDUSTRY`, `SUB_INDUSTRY`: where it sits in the industry classification,
- `STOCK` and `DATE`: anonymized identifiers.

The target `RET` says whether the stock's return on the predicted day is above the median return of all stocks that day. So on each date, about half of the targets are 1 and half are 0.

The metric is **accuracy**:

$$\text{accuracy} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}[\hat{y}_i = y_i]$$

Because each date is balanced 50/50, a random guess scores 50 %. A model at 52 % is right on 2 more stocks out of 100 than chance. This sounds small, but on thousands of stocks every day it is a real edge.

To follow the target's structure, my model outputs a probability for each stock, and on each date I predict 1 for the stocks above the median probability of that date.

**What the model sees at prediction time:** only the 20 past days of each row. Train and test dates are different (the split is made by date), and dates are at least 20 trading days apart, so two rows of the same stock never share a day.

## 2. Validation: how I decided what works

The difference between a good and a bad idea is often 0.1 point of accuracy, which is about the size of the noise. So most of the work was building a validation I can trust.

**K-fold by date.** I cut the training dates into 4 groups (folds). I train on 3 groups and measure accuracy on the 4th, then rotate, so every date is used once for validation. I split by **whole dates**, not by rows: stocks on the same day share the same market shock, so putting the same day in train and validation would make the score too optimistic. The official train/test split is also by date.

**Repeated 5 times.** Which dates land in which fold changes the score a lot. I reproduced a public solution: 52.13 % on its own split, 51.70 % on mine, for the exact same model. So I shuffle the dates 5 times (5 "splits" x 4 folds = 20 scores).

**A paired test, with rules fixed in advance.** Each new idea is compared to the current best model on the same folds. For each fold I compute the gain $d_k$, then

$$t = \frac{\bar{d}}{s_d / \sqrt{n}}$$

where $\bar{d}$ is the mean gain, $s_d$ its standard deviation and $n$ the number of folds. An idea is kept only if $t > 2$ on splits 0 to 2 (selection), and again on splits 3 and 4, which were never used to choose (confirmation).

**Leakage checks.** (1) No target is hidden in another row's history: I compared every pair of dates at every lag from 0 to 20 days, no match. For lags 0 to 19 I compare returns with returns: the same day seen twice would give a correlation near 1 on several neighbouring columns, while the highest found is 0.61 on a single column, with neighbours near 0. For lag 20 I compare `RET_20` with the other date's target: a real match gives about 0.6, the highest found is 0.29. (2) The extra training examples (section 4) never use the true target. (3) The stock profile (section 5) keeps 94 % of its gain when recomputed without the validation dates.

The leaderboard was only used to check, never to choose: the public score uses part of only 68 dates, so it moves by about ±0.2 point by chance.

## 3. Understanding the signal first

Before adding features, I looked at how the target depends on the inputs (figures in [`figures/`](figures)).

- **Short-term reversal.** Stocks that did well yesterday tend to do worse today, and the reverse. This is a classic effect (Jegadeesh, 1990; Lehmann, 1990).

  <img src="figures/J1_deciles_RET_1.png" width="520">

- **Volume changes the reversal.** A move on low volume tends to revert; a move on high volume tends to hold, because it more likely carries information (Llorente, Michaely, Saar and Wang, 2002).

  <img src="figures/J2_RET1_x_VOLUME1.png" width="520">

- **Group part vs own part.** A stock's return is partly its sector's move and partly its own. Splitting the two helps the model see which part reverts.

## 4. Less noise: shifted-window augmentation

The rule "5 days of history -> above the median the next day?" also holds one day earlier, and that answer is already known: it is `RET_1`.

| | Features | Target |
|---|---|---|
| Real row | `RET_1..5` | `RET` |
| Shift s = 1 | `RET_2..6` | 1[`RET_1` > median of the day] |
| Shift s = 10 | `RET_11..15` | 1[`RET_10` > median of the day] |

With 10 shifts, the training set is 11 times larger (4.6 M rows). Pseudo-rows get weight 0.5, and the 0.6 % without a label are dropped. Gain: +0.24 to +0.33 point in CV, **+0.36 point public**. The effect grows with the number of shifts (1 hurts, 5 helps, 10 helps more, 15 plateaus).

## 5. New information: a long-run profile of each stock

One row sees 20 days, but a stock appears in about 108 rows, so its behaviour can be estimated on about 2,000 returns. For each stock I compute 4 statistics from returns and volumes only (never the target): share of positive days, volatility, mean volume, lag-1 autocorrelation. Gain: +0.47 point in CV (19 of 20 folds, $t = 6.5$), **+0.50 point public**.

**Limitation.** The profile uses the whole period, including days after the predicted one. The challenge allows it, but in production this is look-ahead: the profile would be computed on past data only, and the gain would likely be smaller.

## 6. New information: the market of the day

A tree sees one row at a time, so it cannot know what the whole market did that day. But the same `RET_1 = -2 %` means a big stock-specific move on a calm day, and almost nothing on a day when all stocks moved a lot. So for each date I add 3 features computed over all its stocks: the dispersion (std) of `RET_1`, the mean of `RET_1` and the mean of `VOLUME_1`. They are constant within a date, so they have no signal on their own: they only help through interactions with the stock's own returns.

Unlike the stock profile, this uses only the previous day's data of the same date, so it has **no look-ahead** and would work as is in production.

Gain: +0.14 point in CV, positive on all 5 splits, **+0.10 point public**. To be fully transparent: it passed selection (splits 0 to 2, $t = 2.08$), and on the 2 unseen splits the gain had the same size (+0.14 point) but $t = 1.62$, below my threshold of 2, with only 8 folds. I kept it because over all 20 folds $t = 2.71$ (14 won) and the public score moved in the same direction. It is the weakest decision of the project.

## 7. The final model

**21 features, each with a reason:**

| Feature | Why it is there |
|---|---|
| Returns of the last 5 days | short-term reversal |
| Volumes of the last 5 days | volume changes how much a move reverts |
| Mean return of the sector and of the industry group, same day | split a move into group part and own part |
| Cumulative returns over 5 and 10 days | reversal over several days (useful only with augmentation) |
| Share of positive days (long run) | some stocks persistently beat the median |
| Volatility (long run) | volatile stocks do worse (low-volatility anomaly, Ang et al., 2006) |
| Mean volume, autocorrelation (long run) | liquidity and the stock's own reversal habit |
| Dispersion, mean return and mean volume of all stocks, same day | tells the model what the market did that day |

**Missing values:** raw returns and volumes set to 0; cumulative returns left missing (LightGBM handles them); stocks seen fewer than 10 times get no profile (0); one train date has no `RET_1` at all, so its daily context is left missing.

**Model:** LightGBM, averaged over 5 seeds.

| Parameter | Value | Why |
|---|---|---|
| `n_estimators` | 300 | enough trees at this learning rate |
| `learning_rate` | 0.03 | small steps, less overfitting |
| `num_leaves` | 15 | shallow trees: the signal is weak |
| `min_child_samples` | 500 | each leaf must see many rows, so noise is averaged out |
| `subsample`, `colsample_bytree` | 0.8, 0.8 | randomness between trees |

I also tried random forests, other boosting libraries and hyperparameter search (Optuna). None beat these simple settings in a significant way: with a weak signal, the data matters more than the model.

**Which features matter?** I shuffled one block of features at a time on the validation folds and measured the loss in accuracy (split 0, mean over 4 folds). I shuffle whole blocks because correlated features share their importance, and I do not use LightGBM's built-in importance because it is measured on the training data.

| Block shuffled | Accuracy drop (pt) |
|---|---|
| Long-run profile | 1.26 |
| Last 5 returns | 0.91 |
| Daily market context | 0.68 |
| Sector and group means | 0.62 |
| Last 5 volumes | 0.39 |
| Cumulative returns | 0.19 |

<img src="figures/permutation_importance.png" width="520">

Every block lowers accuracy on all 4 folds. The daily context ranks third although it adds only 0.1 point: once the model relies on it, a shuffled block gives it another day's market. More generally, these drops are larger than the gains in section 8: a shuffled block gives the model wrong information, which hurts more than not having the block at all.

## 8. Results

| Version | CV | Public |
|---|---|---|
| QRT benchmark (random forest) | 51.42 % | 51.31 % |
| + industry-group mean, LightGBM | 51.62 % | 51.29 % |
| + augmentation | 51.84 % | 51.65 % |
| + cumulative returns, 5 seeds | 51.95 % | 51.70 % |
| + long-run stock profile | 52.42 % | 52.20 % |
| **+ daily market context** | **52.55 %** | **52.30 %** |

Large CV gains transferred to the leaderboard; small ones (0.1 point or less) were invisible. About 35 ideas were rejected, including one combination that gained +0.17 point in CV and lost 0.20 point on the leaderboard: each part had been slightly lucky on the same folds.

## 9. How to reproduce

1. Download `x_train.csv`, `y_train.csv` and `x_test.csv` from the [challenge page](https://challengedata.ens.fr/challenges/23) (free account needed) and put them next to the notebook. The data is not included in this repository.
2. Install the packages: `pip install -r requirements.txt`.
3. Run `solution.ipynb` from top to bottom. It writes `submission_final.csv`.
   - With `FULL_CV = False` (default), it runs the cross-validation on one split only, then trains the final model (about 43 minutes on a laptop).
   - With `FULL_CV = True`, it runs the cross-validation on all 5 splits (several hours).

## Repository

```
README.md           this file
requirements.txt    exact package versions
qrt_summary.pdf     12-slide summary
solution.ipynb      clean, runnable solution
figures/            figures made by the notebook and used in the slides
```

My full exploration log (every experiment, including the failed ones) is available on request.

## References

- Jegadeesh, N. (1990). Evidence of predictable behavior of security returns. *Journal of Finance*.
- Lehmann, B. (1990). Fads, martingales, and market efficiency. *Quarterly Journal of Economics*.
- Llorente, G., Michaely, R., Saar, G., Wang, J. (2002). Dynamic volume-return relation of individual stocks. *Review of Financial Studies*.
- Ang, A., Hodrick, R., Xing, Y., Zhang, X. (2006). The cross-section of volatility and expected returns. *Journal of Finance*.
