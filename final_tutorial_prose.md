# Are Polymarket Prices Probabilities? Calibration and Outcome Prediction from 350,000 Trades

Parth Mhaske, Arjun Mehan, Ishan Raghavendra, Yashwant Ponnaganti, Nimeesh Sharma, Kavya Mukkamala

Repo: https://github.com/parthm667/cmsc320-project

### Contributions

- **A: Project idea.** Ishan chose to test whether Polymarket trade prices behave like real probabilities, and whether anything else about a trade predicts the outcome better than the price does.
- **B: Dataset curation and preprocessing.** Yash wrote the HTTP range-request sampler that pulls 361,666 trades and 400,000 markets out of the 107GB HuggingFace dataset, parsed the outcome prices, and joined trades to their markets.
- **C: Data exploration and summary statistics.** Parth ran the Shapiro-Wilk, chi-square, and Mann-Whitney tests on market volume, trade prices, and trade sizes, and looked at when trades happen relative to the market's end date.
- **D: ML algorithm design/development.** Arjun framed the problem as binary classification of market resolution, picked the trade price as the baseline, engineered the six features, and set up a split by market so trades from one market never appear in both train and test.
- **E: ML algorithm training and test data analysis.** Nimeesh trained logistic regression and two gradient boosting models, compared them on Brier score, log loss, and AUC, and diagnosed the overfitting in the default gradient boosting model.
- **F: Visualization, result analysis, conclusion.** Kavya made the calibration curve with market-level bootstrap intervals, the model comparison plot, the calibration-by-time plot, and the permutation importance plot, and wrote up what they mean.
- **G: Final tutorial report creation.** Parth organized the notebook into the final tutorial format and exported it to HTML for GitHub Pages.
- **H: Additional.** Parth ran the AI reflection prompts in Section 7 and evaluated the advice against our data.

---

## 2. Introduction

Polymarket is a prediction market which allows users to buy and sell shares based on the outcome of real events. These events include everything from elections to the weather tommorow. Each market is comprised of YES and NO shares. A YES share pays out 1 dollar if the event occurs and 0 if it does not, while a NO share does the reverse. Each share is therefore valued at a price between 0 and 1 dollar, and the value of the share is often used as a probability of whether or not an event occurs. These probabilities are cited by mainstream news outlets and traders use them as odds.


That interpretation of the value only works if the prices are set at fair values. This would mean that for events that have a YES share priced at 30 cents, it should resolve to YES about 30% of the time. We wanted to figure out if this is actually the case. However, a price being calibrated on average does not necesarily mean it uses all of the information available. If another feature can predict an outcome of a trade better than just the price, such as how big the trade was, whether it was a buy or sell, or how close it was to the market being resolved, then the price is leaving information that someone can use to trade better.

This tutorial tries to answer three questions:

1. When a trade happens at a certain price *p*, does the market resolve as YES about *p* percent of the time?
2. Can a machine learning model that looks at the price plus other features predict how a market resolves better than just the price alone?
3. When are prices the least calibrated, and at which prices?

Answering these questions is important because if the prices are accurate and difficult to beat, they can be trusted as accurate probabilities. Otherwise, the gap can show where the users are wrong.

---

## 3. Data Curation

### 3(a). Source and import

The data is sourced from the [SII-WANGZJ/Polymarket_data](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data) dataset on HuggingFace.

This dataset reconstructs every Polymarket trade using the on-chain order-filled events from the Polygon blockchain. The full dataset is 107 GB and is split into five parquet files. Since this was too large to download and store in memory, we used `fsspec` and `pyarrow` to access the remote parquet files through HTTP range requests, which allowed us to read individual row groups without having to download the entire file. ([This pyarrow guide](https://arrow.apache.org/docs/python/parquet.html) explains row groups.)

We used two of the five files:

- **`quant.parquet`** - contains one row per trade. The data is already cleaned and normalized so that every price represents the price of the YES token. Since the file is sorted by block number, we selected 25 row groups that were evenly spread throughout the file. Then, we randomly sampled up to 15,000 rows from each group. Some row groups had fewer than 15,000 rows, so we kept all the rows from those groups. This gave us a total of 361,666 trades covering the full trading history from 2022 to 2026.
- **`markets.parquet`** - contains one row per market and has a total of 4,049,900 rows. We only pulled the 11 columns that we needed for our analysis and randomly sampled 400,000 markets. We also made sure that every market associated with a trade in our sample was included so that we could properly join the two tables.

The fetch code is in `data/processed/fetch_sample.py` and writes `markets_sample.parquet` and `trades_sample.parquet`, which the notebook loads below.

---

### 3(b). Parse

Some of the columns need to be converted into a more usable format before we can use them in our analysis:

- `outcome_prices` is originally stored as a string like "['0', '1']". We convert this string into two float values. For a closed market, the first value represents the final price of the YES token. If the value is close to 1, it means YES won. If the value is close to 0, it means NO won.
- `created_at` and `end_date` are used to calculate how long each market lasted in days. We store this in a new column called `duration_days` for the length of the market in days.
- `timestamp` is originally stored as a Unix integer, which we convert it into a datetime format so that it is cleaner to work with.

---

### 3(c). Organize

We join each trade with its corresponding market using the `market_id` and `id` columns. Every trade successfully matches a market, which confirms that the sampling process included all the markets referenced in the sampled trades.

---

### 3(d). Build the modeling table

To test whether prices are well calibrated, we need to know the actual outcome for every trade in the dataset. We only keep trades from markets that are closed and have a clear outcome. This means the final YES price is either at least 0.95, indicating that YES won, or at most 0.05, indicating that NO won. This removes any open markets as well as the small number of closed markets that settled near 0.5. On Polymarket, this usually means that the market was either cancelled or settled with an equal split between YES and NO. We also remove trades with a price of exactly 0 or 1, or a trade size of \$0, since these can't actually represent bets on an uncertain outcome.

Then, we create the features the models will use:

| feature | what it measures |
|---|---|
| `logit_price` | the trade price on the log-odds scale, so a logistic model can use it directly |
| `log_usd` | log10 of the trade size in dollars |
| `log_volume` | log10 of the market's total lifetime volume (the EDA below shows volume needs a log) |
| `log_hours_to_end` | signed log10 of the hours between the trade and the market's end date (negative means the trade happened after the end date) |
| `is_buy` | 1 if the taker bought YES, 0 if they sold |
| `log_duration` | log10 of the market's total length in days |

One limitation of using `log_volume` is that it represents the final total volume of the market, which would not have been known at the time of the trade. This introduces some data leakage because the models have access to information from the future. We decided to keep this feature because the question of this analysis is to see whether the models can outperform the trade price itself, and a leaked feature can only make the models look better, not worse.

---

## 4. Exploratory Data Analysis

Before building the models, we reran the three hypothesis tests from Checkpoint 2 and looked at when trades were happening. Timing turned out to be important for understanding how reliable the prices are.
One thing to keep in mind is that all three tests treat each trade as an independent observation. In reality, trades from the same market aren't fully independent (see 4(d)). This means the p-values are likely smaller than they should be. The differences are large enough that we would still expect them to show up in a market-level test, but the exact p-values should be taken with a grain of salt.

---

A few things stood out in the summary. 41.2% of the sampled markets had no trading volume at all, and 94.1% were already closed. The only missing values came from markets that were still open and hadn't resolved yet, along with 56 markets where the outcome_prices data couldn't be parsed.
Trading volume was also extremely uneven. The average was `$91,812`, but the median was just `$38`. The largest market had `$1.53` billion in volume, which shows just how much a small number of markets can affect the overall average.

---

### 4(a). Is market volume normally distributed? (Shapiro-Wilk test)

- H0: market volume is drawn from a normal distribution.
- H1: market volume is not normally distributed.

---

Both normality tests reject the idea that volume follows a normal distribution (p < 0.001). Raw volume is heavily skewed, with a skewness of 216.7. The top 1% of traded markets account for around 81% of all trading volume. This explains why the histogram on the left is so concentrated near zero, with a long tail that's barely visible.
After taking the log of volume, the distribution looks much more balanced. The skewness drops to 0.17, and the histogram becomes much closer to symmetric. Shapiro-Wilk still rejects normality, but with 5,000 observations, even small differences can produce a significant result. This is why we decided to use log_volume in the models instead of raw volume.

---

### 4(b). Do trade prices cluster near 0 and 1? (Chi-square goodness-of-fit test)

- H0: trade prices are uniformly distributed across [0, 1].
- H1: trade prices are not uniformly distributed.

---

Trade prices are clearly not evenly distributed across the price range (p < 0.001). About 31.3% of trades fall within the outer 20% of the price range, with more activity at the lower end. Specifically, 21.0% of trades are below $0.10, compared to 9.8% at $0.90 or above. The remaining 0.5% are exactly $0.10, which the histogram places in the second bin.
This suggests that traders are making a lot of bets on outcomes that are considered unlikely. From a calibration perspective, this is useful because there are plenty of observations in the lower price ranges, making it easier to identify whether these longshot predictions are systematically mispriced.

---

### 4(c). Are trades larger when prices are more extreme? (Mann-Whitney U test)

- H0: extreme-price trades and middle-price trades come from the same distribution of trade size.
- H1: they come from different distributions.

Trade sizes are heavily skewed, so we used a [Mann-Whitney U test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html) instead of a t-test. This test compares the ranks of the observations rather than relying on the data being normally distributed.

---

The results show a statistically significant difference (p < 0.001), but the direction was the opposite of what we expected. The median trade at an extreme price was just $1.00, compared to $3.25 for trades closer to the middle of the price range.
In other words, trades at extreme prices tend to be smaller, rather than larger bets made with more confidence. Around two-thirds of these extreme-price trades are longshots priced at $0.10 or below. Since trade size varies so much depending on price, we included log_usd in the models to see whether it provides any additional information beyond the price itself.

---

### 4(d). When do trades happen relative to the market's end date?

The tests above focus on the trades themselves, but they don't account for when those trades happen. A price recorded a month before a market closes may mean something very different from one recorded just minutes before the outcome is decided. To get a better sense of this, we looked at how many trades happen at different points before the market's listed end date, as well as how trades are distributed across markets.

---

The timing results show that 61.7% of trades in the modeling table happen within the last hour before the listed end date. Another 8.2% happen after that date. One possible explanation is that many sports markets use the game's start time as their listed end date, meaning some of these trades could be happening during live games. However, the data doesn't confirm this, so it's only a possibility.
Trades are also very unevenly distributed across markets. The median market has only 2 trades in our sample, while the busiest 1% of markets account for 17.1% of all trades.
This has an important impact on how we evaluate the models. Since every trade within a market shares the same final outcome, splitting individual trades randomly between the training and test sets could allow the model to effectively memorize markets it has already seen. To avoid this, we split the data by market in the next section, so that markets in the test set are completely separate from those used for training.

---

## 5. Primary Analysis: Can Anything Beat the Price?

### 5(a). Choosing the technique

The outcome we want to predict is whether a market resolved YES (1) or NO (0). Obviously, this is a binary classification problem. Therefore, we compare models using these following metrics:

- Brier score: the mean squared difference between the predicted probability and the 0/1 outcome
- Log loss: punishes confident wrong predictions much more heavily than Brier score
- ROC AUC: how well the predictions rank YES markets above NO markets, ignoring calibration

If the price is an efficient forecast, nothing should beat it. With all of  this information in hand, we trained three models on the six features we had:

1. Logistic regression. Since `logit_price` is the log-odds of the price, a logistic model with a coefficient of 1 on `logit_price` and 0 on everything else is exactly the price baseline.
2. Gradient boosting (default settings). [`HistGradientBoostingClassifier`](https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting) can find nonlinear effects and interactions (for example, size mattering only near the end date) that logistic regression cannot.
3. Gradient boosting (regularized). The same model with shallower trees and a large minimum leaf size

### 5(b). Train/test split by market

We used [`GroupShuffleSplit`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html) with `market_id` as the group, and put 75% of markets in training and 25% in testing for our training/testing split.

---

### 5(c). Baseline and logistic regression

---

The coefficient on `logit_price` is 0.96, so it is very close to producing the exact price. Since the value being so high, the model pulls extreme prices a little toward the middle. The features are on different scales, so the other coefficients are only roughly comparable, and all the other coefficients are small. `log_hours_to_end` is negative (-0.17), which means that, for the same price, trades made long before the end date are slightly less likely to resolve YES. Trade size, trade side, and market volume are all close to zero, so once the price is known, they barely moev.

---

### 5(d). Gradient boosting

---

The default gradient boosting model has the best training scores by far  Brier 0.117, AUC 0.920), but it is the worst model on the test set ( Brier 0.160,  AUC 0.844). As we learned during class, this is a class case of the model overfitting. We believe that the likely cause of this is the market structure (as seen in Section 4d). The busiest markets have hundreds of trades with the same outcome, so the trees can carve out a leaf for one market's combination of volume and duration and overfit to it.

The regularized model forces every leaf to contain at least 500 trades. The median market has 2 trades, so almost no market can fill a leaf on its own. Its train/test gap shrinks from 0.043 to 0.006 in Brier score, and its test Brier improves to 0.153. However, it still does not beat the price itself.

Out of all four, logistic regression has the best test scores (Brier 0.1516, log loss 0.4529, AUC 0.8596), but it is only 0.0002 Brier better than the price on its own (0.1518). So the answer to question 2 is most likely no: for the features and models we tried, nothing carried meaningful extra information about how the market resolves once the price was known.

---

## 6. Visualization

### 6(a). Calibration curve


We divided calibration by trades and split it into 10 price bins. We then compared the bin’s average to its actual success.

We also created 95% confidence intervals using 500 market-level bootstrap resamples.

Link: https://www.stat.cmu.edu/~cshalizi/402/lectures/08-bootstrap/lecture-08.pdf

---

Fig. 4 shows that all ten price bins closely follow the diagonal, with calibration gaps below one percentage point.

---

### 6(b). Model comparison

Fig. 5 puts the results from Section 5 side by side, with training and test scores next to each other so the overfitting is visible.

---


Fig. 5 shows that logistic regression and regularized gradient boosting match the price-only baseline, while default gradient boosting performs worse and exhibits overfitting (Section 5(d)).


---

### 6(c). Where is the price least calibrated?

We measured calibration across time buckets using expected calibration error (ECE), the trade-weighted absolute gap between price and YES rate.

---

Fig. 6 shows the lowest ECE in the final hour (0.003) and the highest after the end date (0.033). However, overlapping confidence intervals and sample-size effects prevent a definitive ranking. The prices are really well and are most accurate in the last hour.

---

### 6(d). Which features did the gradient boosting model use?

---

Fig. 7 shows that price dominates feature importance, volume contributes little, and trade size and side are negligible. The model still underperforms the price-only baseline.

---

## 7. AI Reflections

### 7(a). Prompts and responses

**Tool used:** Claude (Opus 5.5), through Claude Code. I gave it a full draft of Sections 1 through 6 and asked prompts i, iii, and v.

---

#### Prompt i

> Here is how I cleaned/transformed this data: I sampled 25 evenly spaced row groups from the 1.27B-trade quant.parquet file and took 15,000 random rows from each (361,666 trades), and sampled 400,000 of 4.05M markets while forcing every market referenced by a sampled trade to be included. I parsed outcome_prices into the final YES price, kept only closed markets whose final YES price was >= 0.95 or <= 0.05, dropped trades with price exactly 0 or 1 or size $0, clipped prices to [0.001, 0.999] before taking the log-odds, log10-transformed trade size, market volume, market duration, and hours to end date (signed), and clipped negative durations to 0. Could any of these steps introduce bias or remove information I need to answer my question?

**Response:**

A few of these could matter, and one probably matters more than the others.

1. **Row-group sampling over-weights busy periods and busy markets.** Taking a fixed 15,000 rows from each of 25 row groups means you get an even sample across *block ranges*, not across time or across markets. Row groups during high-activity periods (e.g. the 2024 US election) cover a much shorter stretch of calendar time, so each hour of that period is less represented than each hour of a slow period, but every trade inside a busy market is equally likely to be picked. The net effect is that your sample is a trade-weighted sample, and big markets dominate it. That's fine if your question is "are *trades* calibrated," but it is not the same as "are *markets* calibrated." It'd be worth also reporting calibration with each market weighted equally (e.g. weight each trade by 1 / trades in its market) and seeing if the curve changes.

2. **The 0.95 / 0.05 resolution filter is mostly safe, but check what you dropped.** Markets that settled near 0.5 are usually voided or ambiguous, so excluding them is reasonable. But the filter also silently drops anything that closed at, say, 0.9 because it stopped trading before formal resolution. Count how many trades fell between 0.05 and 0.95 and look at a few examples. If it's a tiny share, note it and move on.

3. **Selection on the outcome being known.** Keeping only closed, resolved markets is necessary for labels, but closed markets aren't a random subset of all markets. Long-dated markets that are still open (e.g. "Will X happen by 2030?") are missing entirely, and those are exactly the markets where you'd most expect miscalibration. Your conclusion should be scoped to "markets that have already resolved."

4. **Clipping to [0.001, 0.999]** is fine for computing log-odds and has almost no effect on Brier score, but it does slightly change log loss for the baseline. Since you apply the same clip to the price baseline and the models get `logit_price` computed the same way, the comparison is consistent.

5. **The end_date field.** "Hours to end date" assumes `end_date` means when the outcome becomes known. For a lot of Polymarket sports markets it's the scheduled start time, and for some political markets it's a placeholder that gets extended. So `log_hours_to_end` is a noisy proxy, and "after end date" trades aren't necessarily trades made after the answer was known. That doesn't bias the calibration curve, but be careful interpreting the time-bucket results as "time until resolution."

None of these steps throw away information you need for the core question. Point 1 is the one I'd actually check, since it can change what your calibration curve is measuring.

**My assessment:** Most of this advice applies to our data. The point about trade-weighting is correct: the busiest 1% of markets account for 17.1% of our modeling table, so our calibration curve answers whether trades are calibrated, not whether markets are, and we scoped our conclusion that way. The end_date point also matches what we found in Section 4(d), where 61.7% of trades happen in the last hour, and it is the reason we describe the time buckets as time to the listed end date rather than time to resolution.

---

#### Prompt iii

> I excluded closed markets whose final YES price was between 0.05 and 0.95 (and all open markets) from my analysis because they do not have a clear YES/NO outcome to compare the trade price against. Is that justified or could it be removing something that would meaningfully change my conclusion?

**Response:**

Mostly justified, but it's two different exclusions and they deserve different answers.

**Open markets:** You have to drop these for a calibration study, since there's no label. The issue is what they represent. Open markets skew toward long-horizon questions, and long-horizon prices are where prediction markets are known to be weakest (capital is locked up for a long time, so people won't pay 0.97 for something that's 99% likely if it ties up money for two years; that pushes long-dated favorites down and longshots up). So excluding them doesn't bias the curve you *did* compute, but it limits how far you can generalize it. I'd add a sentence saying the result applies to markets that resolved within the sample window.

**Closed but ambiguous markets (0.05 to 0.95):** These are a small group. From your counts, the filter took the trade table from 354,147 to 353,765 trades, so you dropped 382 trades, about 0.1%. Even if every one of them were maximally miscalibrated, they couldn't move a 10-bin calibration curve built on 350,000 trades in any visible way. So this exclusion can't change your conclusion.

One thing I'd consider dropping that you *kept*: the 8% of trades made after the listed end date. If the end date really is when the event happens, then some of those trades were made when the outcome was already known or nearly known (e.g. a game is over and the market hasn't been resolved yet). Those trades will be priced near 0 or 1 and almost always correctly, which flatters the calibration curve at the extremes and makes the price baseline look stronger. I'd rerun the calibration curve and the model comparison without the "after end date" bucket as a sensitivity check.

**My assessment:** The first part of this answer is right for our data. The 382 dropped trades are 0.1% of the closed-market trades, so they cannot change the calibration curve, and our conclusion is limited to markets that have already resolved. However, the suggestion about the trades made after the end date assumed those trades would make the price look better, and Fig. 6 shows the opposite: that bucket has the highest calibration error of all six (0.033), although the intervals overlap.

---

#### Prompt v

> My model's ROC AUC is 0.844 on the test set and 0.920 on the training set (Brier score 0.160 test vs 0.117 train), for a default HistGradientBoostingClassifier predicting whether a market resolves YES from trade price, trade size, side, market volume, market duration, and hours to end date. The train/test split is by market. Does that gap suggest overfitting? If so, what is one thing I could change to address it?

**Response:**

Yes, that's clear overfitting. A 0.08 drop in AUC and a 37% worse Brier score on held-out data is a big gap, and the more telling part is that the test score is *worse than the price on its own*, so the model is learning things that are actively wrong for new markets.

The likely cause is the grouped structure of your data. Since you split by market (which is correct), the model can't cheat by seeing the same market in both sets. But within the training set, busy markets have hundreds of trades with the same label and the same `log_volume` and `log_duration`. The default `HistGradientBoostingClassifier` uses `min_samples_leaf=20` and grows trees with up to 31 leaves, so it can easily isolate one market by its volume/duration combination and memorize its outcome. That works perfectly on training data and doesn't transfer.

**One thing to change:** raise `min_samples_leaf` a lot (e.g. 500 or more) and cap `max_depth` (e.g. 3). With a minimum leaf size larger than almost any single market's trade count, a leaf can't be "one market," so the model is forced to learn patterns shared across many markets. You can pair that with a lower learning rate (0.05) and use group-aware cross-validation (`GroupKFold`) to tune the leaf size, rather than picking it by hand.

If you want to go further, the more principled fix is to reduce the duplication itself, e.g. sample weights of 1 / (trades in market) so each market counts once, but the leaf-size change alone should close most of the gap.

---

### 7(b). Reflection

i. In prompt v, I wanted to know if we had overfit since our default gradient bossting model had a much higher AUC on the traing set (.920) compared to the .844 on the test set. Claude said it was because busy markets have hundreds of trades that all share the same outcome, volume, and duration, so a small leaf can pick out a single market and just memorize it. It suggested raising min_samples_leaf to about 500 and limiting max_depth to 3. We tried this as the regularized gradient boosting model in Section 5(d). The train/test Brier gap shrank from 0.043 to 0.006, and the test Brier score improved from 0.160 to 0.153. The default model had done worse than the price alone, and it was obvious that the problem was the model itself.

ii. In prompt iii, Claude suggested dropping the 8.2% of trades made after the listed end date. It assumed the outcome was already known by then so these trades would make the calibration curve and price baseline look better than they should. When we checked calibration error by time bucket in Section 6(c), the after-end-date trades had the highest error (ECE 0.033, compared with 0.003 in the last hour). If anything, they make the price look a bit worse. Dropping them would have hidden one of the few places where the price seems noticeably off, although the intervals overlap. Claude's reasoning was a fair guess about what the end date means, but it hadn't been checked against the data, and the data didn't support it.

---

## 8. Insights and Conclusions

We as a group genuinely started this project wanting to know if polymarket prices can be read and understood as a probability. We also wanted to know if we can trade and predict the right outcome to make money. Yes, we believe that an uninformed reader would feel informed about the topic after reading through our project.


We introduced 3 separate questions in the intro which we tried to solve/prove over this document.

1. The prices are calibrated: All 10 price bins, the trades whose market resolved to success was under 0.8 percentage variability of the average price, which is a very interesting behaviour.
2. Unfortunately, all of the models that we brainstormed and built didnt meaningfully beat the price. The highest performing model is our logistic regression model, which scored 0.1516 on the Brier score compared to 0.1518 for the price alone. The default gradient boosting model looked really good in training but it overfit. Our team thought it was because the model was memorizing the markets.
3. Trades in the last hour before the end date had a calibration error 0.003, while all of the other trades were off by 1.6 to 3.3 percentage points.
