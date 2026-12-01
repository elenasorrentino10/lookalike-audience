# lookalike-audience

![status: v0.1 under review](https://img.shields.io/badge/status-v0.1%20under%20review-yellow))
[![tests](https://github.com/elenasorrentino10/lookalike-audience/actions/workflows/tests.yml/badge.svg)](https://github.com/elenasorrentino10/lookalike-audience/actions/workflows/tests.yml)
![license: MIT](https://img.shields.io/badge/license-MIT-blue)

**The problem in one line:** an advertiser gives you a few hundred known customers (the *seed*) and asks for "more people like them". How many more can you find, how good are they really, and who gets left out?

This is a small, honest look-alike demo on **invented users**. A Random Forest picks the features that matter, a nearest-neighbour search expands the seed, and the result is checked on a **hidden holdout**, against simple baselines, and for **skew on sensitive attributes** that the model never saw.

![precision vs audience size](docs/size_vs_precision.png)

*Precision of the audience on the hidden holdout as the audience grows (synthetic data, generator seed 42). Larger audiences reach more of the hidden targets, but each extra user is less likely to be one.*

## How it works

1. **Synthetic users** (`lookalike/data.py`): 50,000 users with behaviour features (sessions, completion rate, share of sports / news / kids content, night and weekend viewing, days since last visit, four pure-noise columns) plus `device_type` and `region`. The generator also creates a hidden **true audience** (about 4% of users, responders to an invented "sports streaming" campaign) and invented **age band and gender**. Field names follow the fake log-level data of [adserver-log-analyzer](https://github.com/elenasorrentino10/adserver-log-analyzer), as if the features had been aggregated per device from those logs.
2. **Seed and holdout:** 300 users drawn from the true audience form the seed. The other true members stay hidden among the 49,700 candidates. They are used **only** to score the result.
3. **Feature selection** (`lookalike/select.py`): a Random Forest separates the seed from a random sample of other users. Features are ranked by **grouped permutation importance** (drop in validation ROC AUC when a feature, or all one-hot columns of it, is shuffled). The top 5 go to the next step.
4. **Expansion** (`lookalike/expand.py`): features are standardised; each candidate gets the mean distance to its 10 nearest seed users (kNN). Closer = more similar.
5. **Evaluation** (`lookalike/evaluate.py`): for audiences from 0.2% to 100% of candidates, precision, recall and **lift** (precision / base rate) on the holdout, against three baselines: kNN on all features, a classic **segment-index rule** (device × region cells where the seed is over-represented), and random.
6. **Fairness checks** (`lookalike/fairness.py`): age and gender are never model inputs. The demo still measures (a) the age and gender mix of the look-alike audience versus the population and the hidden true audience, with selection rates and their min/max ratio, and (b) a **proxy test**: how well the model's features predict age or gender (cross-validated ROC AUC).

`python run_demo.py` runs everything and writes [`docs/report.md`](docs/report.md) with all tables and the three charts.

## What the demo shows (synthetic data, generator seed 42)

These numbers come from [`docs/report.md`](docs/report.md). They describe this generator, not any real platform.

| audience size | RF-selected kNN | kNN, all features | segment rule | random |
|---|---|---|---|---|
| top 1% | lift 12.1 | 6.7 | 2.0 | 0.8 |
| top 5% | lift 8.0 | 5.3 | 1.9 | 0.9 |
| top 20% | lift 3.7 | 2.8 | 1.7 | 1.0 |

- **Feature selection helps.** kNN on all 16 features is diluted by irrelevant ones. Selecting 5 nearly doubles the lift at small audience sizes (12.1 against 6.7 at the top 1%). The Random Forest recovers the features that drive the true audience in the generator, and no noise column.
- **Size versus precision.** At the top 5% (2,485 users) about 27% of the audience are hidden targets and 40% of all hidden targets are reached. At the top 20%, 73% are reached but precision falls to 13%. Choosing the audience size is a business decision, and the curve makes the price visible.
- **Bias without sensitive inputs.** The true audience is already skewed (74% male, 43% aged 55+, against 50% and 35% in the population), because behaviour in the generator depends on age and gender. The look-alike audience **amplifies the age skew** (48% aged 55+, 18% aged 18–34 against 25% in the true audience) and keeps most of the gender skew. Selection rates differ by a factor of about 2 (min/max ratio 0.45 for age, 0.47 for gender).
- **Fewer features, fewer proxies.** With all features, age can be predicted with ROC AUC 0.87; with the 5 selected ones, about 0.65. Gender stays near 0.67 in both cases, because `sports_share`, the strongest driver, is also the strongest gender proxy.

![audience composition](docs/audience_composition.png)

Results were checked for stability on generator seeds 1–3: lift at the top 1% stays between 11 and 12. The fifth selected feature changes between runs because its importance is close to zero.

## Related repos

- [adserver-log-analyzer](https://github.com/elenasorrentino10/adserver-log-analyzer): the fake log-level data whose field names (`device_type`, `region`, impressions, completion) the user features follow.
- [ctv-planner-it](https://github.com/elenasorrentino10/ctv-planner-it): reach and frequency planning. A look-alike audience is one way to define the target that a plan then reaches.

## Limitations (stated, not hidden)

- **All data is invented.** The generator decides what is learnable, so the method looks good *by construction*. On real data the drivers are weaker, noisier and change over time.
- **Positive-unlabeled bias.** The "negatives" used to train the Random Forest are random users, and some of them are hidden targets. Here it is only used to rank features, but the importance values are biased.
- **The holdout exists only because the data is synthetic.** In practice the truth is unknown. You would measure look-alike quality with a campaign test (for example exposed versus control), not with a hidden label.
- **Simple kNN.** It uses Euclidean distance on standardised features, equal weights and a fixed k = 10 and top-5 cut-off, with no tuning. It runs in memory with scikit-learn, so it is not built for hundreds of millions of users. That would need approximate nearest neighbours.
- **The fairness checks are diagnostics, not a legal assessment.** Leaving sensitive data out of the model does not make the audience neutral, which is the point of section 3 of the report. No mitigation (re-weighting, constraints) is implemented yet.
- **Not a production system.** There is no consent handling, identity resolution or privacy-preserving matching. A clean-room setup would be needed for real first-party data.

## Run it

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_demo.py                 # ~20-30 s, writes docs/report.md and 3 PNG charts
python run_demo.py --users 10000 --seed-size 200 --top-k 3 --out /tmp/demo
pytest                             # 16 tests on a small population
```

## Project layout

```
lookalike/
  data.py        synthetic users, hidden true audience, seed (fixed random seed)
  select.py      Random Forest + grouped permutation importance -> top features
  expand.py      kNN similarity to the seed; segment-rule and random baselines
  evaluate.py    precision / recall / lift on the holdout by audience size
  fairness.py    audience composition, selection-rate ratio, proxy AUC
run_demo.py      end-to-end run -> docs/report.md + charts
tests/           pytest
```

## Sources

Only public sources and invented data were used. Nothing comes from any employer's internal documents, rate cards, audience data or systems.

- Breiman, L. (2001). *Random Forests*. Machine Learning, 45, 5–32.
- scikit-learn documentation, *Permutation feature importance* (including its note on the bias of impurity-based importance): https://scikit-learn.org/stable/modules/permutation_importance.html
- Elkan, C., Noto, K. (2008). *Learning classifiers from only positive and unlabeled data*. KDD 2008.
- Liu, H. et al. (2016). *Audience Expansion for Online Social Network Advertising*. KDD 2016.
- Ma, Q. et al. (2016). *Score Look-Alike Audiences*. IEEE ICDM Workshops 2016.
- Speicher, T. et al. (2018). *Potential for Discrimination in Online Targeted Advertising*. FAT* 2018, PMLR 81.
- Regulation (EU) 2022/2065 (Digital Services Act), Art. 26(3): no ads based on profiling with special categories of personal data. https://eur-lex.europa.eu/eli/reg/2022/2065/oj
- Regulation (EU) 2016/679 (GDPR), Art. 9: special categories of personal data. https://eur-lex.europa.eu/eli/reg/2016/679/oj
- U.S. Uniform Guidelines on Employee Selection Procedures, 29 CFR 1607.4(D) ("four-fifths" rule), used here only as a familiar reference line for selection-rate ratios.

## License

[MIT](LICENSE) © 2026 Elena Sorrentino
