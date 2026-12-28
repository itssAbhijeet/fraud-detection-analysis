# Fraud Detection Analysis

Which transactions look like fraud, and which simple rule catches them with the fewest false alarms?

**Tools:** Python (pandas, matplotlib), Jupyter, Power BI (DAX)

**Data:** 200,000 transactions from [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1), a **simulated** mobile money dataset. These are not real bank records.

![Dashboard](dashboard.png)

## Key findings
- Only **147 of 200,000** transactions are fraud (0.07%), worth about 93.48M (0.26% of all money moved).
- Fraud appears in only two types: **CASH_OUT (75)** and **TRANSFER (72)**.
- **93.2%** of fraud took the sender's whole balance, against 0.0% (rounded) of normal transactions.

## Detection rules compared
| Rule (Transfer and Cash Out only) | Fraud caught | False alarms | Share of fraud caught |
|---|---|---|---|
| All of them | 147 | 83,177 | 100% |
| Above 200,000 | 52 | 41,858 | 35.4% |
| Above 1,000,000 | 26 | 5,503 | 17.7% |
| Takes the whole balance | 137 | 0 | 93.2% |

A large amount on its own was a weak signal. Emptying the account was far stronger.

## Recommendations
1. Send transfers and cash outs that empty an account for extra checks.
2. Do not rely on amount limits alone.
3. Test the rule on real data before using it, and watch the fraud it misses (10 cases here).

## Limitations
- The data is simulated, so the perfect precision of the balance rule is unlikely in real life.
- The dataset's authors caution against using balance columns for fraud detection, because cancelled fraud transactions affect them.
- The rules were chosen and tested on the same data.
- The data covers only the first 13 time steps (hours) of the simulation.

## Charts
![Transaction types](transaction_types.png)
![Cash out scatter](cash_out_scatter.png)
![Amounts](amount_histogram.png)

## Files
| File | What it is |
|---|---|
| `fraud_analysis.ipynb` | Step-by-step analysis |
| `fraud_analysis.py` | The same analysis as one script |
| `fraud_dashboard.pbix` | Power BI dashboard |

## How to run
1. Get the PaySim data from the Kaggle link and save the 200,000-row extract as `transactions.csv` in this folder.
2. `pip install pandas matplotlib`
3. `python fraud_analysis.py`

## Credit
Project structure inspired by [Syed Ibrahim Khalil's fraud detection project](https://github.com/syedibrahimkhalil/jpmc-financial-fraud-project). The data checks, fraud pattern analysis, rule comparison and Power BI dashboard were added in this version.
