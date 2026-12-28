"""Fraud detection analysis on simulated PaySim mobile money data.

Project structure inspired by Syed Ibrahim Khalil's fraud project.
Run from the folder that contains transactions.csv:  python fraud_analysis.py
"""

import matplotlib.pyplot as plt
import pandas as pd


# ---------- 1. Load and check the data ----------
def load_data(path):
    return pd.read_csv(path)


def check_quality(data):
    print("Rows and columns:", data.shape)
    print("Missing values:", data.isnull().sum().sum())
    print("Duplicate rows:", data.duplicated().sum())
    print("Fraud cases:", data["isFraud"].sum())
    print(f"Fraud rate: {data['isFraud'].mean():.3%}")


# ---------- 2. Explore the data ----------
def column_names(data):
    return list(data.columns)


def check_k(data, k):
    if not isinstance(k, int) or k < 1 or k > len(data):
        raise ValueError(f"k must be a whole number from 1 to {len(data)}")


def first_rows(data, k):
    check_k(data, k)
    return data.head(k)


def random_rows(data, k):
    check_k(data, k)
    return data.sample(k, random_state=42)


def transaction_types(data):
    return data["type"].unique()


def top_destinations(data, n=10):
    return data["nameDest"].value_counts().head(n)


def fraud_rows(data):
    return data[data["isFraud"] == 1]


def destinations_per_sender(data):
    return data.groupby("nameOrig")["nameDest"].nunique().sort_values(ascending=False)


# ---------- 3. Charts ----------
def type_charts(data):
    counts = data["type"].value_counts()
    split = pd.crosstab(data["type"], data["isFraud"]).loc[counts.index]
    split.columns = ["Non-Fraud", "Fraud"]
    fraud_only = fraud_rows(data)["type"].value_counts()

    fig, axes = plt.subplots(3, 1, figsize=(10, 14))
    counts.plot(kind="bar", ax=axes[0], color="navy", title="Transaction types")
    split.plot(kind="bar", stacked=True, ax=axes[1], color=["navy", "red"],
               title="Transaction types split by fraud")
    fraud_only.plot(kind="bar", ax=axes[2], color="red", title="Fraud cases by type")
    for ax in (axes[0], axes[2]):
        ax.bar_label(ax.containers[0])
    for ax in axes:
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig("transaction_types.png", dpi=150)
    plt.show()


def cash_out_scatter(data):
    cash = data[data["type"] == "CASH_OUT"].copy()
    cash["sender_change"] = cash["oldbalanceOrg"] - cash["newbalanceOrig"]
    cash["receiver_change"] = cash["newbalanceDest"] - cash["oldbalanceDest"]

    fig, ax = plt.subplots(figsize=(10, 7))
    for value, label, color, size in [(0, "Non-Fraud", "blue", 8), (1, "Fraud", "red", 40)]:
        part = cash[cash["isFraud"] == value]
        ax.scatter(part["sender_change"], part["receiver_change"],
                   s=size, c=color, alpha=0.5, label=label)
    ax.set_xscale("symlog")
    ax.set_yscale("symlog")
    ax.set_title("Cash Out: sender decrease vs receiver increase")
    ax.set_xlabel("Sender balance decrease")
    ax.set_ylabel("Receiver balance increase")
    ax.legend()
    plt.savefig("cash_out_scatter.png", dpi=150)
    plt.show()


def amount_histogram(data):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, title in zip(axes, ["Transaction amounts", "Same data, log scale"]):
        ax.hist(data["amount"], bins=50, color="teal")
        ax.set_title(title)
        ax.set_xlabel("Amount")
        ax.set_ylabel("Number of transactions")
    axes[1].set_yscale("log")
    plt.tight_layout()
    plt.savefig("amount_histogram.png", dpi=150)
    plt.show()


# ---------- 4. Fraud pattern and detection rules ----------
def whole_balance(data):
    """True where the amount equals everything the sender had."""
    return (data["oldbalanceOrg"] > 0) & (
        (data["amount"] - data["oldbalanceOrg"]).abs() < 0.01)


def fraud_value(data):
    fraud = fraud_rows(data)
    normal = data[data["isFraud"] == 0]
    print(f"Total fraud amount: {fraud['amount'].sum():,.0f}")
    print(f"Fraud share of all money: {fraud['amount'].sum() / data['amount'].sum():.2%}")
    print(f"Fraud that took the whole balance:  {whole_balance(fraud).mean():.1%}")
    print(f"Normal that took the whole balance: {whole_balance(normal).mean():.1%}")


def test_rules(data):
    risky = data["type"].isin(["TRANSFER", "CASH_OUT"])
    rules = {
        "All Transfer and Cash Out": risky,
        "Risky type above 200,000": risky & (data["amount"] > 200000),
        "Risky type above 1,000,000": risky & (data["amount"] > 1000000),
        "Risky type, whole balance": risky & whole_balance(data),
    }
    results = []
    for name, flag in rules.items():
        caught = (flag & (data["isFraud"] == 1)).sum()
        flagged = flag.sum()
        results.append({
            "rule": name,
            "flagged": flagged,
            "fraud_caught": caught,
            "false_alarms": flagged - caught,
            "caught_%": round(caught / data["isFraud"].sum() * 100, 1),
            "correct_alerts_%": round(caught / flagged * 100, 2),
        })
    return pd.DataFrame(results)


# ---------- Run everything ----------
def main():
    df = load_data("transactions.csv")
    check_quality(df)

    print("\nColumns:", column_names(df))
    print("\nFirst 5 rows:\n", first_rows(df, 5))
    print("\n5 random rows:\n", random_rows(df, 5))
    print("\nTransaction types:", transaction_types(df))
    print("\nTop 10 destinations:\n", top_destinations(df))
    print("\nFraud rows:\n", fraud_rows(df))
    print("\nDistinct destinations per sender:\n", destinations_per_sender(df).head(10))
    print("\nAmount summary:\n",
          df["amount"].describe().apply(lambda x: f"{x:,.2f}"))

    type_charts(df)
    cash_out_scatter(df)
    amount_histogram(df)

    fraud_value(df)
    results = test_rules(df)
    results.to_csv("rule_results.csv", index=False)
    print("\n", results.to_string(index=False))


if __name__ == "__main__":
    main()
