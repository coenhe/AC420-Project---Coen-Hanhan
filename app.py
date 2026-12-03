from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(page_title="Financial Distress Risk", page_icon="📊")

# Must match the column order the model was trained on
FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
]

# Plain-English names for the explanation
FRIENDLY = {
    "RevolvingUtilizationOfUnsecuredLines": "Credit card utilization",
    "age": "Age",
    "NumberOfTime30-59DaysPastDueNotWorse": "Times 30–59 days late",
    "NumberOfTime60-89DaysPastDueNotWorse": "Times 60–89 days late",
    "NumberOfTimes90DaysLate": "Times 90+ days late",
    "DebtRatio": "Debt-to-income ratio",
    "MonthlyIncome": "Monthly income",
    "NumberOfOpenCreditLinesAndLoans": "Open loans and credit cards",
}

AVERAGE_RATE = 0.067  # share of people in the training data who went into distress


@st.cache_resource
def load_model_and_explainer():
    model = joblib.load("model.joblib")
    explainer = shap.TreeExplainer(model)
    return model, explainer


def format_value(feature, value):
    """Show each input the way a person would recognize it."""
    if feature == "RevolvingUtilizationOfUnsecuredLines":
        return f"{value:.0%}"
    if feature == "DebtRatio":
        return f"{value:.2f}"
    if feature == "MonthlyIncome":
        return f"${value:,.0f}"
    return f"{value:.0f}"


def positive_class_shap(explainer, row):
    """Return (base value, per-feature contributions) toward the 'distress' class."""
    sv = explainer.shap_values(row)
    if isinstance(sv, list):          # older shap: one array per class
        contributions = np.asarray(sv[1])[0]
    else:
        sv = np.asarray(sv)
        contributions = sv[0, :, 1] if sv.ndim == 3 else sv[0]
    base = np.atleast_1d(explainer.expected_value)
    base = float(base[1] if len(base) > 1 else base[0])
    return base, contributions


# ======================================================================
# TAB 1: the calculator
# ======================================================================
def render_estimator(model, explainer):
    st.title("Financial distress risk estimator")
    st.write(
        "Estimates the chance of **falling 90+ days behind on any loan or credit card "
        "payment within the next 2 years**, using a random forest trained on Kaggle's "
        "*Give Me Some Credit* data."
    )

    with st.form("inputs"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", min_value=18, max_value=110, value=40)
            income = st.number_input(
                "Monthly income ($)", min_value=0, max_value=1_000_000, value=5000, step=100
            )
            debt_payments = st.number_input(
                "Monthly debt payments ($)",
                min_value=0, max_value=1_000_000, value=1500, step=50,
                help="Loan payments, credit card minimums, rent or mortgage, alimony.",
            )
            open_lines = st.number_input(
                "Open loans and credit cards", min_value=0, max_value=60, value=8
            )

        with col2:
            balance = st.number_input(
                "Total credit card balances ($)", min_value=0, max_value=10_000_000, value=2000, step=100
            )
            limit = st.number_input(
                "Total credit card limits ($)", min_value=0, max_value=10_000_000, value=10000, step=100
            )
            late_30 = st.number_input(
                "Times 30–59 days late (last 2 years)", min_value=0, max_value=50, value=0
            )
            late_60 = st.number_input(
                "Times 60–89 days late (last 2 years)", min_value=0, max_value=50, value=0
            )
            late_90 = st.number_input(
                "Times 90+ days late (ever)", min_value=0, max_value=50, value=0
            )

        submitted = st.form_submit_button("Calculate my risk", type="primary")

    if not submitted:
        return

    # Turn the friendly inputs into the model's features, with the same caps used in training
    if limit > 0:
        utilization = balance / limit
    else:
        utilization = 1.0 if balance > 0 else 0.0
    utilization = min(utilization, 2)

    debt_ratio = debt_payments / income if income > 0 else 5
    debt_ratio = min(debt_ratio, 5)

    row = pd.DataFrame(
        [[utilization, age, late_30, late_60, late_90, debt_ratio, income, open_lines]],
        columns=FEATURES,
    )
    prob = model.predict_proba(row)[0, 1]

    # ---- The score ----
    st.divider()
    st.metric(
        "Estimated chance of financial distress",
        f"{prob:.1%}",
        delta=f"{(prob - AVERAGE_RATE) * 100:+.1f} points vs. average borrower",
        delta_color="inverse",
    )
    st.progress(min(float(prob), 1.0))

    if prob < 0.05:
        st.success("Low risk")
    elif prob < 0.15:
        st.warning("Moderate risk")
    else:
        st.error("High risk")

    # ---- The explanation ----
    base, contributions = positive_class_shap(explainer, row)

    explain = pd.DataFrame({
        "feature": FEATURES,
        "factor": [FRIENDLY[f] for f in FEATURES],
        "your_value": [format_value(f, row.iloc[0][f]) for f in FEATURES],
        "points": contributions * 100,  # percentage points
    })
    explain["label"] = explain["factor"] + " (" + explain["your_value"] + ")"
    explain["direction"] = np.where(explain["points"] > 0, "Raised your risk", "Lowered your risk")
    explain = explain.reindex(explain["points"].abs().sort_values(ascending=False).index)

    st.subheader("Why you got this score")
    st.write(
        f"Everyone starts at the average risk of **{base:.1%}**. "
        "Each of your answers then pushes your risk up or down:"
    )

    chart = (
        alt.Chart(explain)
        .mark_bar()
        .encode(
            x=alt.X("points:Q", title="Change in risk (percentage points)"),
            y=alt.Y("label:N", sort=None, title=None),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["Raised your risk", "Lowered your risk"],
                    range=["#d64545", "#2e9e5b"],
                ),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("factor:N", title="Factor"),
                alt.Tooltip("your_value:N", title="Your value"),
                alt.Tooltip("points:Q", title="Points", format="+.2f"),
            ],
        )
        .properties(height=320)
    )
    st.altair_chart(chart, use_container_width=True)

    # Plain-English summary of the biggest factors
    raisers = explain[explain["points"] > 0.1].head(3)
    lowerers = explain[explain["points"] < -0.1].head(3)

    if not raisers.empty:
        st.markdown("**Biggest factors raising your risk:**")
        for _, r in raisers.iterrows():
            st.markdown(f"- {r['factor']} ({r['your_value']}): **+{r['points']:.1f} points**")
    if not lowerers.empty:
        st.markdown("**Biggest factors lowering your risk:**")
        for _, r in lowerers.iterrows():
            st.markdown(f"- {r['factor']} ({r['your_value']}): **{r['points']:.1f} points**")

    st.caption(
        f"Average risk {base:.1%} + all the pushes above = your score of {prob:.1%}. "
        "Explanations are computed with SHAP values."
    )


# ======================================================================
# TAB 2: source code (reads this very file, so it never goes stale)
# ======================================================================
def render_source_code():
    st.header("Source code")
    st.write(
        "This is the complete code of the app you are using. It is read directly from "
        "`app.py` at runtime, so it always matches what is running."
    )
    try:
        source = Path(__file__).read_text(encoding="utf-8")
    except Exception as exc:  # e.g. __file__ unavailable in some hosting setups
        st.warning(f"Could not read the source file automatically ({exc}).")
        return

    st.download_button(
        "Download app.py",
        data=source,
        file_name="app.py",
        mime="text/x-python",
    )
    st.caption(f"{len(source.splitlines())} lines")
    st.code(source, language="python", line_numbers=True)


# ======================================================================
# TAB 3: sources
# ======================================================================
def render_sources():
    st.header("Sources")

    st.subheader("Data")
    st.markdown(
        """
**Give Me Some Credit** – Kaggle credit-scoring competition (2011), run with data
provided by Credit Fusion. It contains roughly 150,000 anonymized borrowers with 10
fields, and the target is whether a person experienced a 90+ days past-due delinquency
within two years. About 6.7% of borrowers in the training data did, which is the
"average borrower" rate used in this app.
Link: https://www.kaggle.com/c/GiveMeSomeCredit

*Caveat:* the data come from one U.S. lender and are roughly 15 years old, so they may not
reflect today's borrowers, lending standards or economic conditions.
"""
    )

    st.subheader("Modelling methods")
    st.markdown(
        """
- **Random forest** – Breiman, L. (2001). *Random Forests.* Machine Learning, 45(1), 5–32.
  An ensemble of many decision trees whose votes are averaged into a probability.
- **scikit-learn** – Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.*
  Journal of Machine Learning Research, 12, 2825–2830. https://scikit-learn.org
- **SHAP (SHapley Additive exPlanations)** – Lundberg, S. & Lee, S.-I. (2017).
  *A Unified Approach to Interpreting Model Predictions.* NeurIPS 30.
- **TreeExplainer** – Lundberg, S. et al. (2020). *From local explanations to global
  understanding with explainable AI for trees.* Nature Machine Intelligence, 2, 56–67.
  Documentation: https://shap.readthedocs.io
- **Shapley values** – Shapley, L. (1953). *A Value for n-Person Games.* The original
  game-theory idea that SHAP adapts to fairly split a prediction among input features.
"""
    )

    st.subheader("Software")
    st.markdown(
        """
- **Streamlit** – web app framework. https://streamlit.io
- **Altair** – declarative charting library (the explanation bar chart). https://altair-viz.github.io
- **pandas** and **NumPy** – data handling and numerical arrays.
- **joblib** – saving and loading the trained model (`model.joblib`).
"""
    )

    st.subheader("Where the app's own rules come from")
    st.markdown(
        """
- The **risk bands** (under 5% low, 5–15% moderate, over 15% high) and the **input caps**
  (utilization capped at 200%, debt ratio capped at 5) are design choices made for this
  educational project, not industry standards.
- The "Monthly debt payments" and "credit card balance / limit" inputs are a friendlier way
  of collecting the dataset's `DebtRatio` and `RevolvingUtilizationOfUnsecuredLines`
  fields; the app converts them before they reach the model.
"""
    )


# ======================================================================
# TAB 4: key financial / accounting concepts
# ======================================================================
def render_concepts():
    st.header("Key financial and accounting concepts")
    st.write("The ideas behind each input and output of the estimator.")

    with st.expander("Financial distress and default", expanded=True):
        st.markdown(
            """
**Financial distress** means a borrower is struggling to meet debt obligations. Here it is
operationalized as being **90 or more days past due** on any loan or credit card at least
once in the next two years. Lenders commonly treat 90 days as a serious delinquency, and
many accounting and regulatory frameworks treat it as a sign of credit impairment.

The model's output is a **probability of default (PD)**: the estimated chance of that event.
PD is one of the three classic components of expected credit loss, alongside loss given
default and exposure at default.
"""
        )

    with st.expander("Credit utilization (revolving utilization)"):
        st.markdown(
            """
**Revolving credit** (credit cards, lines of credit) can be borrowed, repaid and borrowed
again up to a limit, unlike an installment loan.

**Utilization = total balances ÷ total credit limits.** A $2,000 balance on $10,000 of limits
is 20% utilization. High utilization signals reliance on borrowed money and less buffer for
emergencies, and it is one of the strongest predictors of default in this kind of model.
Values above 100% are possible (over-limit balances); the app caps it at 200%.

Cards are also **unsecured** debt: no collateral backs them, so lenders bear more loss when
a borrower defaults than with a mortgage or car loan.
"""
        )

    with st.expander("Debt-to-income (DTI) ratio / debt ratio"):
        st.markdown(
            """
**Debt ratio = monthly debt payments ÷ monthly gross income.** It measures how much of each
dollar earned is already committed to **debt service**. $1,500 of payments on $5,000 of income
gives 0.30, or 30%.

This is a **cash-flow** measure. It differs from the **balance-sheet** leverage ratios used in
corporate accounting (such as total debt ÷ total assets or debt ÷ equity), which compare
what is owed with what is owned. Lenders often use DTI limits when approving mortgages.
The app caps the ratio at 5 so that tiny incomes do not produce extreme values.
"""
        )

    with st.expander("Gross income vs. net income"):
        st.markdown(
            """
**Gross income** is earnings before taxes and deductions; **net income** (take-home pay) is
what remains after them. The dataset's monthly income and debt ratio are based on the gross
figure, so enter your pre-tax monthly income for the most faithful result.

(In corporate accounting, "net income" instead means revenue minus all expenses, taxes and
interest, the bottom line of the income statement.)
"""
        )

    with st.expander("Delinquency buckets and days past due"):
        st.markdown(
            """
Lenders sort late payments into **aging buckets** by days past due: 30–59, 60–89 and 90+.
A payment that is later is more serious, and the model weighs them differently:

- **30–59 days:** an early warning sign, often cured quickly.
- **60–89 days:** a sharper warning; the account is nearing serious delinquency.
- **90+ days:** serious delinquency. Accounts commonly move toward collections, charge-off
  or non-accrual status around this point.

Past behavior is usually the strongest evidence of future behavior, which is why payment
history is heavily weighted in credit scoring generally.
"""
        )

    with st.expander("Open credit lines and loans"):
        st.markdown(
            """
The count of open **credit lines** (cards, lines of credit) and **loans** (mortgage,
auto, student, personal) is a rough indicator of credit experience and total obligations.
More accounts can mean a longer credit history, but also more simultaneous payments to
manage, so its effect is not one-directional.
"""
        )

    with st.expander("Age and income as risk factors"):
        st.markdown(
            """
Younger borrowers tend to have shorter credit histories and less financial cushion, and
higher income generally provides more capacity to absorb shocks. These are statistical
patterns in the training data, not statements about any individual. Real lending decisions
are subject to **fair-lending laws** (for example, the U.S. Equal Credit Opportunity Act),
which restrict how characteristics such as age may be used.
"""
        )

    with st.expander("Base rate and class imbalance"):
        st.markdown(
            """
Only about 6.7% of borrowers in the data went into distress. This **base rate** (or
**prior probability**) is the starting point for the explanation: *"Everyone starts at the
average risk."* Because distress is rare, the data are **imbalanced**, which makes accuracy
a misleading metric (always predicting "no distress" would be right about 93% of the time)
and is why credit models are usually judged with measures such as **AUC** instead.
"""
        )

    with st.expander("SHAP values and model explainability"):
        st.markdown(
            """
A random forest is a **black box**: accurate, but hard to read. **SHAP values** open it up by
splitting a prediction into one contribution per input:

> **Your risk = average risk + sum of each factor's contribution**

A positive contribution pushes risk above the average; a negative one pulls it below. The
method comes from **Shapley values** in cooperative game theory, which fairly divide a
team's payoff among its players by averaging each player's marginal contribution over all
possible orderings.

Explainability matters in lending: regulations such as the U.S. **adverse action notice**
requirements expect lenders to give reasons when credit is denied.
"""
        )

    with st.expander("Risk bands and thresholds"):
        st.markdown(
            """
The app labels results as **Low** (under 5%), **Moderate** (5–15%) or **High** (over 15%).
Lenders use similar **risk tiers** to set approval, interest rate and credit limits,
following the idea of **risk-based pricing**: riskier borrowers are charged more to
compensate for expected losses. The exact cut-offs here are illustrative.
"""
        )

    st.info(
        "Educational use only. This is not financial advice, a credit score, or a lending decision."
    )


# ======================================================================
# Main layout
# ======================================================================
model, explainer = load_model_and_explainer()

tab_calc, tab_code, tab_sources, tab_concepts = st.tabs(
    ["📊 Risk estimator", "💻 Source code", "📚 Sources", "🧮 Key concepts"]
)

with tab_calc:
    render_estimator(model, explainer)
with tab_code:
    render_source_code()
with tab_sources:
    render_sources()
with tab_concepts:
    render_concepts()

st.divider()
st.caption(
    "Educational project only, not financial advice or a lending decision. "
    "The model was trained on anonymized data from one U.S. lender around 2008 "
    "and may not reflect today's borrowers."
)
