import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# Configuration and data loading
# --------------------------------------------------
OUT = Path(__file__).parent / "output"

st.set_page_config(
    page_title="Audit Trail Monitoring",
    layout="wide"
)

st.title("Digital Identity — Audit Trail Monitoring")
st.caption(
    "Synthetic authentication experiment · "
    "No real biometric or government data"
)

required_files = [
    "synthetic_audit_trail.csv",
    "test_predictions.csv",
    "repeated_metrics_10_seeds.csv",
    "repeated_metrics_summary.csv",
    "repeated_scenarios_10_seeds.csv",
]

missing = [name for name in required_files if not (OUT / name).exists()]

if missing:
    st.error("Missing output files: " + ", ".join(missing))
    st.stop()

events = pd.read_csv(OUT / "synthetic_audit_trail.csv")
predictions = pd.read_csv(OUT / "test_predictions.csv")
runs = pd.read_csv(OUT / "repeated_metrics_10_seeds.csv")
summary = pd.read_csv(OUT / "repeated_metrics_summary.csv")
scenario_runs = pd.read_csv(OUT / "repeated_scenarios_10_seeds.csv")

scenario_names = {
    0: "Normal",
    1: "Repeated failures",
    2: "Unusual access time",
    3: "New device",
    4: "Combined deviations",
}

scenario_runs["scenario_name"] = (
    scenario_runs["scenario"].map(scenario_names)
)

scenario_summary = (
    scenario_runs.groupby("scenario_name", as_index=False)
    .agg(
        windows=("windows", "sum"),
        detected=("detected", "sum"),
    )
)

scenario_summary["detection_rate"] = (
    scenario_summary["detected"] / scenario_summary["windows"]
)

# Pooled confusion matrix across the 10 independent runs
tn = int(runs["tn"].sum())
fp = int(runs["fp"].sum())
fn = int(runs["fn"].sum())
tp = int(runs["tp"].sum())

tabs = st.tabs([
    "Overview",
    "Audit Trail",
    "Detection Results",
    "Evaluation",
])

# --------------------------------------------------
# TAB 1 — OVERVIEW
# --------------------------------------------------
with tabs[0]:
    st.subheader("Repeated experiment overview")

    a, b, c, d = st.columns(4)

    a.metric("Experiment runs", len(runs))
    a.metric("Total test windows", int(runs["test_windows"].sum()))

    b.metric(
        "Mean precision",
        f"{runs['precision'].mean():.1%}"
    )

    c.metric(
        "Mean recall",
        f"{runs['recall'].mean():.1%}"
    )

    d.metric(
        "Mean F1-score",
        f"{runs['f1'].mean():.1%}"
    )

    st.subheader("Mean detection rate by scenario")

    chart_data = scenario_summary.set_index("scenario_name")[
        "detection_rate"
    ]

    st.bar_chart(chart_data)

    st.caption(
        "Detection rates are calculated from the combined test windows "
        "across 10 random seeds. Scenario labels are used only for evaluation."
    )

    st.subheader("Performance across 10 seeds")

    display_runs = runs[
        ["seed", "precision", "recall", "f1", "false_positive_rate"]
    ].copy()

    st.dataframe(
        display_runs.style.format({
            "precision": "{:.1%}",
            "recall": "{:.1%}",
            "f1": "{:.1%}",
            "false_positive_rate": "{:.1%}",
        }),
        use_container_width=True
    )

# --------------------------------------------------
# TAB 2 — AUDIT TRAIL
# --------------------------------------------------
with tabs[1]:
    st.subheader("Synthetic authentication event log")

    if "split" in events.columns:
        test_events = events[events["split"] == "test"].copy()
    else:
        test_events = events.copy()

    if "registered_device" in test_events.columns:
        test_events = test_events.drop(columns=["registered_device"])

    # Display generic simulation labels only
    if "source_app" in test_events.columns:
        test_events["source_app"] = test_events["source_app"].replace({
            "M-Paspor": "Aplikasi-Simulasi-A",
            "Mobile JKN": "Aplikasi-Simulasi-B",
        })

    st.caption(
        "The records are synthetically generated. "
        "The application labels identify simulated sources, not actual services."
    )

    st.dataframe(
        test_events,
        use_container_width=True,
        height=450
    )

    st.metric("Test event records", len(test_events))

# --------------------------------------------------
# TAB 3 — DETECTION RESULTS
# --------------------------------------------------
with tabs[2]:
    st.subheader("Anomaly scores — representative run (seed 42)")

    if "anomaly_score" in predictions.columns:
        fig, ax = plt.subplots(figsize=(10, 4))

        colors = predictions["predicted_anomaly"].map({
            0: "steelblue",
            1: "firebrick"
        })

        ax.scatter(
            range(len(predictions)),
            predictions["anomaly_score"],
            c=colors,
            s=16
        )

        if (OUT / "evaluation_metrics.csv").exists():
            single_metric = pd.read_csv(OUT / "evaluation_metrics.csv").iloc[0]
            ax.axhline(
                single_metric["threshold"],
                color="black",
                linestyle="--",
                label="Calibration threshold"
            )
            ax.legend()

        ax.set_xlabel("Test window")
        ax.set_ylabel("Anomaly score")
        ax.set_title("Isolation Forest anomaly scores")
        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "The detailed prediction table represents the seed-42 run. "
        "Overall performance across 10 seeds is reported in the Evaluation tab."
    )

    st.dataframe(
        predictions,
        use_container_width=True,
        height=400
    )

# --------------------------------------------------
# TAB 4 — EVALUATION
# --------------------------------------------------
with tabs[3]:
    st.subheader("Pooled confusion matrix — 10 runs")

    confusion = pd.DataFrame(
        [
            [tn, fp],
            [fn, tp]
        ],
        index=["Actual normal", "Actual anomaly"],
        columns=["Predicted normal", "Predicted anomaly"]
    )

    st.dataframe(confusion, use_container_width=True)

    st.subheader("Performance summary across 10 seeds")

    summary_display = summary.copy()

    st.dataframe(
        summary_display.style.format({
            "mean": "{:.3f}",
            "std": "{:.3f}",
            "min": "{:.3f}",
            "max": "{:.3f}",
        }),
        use_container_width=True
    )

    st.subheader("Detection by anomaly scenario")

    scenario_display = scenario_summary.copy()

    st.dataframe(
        scenario_display.style.format({
            "detection_rate": "{:.1%}"
        }),
        use_container_width=True
    )

    st.caption(
        "The results describe controlled synthetic experiments only. "
        "They do not establish effectiveness on real users or production systems."
    )
