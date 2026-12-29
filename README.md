# Audit Trail Anomaly Detection Prototype

This is a synthetic, offline proof of concept. It does not connect to any government application and does not implement biometric authentication. The two source labels (`Aplikasi-Simulasi-A` and `Aplikasi-Simulasi-B`) are fictional simulation identifiers only.

## Run
```bash
pip install -r requirements.txt
python experiment.py
streamlit run app.py
```

The experiment uses seed 42, 100 normal training users, 20 normal calibration users and 30 disjoint test users, 14 daily windows per user. Test anomaly scenarios are randomly assigned with nominal probability 15%; realized prevalence is reported in output. The threshold is the 95th percentile of normal calibration anomaly scores. Higher negative score_samples indicates more anomalous behavior. The dashboard uses only held-out test results for evaluation.

Scenario labels are excluded from features. Device novelty is measured against the synthetic registered-device profile. Off-hour is defined as before 05:00 or at/after 23:00. The simulated time-of-day patterns are fixed by design. Results are conditional on this generator and are not real-world validation.

S1 and S4 may produce many event rows within one anomalous user-day; labels and metrics are evaluated at user-day window level, not event level.
