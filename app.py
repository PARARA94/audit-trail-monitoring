
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
p=Path(__file__).parent/'output'
st.set_page_config(page_title="Audit Trail Prototype",layout="wide")
st.title("Digital Identity — Audit Trail Monitoring")
st.caption("Synthetic authentication experiment · No real biometric or government data")
m=pd.read_csv(p/'evaluation_metrics.csv').iloc[0]
t=pd.read_csv(p/'test_predictions.csv')
events=pd.read_csv(p/'synthetic_audit_trail.csv')
per=pd.read_csv(p/'scenario_evaluation.csv')
tabs=st.tabs(['Overview','Audit Trail','Detection Results','Evaluation'])
with tabs[0]:
    a,b,c,d=st.columns(4)
    a.metric('Test windows',int(m.test_windows));b.metric('Detected anomalies',int(m.tp+m.fp))
    c.metric('Precision',f'{m.precision:.1%}');d.metric('Recall',f'{m.recall:.1%}')
    st.subheader('Scenario detection rate')
    st.bar_chart(per.set_index('scenario').detection_rate)
    st.caption('Test windows only; scenario labels are evaluation references.')
with tabs[1]:
    st.subheader('Synthetic event log')
    st.dataframe(events[events.split=='test'].drop(columns=['registered_device']),use_container_width=True)
with tabs[2]:
    st.subheader('Anomaly score per test window')
    fig,ax=plt.subplots()
    ax.scatter(range(len(t)),t.anomaly_score,c=t.predicted_anomaly,cmap='coolwarm',s=10)
    ax.axhline(m.threshold,color='black',linestyle='--',label='Calibration threshold')
    ax.set(xlabel='Test window',ylabel='Anomaly score');ax.legend()
    st.pyplot(fig)
    st.dataframe(t,use_container_width=True)
with tabs[3]:
    st.subheader('Held-out test evaluation')
    st.dataframe(pd.DataFrame({'Predicted normal':[int(m.tn),int(m.fn)],'Predicted anomaly':[int(m.fp),int(m.tp)]},index=['Actual normal','Actual anomaly']))
    st.dataframe(per,use_container_width=True)
    st.caption('Single synthetic run; results do not establish real-world effectiveness.')
