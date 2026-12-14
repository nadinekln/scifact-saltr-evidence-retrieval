from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import streamlit as st
import plotly.express as px
from clinical_ir.artifacts import load_metrics, load_rag_records
from clinical_ir.retrieval import available_systems, retrieve_archived

st.set_page_config(page_title="SciFact Evidence Lab", page_icon="🔎", layout="wide")
st.markdown("""
<style>
.main {background: #f7f9fc;}
.block-container {padding-top: 2rem; max-width: 1450px;}
.hero {padding: 1.5rem 1.8rem; border-radius: 18px; background: linear-gradient(120deg,#102a43,#176b87); color: white; margin-bottom: 1.2rem;}
.hero h1 {color:white; margin:0; font-size:2.1rem;}
.hero p {color:#d9edf4; margin:.45rem 0 0 0;}
div[data-testid="stMetric"] {background:white; padding:1rem; border:1px solid #e5eaf0; border-radius:14px;}
</style>
<div class="hero"><h1>SciFact Evidence Lab</h1><p>Scientific claim retrieval · SALTR learning-to-rank · confidence-aware RAG</p></div>
""", unsafe_allow_html=True)


def load_runs_query_ids():
    from clinical_ir.artifacts import load_runs
    runs = load_runs()
    return list(next(iter(runs.values())).keys()) if runs else []

with st.sidebar:
    st.title("Navigation")
    page = st.radio("Workspace", ["Overview", "Benchmark", "Claim explorer", "RAG audit", "Methodology"])
    st.divider()
    st.caption("Research prototype · SciFact / BEIR")
    st.caption("Archived results explorer; not a live clinical or scientific fact-checking service.")

metrics = load_metrics("test")
train = load_metrics("train")
rag = load_rag_records()

if page == "Overview":
    st.subheader("Research snapshot")
    best = metrics.loc[metrics["ndcg@10"].idxmax()]
    saltr = metrics[metrics["system"].str.contains("SALTR", case=False, na=False)].iloc[0]
    cols = st.columns(4)
    cols[0].metric("Test claims", "300")
    cols[1].metric("SciFact abstracts", "5,183")
    cols[2].metric("Top nDCG@10", f'{best["ndcg@10"]:.4f}', best["system"])
    cols[3].metric("SALTR nDCG@10", f'{saltr["ndcg@10"]:.4f}')
    st.markdown("### What the experiment demonstrates")
    a,b,c = st.columns(3)
    a.info("**Lexical + dense retrieval**\n\nBM25 is compared with five Transformer bi-encoders and hybrid fusion.")
    b.info("**Learned reranking**\n\nCross-encoder signals and NLI stance features are combined by LambdaMART.")
    c.info("**Cautious RAG**\n\nA confidence policy can answer, qualify, or abstain, with cited evidence.")
    st.markdown("### Test-set nDCG@10")
    plot = metrics.sort_values("ndcg@10", ascending=True)
    fig = px.bar(plot, x="ndcg@10", y="system", orientation="h", color="ndcg@10",
                 color_continuous_scale="Teal", labels={"ndcg@10":"nDCG@10","system":"System"})
    fig.update_layout(height=570, coloraxis_showscale=False, margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.warning("The highest reported test nDCG@10 is LTR + cross-encoders (0.8494), not SALTR (0.8416). SALTR has the highest reported Recall@5 and Recall@10. The source report states that the difference between SALTR and LTR + cross-encoders is not statistically significant (paired comparison p = 0.1359).")

elif page == "Benchmark":
    st.subheader("Held-out test benchmark")
    metric = st.selectbox("Sort by metric", [c for c in metrics.columns if c != "system"], index=7 if "ndcg@10" in metrics.columns else 0)
    view = metrics.sort_values(metric, ascending=False).reset_index(drop=True)
    st.dataframe(view.style.format({c:"{:.4f}" for c in view.columns if c!="system"}), use_container_width=True, hide_index=True)
    st.markdown("### Train cross-validation vs test")
    if "ndcg@10" in train.columns:
        joined = train[["system","ndcg@10"]].merge(metrics[["system","ndcg@10"]], on="system", suffixes=("_train_cv","_test"))
        long = joined.melt("system", var_name="split", value_name="nDCG@10")
        fig=px.scatter(long, x="system", y="nDCG@10", color="split", barmode="group")
        fig.update_layout(xaxis_tickangle=-35, height=460)
        st.plotly_chart(fig, use_container_width=True)
    st.caption("Metrics are loaded from the supplied experiment exports. They have not been recomputed in this application.")

elif page == "Claim explorer":
    st.subheader("Explore archived test retrievals")
    st.caption("Only the 300 held-out test query IDs and stored ranked document IDs/scores are available in the supplied run artifact. The SciFact abstract text itself was not included in the upload.")
    rag_by_id = {str(x.get("query_id")): x for x in rag if x.get("query_id") is not None}
    qids = sorted(set(rag_by_id.keys()) | set(load_runs_query_ids()), key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))
    selected = st.selectbox("Claim", qids, format_func=lambda q: f'{q} — {rag_by_id.get(q,{}).get("question","Claim text unavailable")[:105]}')
    sysname = st.selectbox("Ranking system", available_systems(), index=0)
    topk = st.slider("Number of results", 5, 50, 10)
    try:
        results = retrieve_archived(selected, sysname, topk)
        st.write(f"Showing {len(results)} archived candidates for query **{selected}**.")
        st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(str(exc))
    if selected in rag_by_id:
        with st.expander("Stored RAG response for this claim"):
            item=rag_by_id[selected]
            st.write("**Status:**", item.get("status","unknown"), " · **Confidence:**", item.get("confidence","n/a"))
            st.markdown(item.get("answer","No stored answer."))

elif page == "RAG audit":
    st.subheader("Archived RAG outputs and judge review")
    df=pd.DataFrame([{"query_id":x.get("query_id"),"claim":x.get("question"),"status":x.get("status"),"confidence":x.get("confidence"),"verdict":x.get("verdict"),"sources":x.get("n_sources")} for x in rag])
    st.metric("Stored generated answers", len(df))
    statuses=df["status"].value_counts().rename_axis("status").reset_index(name="count")
    col1,col2=st.columns([1,2])
    col1.dataframe(statuses, use_container_width=True, hide_index=True)
    col2.dataframe(df, use_container_width=True, hide_index=True)
    st.markdown("### Inspect an archived answer")
    idx=st.selectbox("Claim record", range(len(rag)), format_func=lambda i: f'{rag[i].get("query_id")} · {rag[i].get("question","")[:90]}')
    item=rag[idx]
    st.write(f'**Status:** {item.get("status")} · **Confidence:** {item.get("confidence")}')
    st.markdown(item.get("answer",""))
    st.caption("These are historical outputs generated in the original experiment. The application does not call Groq or regenerate answers.")

elif page == "Methodology":
    st.subheader("Pipeline and experimental protocol")
    st.markdown("""
1. **Candidate retrieval:** BM25 and five dense bi-encoders (MiniLM, MPNet, E5, BGE, GTE).
2. **Dense ensemble and hybrid fusion:** Reciprocal Rank Fusion with a tuned lexical weight.
3. **Fine-tuning:** BGE bi-encoder trained with MultipleNegativesRankingLoss; cross-fitting creates out-of-fold training scores.
4. **Reranking:** pretrained and fine-tuned cross-encoders applied to a top-50 candidate pool.
5. **Stance-aware ranking:** LambdaMART combines 27 candidate features, including NLI stance signals, in SALTR.
6. **Confidence-aware RAG:** a logistic-regression confidence model selects answer, qualified answer, or abstention; generation cites retrieved abstracts.
""")
    st.markdown("### Important interpretation")
    st.warning("The LTR + cross-encoder system achieved the highest reported test nDCG@10 (0.8494). SALTR achieved 0.8416 and the highest Recall@5 (0.8882) and Recall@10 (0.9436). Do not describe SALTR as the best system on every metric.")
    st.markdown("### Reproduction requirements")
    st.write("The original notebook downloads SciFact through BEIR and trains/rebuilds the retrieval stack. Model weights and a complete local SciFact corpus were not included in the uploaded archive. Reproduction therefore requires the notebook's model downloads, training dependencies, and compute.")
    st.markdown("### Safety and scope")
    st.write("This is a scientific-literature retrieval and claim-evidence research prototype. It is not a medical device, does not provide patient-specific advice, and does not establish clinical truth. Retrieval relevance and LLM-judge scores are imperfect proxies for evidence quality.")

