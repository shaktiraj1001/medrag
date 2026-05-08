"""
frontend/app.py
----------------
Streamlit UI for MedRAG.

Features:
  - Upload clinical PDFs or paste text
  - Ask natural-language questions
  - View LLM answer with source citations
  - Drug interaction alerts (colour-coded by severity)
  - Index stats in sidebar

Run with:
  streamlit run frontend/app.py
"""

import streamlit as st
import requests
import json

API_BASE = "http://localhost:8000"

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MedRAG — Clinical Document Intelligence",
    page_icon="🏥",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.alert-high     { background:#fee2e2; border-left:4px solid #dc2626;
                  padding:10px; border-radius:4px; margin:6px 0; }
.alert-moderate { background:#fef3c7; border-left:4px solid #d97706;
                  padding:10px; border-radius:4px; margin:6px 0; }
.alert-low      { background:#d1fae5; border-left:4px solid #059669;
                  padding:10px; border-radius:4px; margin:6px 0; }
.source-tag     { background:#e0e7ff; color:#3730a3; padding:2px 8px;
                  border-radius:12px; font-size:0.8em; margin:2px; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🏥 MedRAG — Clinical Document Intelligence")
st.caption("Upload clinical notes or PDFs, ask questions, get grounded answers with drug interaction alerts.")

# ── Sidebar: document management ───────────────────────────────────────────────
with st.sidebar:
    st.header("📂 Document Management")

    # Upload file
    uploaded_file = st.file_uploader(
        "Upload clinical note (PDF or TXT)",
        type=["pdf", "txt"],
    )
    if uploaded_file and st.button("Ingest File"):
        with st.spinner("Ingesting..."):
            resp = requests.post(
                f"{API_BASE}/upload",
                files={"file": (uploaded_file.name, uploaded_file.getvalue())},
            )
        if resp.status_code == 200:
            data = resp.json()
            st.success(f"✅ {data['chunks']} chunks ingested from {data['filename']}")
        else:
            st.error(f"Error: {resp.text}")

    st.divider()

    # Paste text
    with st.expander("Paste text directly"):
        pasted = st.text_area("Clinical note text", height=150)
        src_name = st.text_input("Source name", value="pasted_note")
        if st.button("Ingest Text"):
            if pasted.strip():
                resp = requests.post(
                    f"{API_BASE}/upload-text",
                    json={"text": pasted, "source_name": src_name},
                )
                if resp.status_code == 200:
                    st.success(f"✅ {resp.json()['chunks']} chunks ingested.")
                else:
                    st.error(resp.text)

    st.divider()

    # Index stats
    if st.button("📊 Refresh Stats"):
        resp = requests.get(f"{API_BASE}/stats")
        if resp.status_code == 200:
            stats = resp.json()
            st.metric("Total Chunks", stats["total_chunks"])
            st.metric("Documents", len(stats["unique_sources"]))
            if stats["unique_sources"]:
                st.write("**Sources:**")
                for s in stats["unique_sources"]:
                    st.markdown(f"- `{s}`")

    # Quick load sample data
    if st.button("⚡ Load Sample Clinical Notes"):
        try:
            with open("data/sample_clinical_notes.txt", "r") as f:
                sample_text = f.read()
            resp = requests.post(
                f"{API_BASE}/upload-text",
                json={"text": sample_text, "source_name": "sample_clinical_notes.txt"},
            )
            if resp.status_code == 200:
                st.success(f"✅ Sample notes loaded: {resp.json()['chunks']} chunks")
        except FileNotFoundError:
            st.error("Sample file not found. Run from project root.")

    st.divider()
    if st.button("🗑️ Reset Index"):
        requests.post(f"{API_BASE}/reset")
        st.success("Index cleared.")

# ── Main: Q&A interface ────────────────────────────────────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("💬 Ask a Clinical Question")

    # Sample questions
    sample_qs = [
        "What medications is patient SYN-001 on and are there any interactions?",
        "What caused the digoxin toxicity in the second patient?",
        "Explain the serotonin syndrome case and what drugs caused it.",
        "Which patients have high-severity drug interactions?",
        "What is the plan for the atrial fibrillation patient?",
    ]
    selected_q = st.selectbox("Try a sample question:", ["-- type your own --"] + sample_qs)

    question = st.text_input(
        "Your question:",
        value="" if selected_q == "-- type your own --" else selected_q,
        placeholder="e.g. What are the drug interactions for this patient?",
    )

    if st.button("🔍 Ask", type="primary") and question.strip():
        with st.spinner("Retrieving and generating answer..."):
            resp = requests.post(f"{API_BASE}/query", json={"question": question})

        if resp.status_code == 200:
            result = resp.json()

            # Answer
            st.markdown("### 📋 Answer")
            st.markdown(result["answer"])

            # Sources
            if result["sources"]:
                st.markdown("**Sources:**")
                for src in result["sources"]:
                    st.markdown(
                        f'<span class="source-tag">📄 {src}</span>',
                        unsafe_allow_html=True,
                    )

            st.caption(f"Retrieved {result['chunks_used']} chunks from index.")

        else:
            st.error(f"API error: {resp.text}")

with col2:
    st.subheader("⚠️ Drug Interaction Alerts")
    st.caption("Automatically detected from retrieved context")

    if st.button("🔬 Standalone Drug Check"):
        check_text = st.session_state.get("drug_check_text", "")
        if check_text:
            resp = requests.post(f"{API_BASE}/drug-check", json={"text": check_text})
            if resp.status_code == 200:
                _display_alerts(resp.json()["alerts"])

    # Display alerts from last query
    if "last_alerts" in st.session_state and st.session_state.last_alerts:
        alerts = st.session_state.last_alerts
        high   = [a for a in alerts if a["severity"] == "HIGH"]
        mod    = [a for a in alerts if a["severity"] == "MODERATE"]

        if high:
            for a in high:
                st.markdown(
                    f'<div class="alert-high">'
                    f'<strong>🔴 HIGH: {a["drug_a"].title()} + {a["drug_b"].title()}</strong><br>'
                    f'{a["description"]}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        if mod:
            for a in mod:
                st.markdown(
                    f'<div class="alert-moderate">'
                    f'<strong>🟡 MODERATE: {a["drug_a"].title()} + {a["drug_b"].title()}</strong><br>'
                    f'{a["description"]}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        if not high and not mod:
            st.success("✅ No high/moderate interactions detected in retrieved context.")
    else:
        st.info("Ask a question to see drug interaction alerts from the retrieved context.")

# ── Standalone drug check ──────────────────────────────────────────────────────
st.divider()
st.subheader("🧪 Standalone Drug Interaction Checker")
st.caption("Paste any medication list or clinical note to check for interactions")

drug_text = st.text_area(
    "Paste medication list or clinical note:",
    placeholder="e.g. Patient on warfarin 5mg, ibuprofen 400mg, furosemide 40mg...",
    height=100,
)

if st.button("Check Interactions") and drug_text.strip():
    resp = requests.post(f"{API_BASE}/drug-check", json={"text": drug_text})
    if resp.status_code == 200:
        data   = resp.json()
        alerts = data["alerts"]
        if not alerts:
            st.success("✅ No known interactions detected in the provided text.")
        else:
            st.warning(f"⚠️ Found {len(alerts)} interaction(s) — {data['high_count']} HIGH severity")
            for a in alerts:
                css_class = f"alert-{a['severity'].lower()}"
                icon      = "🔴" if a["severity"] == "HIGH" else "🟡"
                st.markdown(
                    f'<div class="{css_class}">'
                    f'<strong>{icon} {a["severity"]}: {a["drug_a"].title()} + {a["drug_b"].title()}</strong><br>'
                    f'{a["description"]}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
    else:
        st.error(resp.text)
