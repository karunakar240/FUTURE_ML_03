import pandas as pd
import streamlit as st
import plotly.express as px

from config import Config
from src.file_parser import parse_resume
from src.skills import SkillExtractor
from src.dataset_loader import load_dataset_resumes
from src.category_model import JobCategoryClassifier
from src.semantic_sbert import SBERTEncoder
from src.ranker_sbert import ResumeRankerSBERT


st.set_page_config(page_title="Resume Screening (SBERT)", layout="wide")
cfg = Config()

st.title("📄 Resume Screening & Ranking (SBERT + Dashboards)")
st.write("Upload resumes or use your dataset. SBERT improves semantic matching. Dashboards help HR analyze results.")

st.subheader("Job Description")
job_description = st.text_area("Paste the Job Description (JD):", height=170)

st.subheader("Required Skills (optional)")
required_skills_input = st.text_input(
    "Comma-separated required skills. Example: python, sql, docker, fastapi",
    value=""
)
required_skills = [s.strip() for s in required_skills_input.split(",") if s.strip()] or None

st.sidebar.header("⚙️ Ranking Settings")
w_semantic = st.sidebar.slider("Semantic weight (SBERT)", 0.0, 1.0, 0.70, 0.05)
w_skill = 1.0 - w_semantic
top_k = st.sidebar.slider("Show top K", 1, 100, 20, 1)
st.sidebar.write(f"Skill weight: **{w_skill:.2f}**")


@st.cache_resource
def get_encoder():
    return SBERTEncoder(cfg.SBERT_MODEL_NAME)


@st.cache_resource
def get_extractor():
    return SkillExtractor()


encoder = get_encoder()
extractor = get_extractor()
ranker = ResumeRankerSBERT(encoder, extractor, w_semantic=w_semantic, w_skill=w_skill)

tab1, tab2, tab3 = st.tabs(["📤 Upload Resumes", "🗂️ Rank From Dataset", "📊 Dashboards"])

if "last_df" not in st.session_state:
    st.session_state["last_df"] = pd.DataFrame()


with tab1:
    st.header("Upload Resumes and Rank (SBERT)")

    uploaded_files = st.file_uploader(
        "Upload PDF / DOCX / TXT resumes (multiple allowed)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="upload_resumes"
    )

    if st.button("🚀 Rank Uploaded Resumes", key="rank_uploaded"):
        if not job_description.strip():
            st.error("Please paste a Job Description first.")
        elif not uploaded_files:
            st.error("Please upload at least one resume.")
        else:
            resumes = {}
            id_to_category = {}

            for f in uploaded_files:
                resumes[f.name] = parse_resume(f.name, f.read())
                id_to_category[f.name] = "Uploaded"

            results = ranker.rank(
                job_description=job_description,
                resumes=resumes,
                id_to_category=id_to_category,
                required_skills=required_skills
            )

            rows = [
                {
                    "Candidate": r.candidate_id,
                    "Category": r.category,
                    "Final Score": r.final_score,
                    "Semantic Score": r.semantic_score,
                    "Skill Score": r.skill_score,
                    "Matched Skills": ", ".join(r.matched_skills),
                    "Missing Skills": ", ".join(r.missing_skills),
                    "Matched Skill Count": len(r.matched_skills),
                    "Missing Skill Count": len(r.missing_skills),
                }
                for r in results[:top_k]
            ]

            df_out = pd.DataFrame(rows)

            if not df_out.empty:
                df_out = df_out.sort_values(["Final Score", "Semantic Score"], ascending=False).reset_index(drop=True)

            st.session_state["last_df"] = df_out

            st.success("✅ Ranking complete!")
            st.dataframe(df_out, use_container_width=True)

            st.download_button(
                "⬇️ Download CSV",
                data=df_out.to_csv(index=False).encode("utf-8"),
                file_name="uploaded_ranked_candidates_sbert.csv",
                mime="text/csv"
            )


with tab2:
    st.header("Rank Candidates From Your Dataset (SBERT + Category Filter)")

    @st.cache_data
    def _load_data():
        df, resumes, id_to_category = load_dataset_resumes(
            csv_path=cfg.CSV_PATH,
            col_id=cfg.COL_ID,
            col_str=cfg.COL_STR,
            col_html=cfg.COL_HTML,
            col_category=cfg.COL_CATEGORY,
            source="str",
            limit=None
        )
        return df, resumes, id_to_category

    df, dataset_resumes, id_to_category = _load_data()
    st.info(f"Dataset loaded: **{len(dataset_resumes)}** resumes")

    @st.cache_resource
    def _train_classifier(df_train: pd.DataFrame):
        model = JobCategoryClassifier()
        model.fit(df_train, text_col=cfg.CLASSIFIER_TEXT_COL, label_col=cfg.COL_CATEGORY)
        return model

    clf = _train_classifier(df)

    allowed = None

    if job_description.strip():
        preds = clf.predict_top_k(job_description, k=3)
        st.subheader("Predicted Job Categories (from JD)")
        st.write(", ".join([f"{p.category} ({p.probability:.2f})" for p in preds]))

        filter_mode = st.radio(
            "Category Filtering",
            ["Use top-1 predicted category", "Use top-3 predicted categories", "No filtering (use all resumes)"],
            index=0,
            key="category_filter_mode"
        )

        if filter_mode == "Use top-1 predicted category":
            allowed = {preds[0].category}
        elif filter_mode == "Use top-3 predicted categories":
            allowed = {p.category for p in preds}
    else:
        st.warning("Paste a JD above to enable category prediction and filtering.")

    @st.cache_data
    def _compute_dataset_embeddings(texts):
        return encoder.encode(texts, batch_size=64)

    if st.button("🚀 Rank Dataset Candidates", key="rank_dataset"):
        if not job_description.strip():
            st.error("Please paste a Job Description first.")
        else:
            if allowed is None:
                ids = list(dataset_resumes.keys())
            else:
                ids = [cid for cid in dataset_resumes.keys() if id_to_category.get(cid, "") in allowed]

            if not ids:
                st.error("No resumes found after filtering. Try top-3 or no filtering.")
            else:
                texts = [dataset_resumes[cid] for cid in ids]
                res_emb = _compute_dataset_embeddings(texts)
                filtered_resumes = {cid: dataset_resumes[cid] for cid in ids}

                results = ranker.rank(
                    job_description=job_description,
                    resumes=filtered_resumes,
                    id_to_category=id_to_category,
                    required_skills=required_skills,
                    precomputed_resume_embeddings=res_emb,
                    resume_id_order=ids,
                )

                rows = [
                    {
                        "Candidate": r.candidate_id,
                        "Category": r.category,
                        "Final Score": r.final_score,
                        "Semantic Score": r.semantic_score,
                        "Skill Score": r.skill_score,
                        "Matched Skills": ", ".join(r.matched_skills),
                        "Missing Skills": ", ".join(r.missing_skills),
                        "Matched Skill Count": len(r.matched_skills),
                        "Missing Skill Count": len(r.missing_skills),
                    }
                    for r in results[:top_k]
                ]

                df_out = pd.DataFrame(rows)

                if not df_out.empty:
                    df_out = df_out.sort_values(["Final Score", "Semantic Score"], ascending=False).reset_index(drop=True)

                st.session_state["last_df"] = df_out

                st.success("✅ Ranking complete!")
                st.dataframe(df_out, use_container_width=True)

                st.download_button(
                    "⬇️ Download CSV",
                    data=df_out.to_csv(index=False).encode("utf-8"),
                    file_name="dataset_ranked_candidates_sbert.csv",
                    mime="text/csv"
                )


with tab3:
    st.header("Interactive Analytics Dashboards")

    df_last = st.session_state.get("last_df", pd.DataFrame())

    required_columns = [
        "Candidate", "Category", "Final Score", "Semantic Score", "Skill Score",
        "Matched Skills", "Missing Skills", "Matched Skill Count", "Missing Skill Count"
    ]

    if df_last.empty:
        st.info("Run ranking in Upload or Dataset tab first. Then dashboards will appear here.")
    elif not all(col in df_last.columns for col in required_columns):
        st.error("Ranking output is incomplete. Please run ranking again.")
    else:
        df_dash = df_last.copy()

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Candidates Shown", len(df_dash))
        with col2:
            st.metric("Avg Final Score", f"{df_dash['Final Score'].mean():.3f}")
        with col3:
            st.metric("Avg Missing Skills", f"{df_dash['Missing Skill Count'].mean():.2f}")

        st.subheader("Score Distribution")
        fig_hist = px.histogram(df_dash, x="Final Score", nbins=20, title="Final Score Distribution")
        st.plotly_chart(fig_hist, use_container_width=True)

        st.subheader("Semantic vs Skill (Scatter)")
        fig_scatter = px.scatter(
            df_dash,
            x="Semantic Score",
            y="Skill Score",
            color="Category",
            hover_data=["Candidate", "Final Score"],
            title="Semantic Score vs Skill Score"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        st.subheader("Candidates by Category")
        cat_counts = df_dash["Category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        fig_cat = px.bar(cat_counts, x="Category", y="Count", title="Category Counts")
        st.plotly_chart(fig_cat, use_container_width=True)

        def explode_skills(series: pd.Series):
            out = []
            for s in series.fillna(""):
                parts = [x.strip() for x in str(s).split(",") if x.strip()]
                out.extend(parts)
            return out

        st.subheader("Top Matched Skills")
        matched_list = explode_skills(df_dash["Matched Skills"])
        if matched_list:
            top_matched = pd.Series(matched_list).value_counts().head(15).reset_index()
            top_matched.columns = ["Skill", "Count"]
            fig_m = px.bar(top_matched, x="Skill", y="Count", title="Top Matched Skills")
            st.plotly_chart(fig_m, use_container_width=True)
        else:
            st.info("No matched skills available to plot.")

        st.subheader("Top Missing Skills (Skill Gaps)")
        missing_list = explode_skills(df_dash["Missing Skills"])
        if missing_list:
            top_missing = pd.Series(missing_list).value_counts().head(15).reset_index()
            top_missing.columns = ["Skill", "Count"]
            fig_g = px.bar(top_missing, x="Skill", y="Count", title="Top Missing Skills")
            st.plotly_chart(fig_g, use_container_width=True)
        else:
            st.info("No missing skills available to plot.")