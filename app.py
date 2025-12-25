import nltk
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import sent_tokenize

nltk.download("punkt")
nltk.download("punkt_tab")


@st.cache_resource(show_spinner=False)
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


model = load_model()


def calculate_agreement(answer1, answer2):
    sents1 = sent_tokenize(answer1)
    sents2 = sent_tokenize(answer2)

    if not sents1 or not sents2:
        return 0.0

    emb1 = model.encode(sents1)
    emb2 = model.encode(sents2)
    similarity_matrix = cosine_similarity(emb1, emb2)

    matched = 0
    for row in similarity_matrix:
        if max(row) >= 0.75:
            matched += 1

    agreement_ratio = matched / max(len(sents1), 1)
    return round(agreement_ratio * 100, 2)


def confidence_label(score):
    if score >= 70:
        return "High"
    elif score >= 40:
        return "Medium"
    else:
        return "Low"


def main():
    st.set_page_config(
        page_title="AI Answer Comparator",
        page_icon="📊",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        .main > div {
            padding-top: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("AI Answer Comparator")
    st.caption(
        "Paste the same question and answers from different AIs to see how much they agree."
    )

    with st.container():
        question = st.text_area(
            "Question",
            placeholder="Enter the question you asked the AIs",
            height=80,
        )

        col1, col2 = st.columns(2)
        with col1:
            answer1 = st.text_area(
                "Answer from AI #1",
                placeholder="Paste the full answer from the first AI here",
                height=220,
            )
        with col2:
            answer2 = st.text_area(
                "Answer from AI #2",
                placeholder="Paste the full answer from the second AI here",
                height=220,
            )

    compare_clicked = st.button("Compare Answers", type="primary")

    if compare_clicked:
        if not answer1.strip() or not answer2.strip():
            st.warning("Please provide both answers before comparing.")
            return

        with st.spinner("Calculating agreement between answers..."):
            score = calculate_agreement(answer1, answer2)
            confidence = confidence_label(score)

        st.subheader("Result")
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Agreement", f"{score}%")
        with col_b:
            st.metric("Confidence Level", confidence)

        st.progress(int(score) if score <= 100 else 100)

        with st.expander("Details"):
            st.write(
                "The agreement score is computed by comparing sentence-level embeddings \n"
                "of both answers using a transformer model (all-MiniLM-L6-v2). A higher score \n"
                "indicates that more sentences from the first answer have a close semantic match \n"
                "in the second answer."
            )


if __name__ == "__main__":
    main()
