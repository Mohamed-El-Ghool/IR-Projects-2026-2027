import html

import streamlit as st


@st.cache_resource(show_spinner=False)
def load_search_engine():
    from hybrid_search import load_semantic_components
    from keyword_search import build_bm25_index, load_chunks

    chunks = load_chunks()
    bm25 = build_bm25_index(chunks)
    model, collection = load_semantic_components()
    return chunks, bm25, model, collection


def main():
    st.set_page_config(
        page_title="مساعد المحاضرات",
        page_icon="📚",
        layout="centered",
    )
    st.markdown(
        """
        <style>
        .stApp { direction: rtl; }
        [data-testid="stMarkdownContainer"] { text-align: right; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("مساعد المحاضرات")
    st.write("اسأل سؤالًا عن المحاضرات، وسيبحث المساعد في محتواها ويعرض المصادر.")
    st.info("قد يستغرق التحميل الأول وقتًا لأن نماذج البحث والإجابة تُحمّل عند الحاجة.")

    with st.form("question_form"):
        question = st.text_area(
            "سؤالك",
            placeholder="اكتب سؤالك هنا...",
            height=100,
        )
        submitted = st.form_submit_button(
            "ابحث وأجب",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        question = question.strip()
        if not question:
            st.warning("اكتب سؤالًا أولًا.")
        else:
            from hybrid_search import (
                reciprocal_rank_fusion,
                semantic_search,
            )
            from keyword_search import keyword_search

            with st.spinner("جارٍ تحميل محرك البحث..."):
                chunks, bm25, model, collection = load_search_engine()

            with st.spinner("جارٍ البحث في المحاضرات..."):
                semantic_results = semantic_search(question, model, collection)
                keyword_results = keyword_search(question, bm25, chunks, top_k=10)
                hybrid_results = reciprocal_rank_fusion(
                    semantic_results,
                    keyword_results,
                    chunks,
                    top_k=5,
                )

            with st.spinner("جارٍ إنشاء الإجابة..."):
                from answer_generation import generate_answer

                result = generate_answer(question, hybrid_results)

            st.session_state["last_question"] = question
            st.session_state["last_result"] = result
            st.session_state["last_chunks"] = hybrid_results

    result = st.session_state.get("last_result")
    if result:
        st.subheader("الإجابة")
        st.markdown(
            '<div dir="auto" style="text-align: start; white-space: pre-wrap">'
            f'{html.escape(result["answer"])}</div>',
            unsafe_allow_html=True,
        )

        st.subheader("المصادر")
        if result["sources"]:
            for source in result["sources"]:
                st.markdown(f"- {source['source']} — صفحة {source['page']}")
        else:
            st.write("لم يتم العثور على مصادر مناسبة.")

        retrieved_chunks = st.session_state.get("last_chunks", [])
        if retrieved_chunks:
            with st.expander("عرض المقاطع المسترجعة"):
                for chunk in retrieved_chunks:
                    st.markdown(
                        f"**{chunk['source']} — صفحة {chunk['page']}**"
                    )
                    st.write(chunk["text"])


if __name__ == "__main__":
    main()
