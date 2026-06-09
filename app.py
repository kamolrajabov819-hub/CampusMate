import streamlit as st
import pandas as pd
from chatbot import AdvancedCampusMate

st.set_page_config(
    page_title="ZJUT CampusMate",
    layout="centered"
)

st.title("CampusMate")
st.caption("A local FAQ companion for Zhejiang University of Technology.")

st.markdown("""
**Developed by:**
* Yahya Moutalib / 312025710015
* Kabyl Nursultan / 312025710005
* Rajabov Kamoliddin / 312025724007
* Assil Mohamed harrazi / 312025710008
* Mammet / 312025710003
""")

@st.cache_resource
def initialize_bot():
    return AdvancedCampusMate('faq_dataset.csv')

with st.spinner("Loading database..."):
    try:
        chatbot = initialize_bot()
    except SystemExit:
        st.error("Could not load dataset. Make sure 'faq_dataset.csv' is in this directory.")
        st.stop()

tab1, tab2 = st.tabs(["Chat Assistant", "Browse All FAQs"])

with tab1:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hi there! Ask me anything about ZJUT campus life, housing, or facilities."}
        ]

    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f"**You:** {message['content']}")
        else:
            st.markdown(f"**CampusMate:** {message['content']}")

    if user_input := st.chat_input("Ask a question..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        response = chatbot.get_response(user_input)
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()

with tab2:
    st.subheader("Knowledge Base Directory")
    st.markdown("Search or look through the complete list of pre-configured campus answers.")

    df_display = pd.DataFrame({
        "Question": chatbot.questions,
        "Answer": chatbot.answers
    })

    st.dataframe(df_display, use_container_width=True, hide_index=True)
