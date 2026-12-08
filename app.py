import streamlit as st
from rag import ask

st.set_page_config(page_title="Legal Advisory Chatbot", page_icon="⚖️")
st.title("⚖️ Legal Advisory Chatbot")
st.caption("Answers are based on the Constitution of India, the Consumer Protection Act, 2019 and the Information Technology Act, 2000.")

if "history" not in st.session_state:
    st.session_state.history = []

for role, msg in st.session_state.history:
    with st.chat_message(role):
        st.markdown(msg)

q = st.chat_input("Ask a legal question...")
if q:
    st.session_state.history.append(("user", q))
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        with st.spinner("Searching legal documents..."):
            ans, _ = ask(q)
        st.markdown(ans)
    st.session_state.history.append(("assistant", ans))

st.caption("This is general legal information, not a substitute for advice from a qualified lawyer. For urgent help, call 112.")