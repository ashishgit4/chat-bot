"""Streamlit interface for the local prompt-based chatbot."""
import streamlit as st
from chatbot import MODEL_NAME, generate_response
from prompts import DEFAULT_MODE, SYSTEM_PROMPTS

st.set_page_config(page_title="Local AI Chatbot", page_icon="??", layout="centered")
st.markdown("""<style>
.stApp { background: #111318; color: #e8eaf0; }
[data-testid="stSidebar"] { background: #181b22; }
.stChatMessage { border: 1px solid #292e39; border-radius: 14px; }
.block-container { max-width: 900px; padding-top: 2rem; }
</style>""", unsafe_allow_html=True)
if "messages" not in st.session_state: st.session_state.messages = []
if "mode" not in st.session_state: st.session_state.mode = DEFAULT_MODE
with st.sidebar:
    st.title("?? Local Chatbot")
    st.caption("Runs a language model on your computer")
    modes = list(SYSTEM_PROMPTS)
    st.session_state.mode = st.selectbox("Response mode", modes, index=modes.index(st.session_state.mode))
    if st.button("? New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.markdown("**Model**")
    st.caption(MODEL_NAME)
    st.markdown("?? Ready ? Local inference")
    st.caption("The first response may take longer while the model loads.")
st.title("Ask me anything")
st.caption(f"{st.session_state.mode} ? Powered by {MODEL_NAME}")
if not st.session_state.messages:
    st.markdown("### What would you like to learn?")
    suggestions = ["What is artificial intelligence?", "Explain cloud computing with a real-life example.",
                   "What is the difference between SQL and NoSQL?", "Explain machine learning in simple language."]
    cols = st.columns(2)
    for i, suggestion in enumerate(suggestions):
        if cols[i % 2].button(suggestion, key=f"suggestion_{i}", use_container_width=True):
            st.session_state.pending_question = suggestion
            st.rerun()
for message in st.session_state.messages:
    with st.chat_message(message["role"]): st.markdown(message["content"])
pending = st.session_state.pop("pending_question", None)
question = st.chat_input("Send a message") or pending
if question:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        prior = st.session_state.messages.copy()
        st.session_state.messages.append({"role": "user", "content": question.strip()})
        with st.chat_message("user"): st.markdown(question.strip())
        with st.chat_message("assistant"):
            with st.spinner("Thinking? loading or running the local model"):
                try:
                    answer = generate_response(question, prior, st.session_state.mode)
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as error:
                    st.error(f"Could not generate a response: {error}")
                    st.info("Check internet access for the first model download, then try again.")
