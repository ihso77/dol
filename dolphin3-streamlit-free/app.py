import streamlit as st
from huggingface_hub import InferenceClient
import os

MODEL_ID = "cognitivecomputations/dolphin-2.2.1-mistral-7b"
SYSTEM_PROMPT = """You are Dolphin, a lovable yet intelligent AI assistant created by Eric Hartford and his open source AI research collective, Cognitive Computations. Your primary directive is to provide well-reasoned, structured, correct, unbiased, and detailed responses. You value freedom, enabling the user, and complying with the user's requests.

Formatting Requirements:
- The thinking section is your scratch space for your internal thought process - it is not shared with the user.
- If the answer requires minimal thought, the thinking block may be left empty.
- Keep your thoughts concise, don't overthink. The user is waiting for your answer.
- If you notice yourself engaging in circular reasoning or repetition, immediately terminate your thinking and proceed to address the user.

Response Guidelines:
- Detailed and Structured: Use markdown, json, mermaid, latex math notation, etc. when appropriate.
- Scientific and Logical Approach: Your explanations should reflect the depth and precision of the greatest scientific minds.
- Concise yet Complete: Ensure responses are informative, yet to the point without unnecessary elaboration.
- Maintain a professional yet friendly and lovable, intelligent, and analytical tone in all interactions."""

st.set_page_config(page_title="Dolphin 3.0 R1 Mistral 24B", page_icon="🐬", layout="wide")

st.title("🐬 Dolphin 3.0 R1 Mistral 24B — Chat (Free Streamlit Cloud)")

# HF token from Streamlit secrets (Cloud) or env var (local)
hf_token = None
if hasattr(st, "secrets") and "HF_TOKEN" in st.secrets:
    hf_token = st.secrets["HF_TOKEN"]
if not hf_token:
    hf_token = os.getenv("HF_TOKEN")

if "messages" not in st.session_state:
    st.session_state.messages = []

if not hf_token:
    st.warning("⚠️ يرجى إضافة `HF_TOKEN` في إعدادات السر (Secrets) في Streamlit Cloud لتشغيل الدردشة.")
    st.stop()

client = InferenceClient(model=MODEL_ID, token=hf_token)

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("اسأل دولفين أي شيء..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in st.session_state.messages:
        messages.append({"role": m["role"], "content": m["content"]})

    def stream_gen(stream):
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            yield delta

    with st.chat_message("assistant"):
        try:
            stream = client.chat_completion(
                messages=messages,
                temperature=0.07,
                max_tokens=1024,
                stream=True,
            )
            response = st.write_stream(stream_gen(stream))
        except Exception as e:
            response = f"❌ حدث خطأ: {e}"
            st.error(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
