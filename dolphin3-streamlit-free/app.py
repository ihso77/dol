import streamlit as st
from huggingface_hub import InferenceClient
import os

MODEL_ID = "NousResearch/Hermes-3-Llama-3.1-8B"

st.set_page_config(page_title="Hermes 3 Uncensored Chat", page_icon="🤖", layout="wide")

st.title("🤖 Hermes 3 — Chat غير مقيد")
st.caption("مدعوم عبر Hugging Face Inference API — NousResearch Hermes-3-Llama-3.1-8B")

hf_token = None
if hasattr(st, "secrets") and "HF_TOKEN" in st.secrets:
    hf_token = st.secrets["HF_TOKEN"]
if not hf_token:
    hf_token = os.getenv("HF_TOKEN")

if "messages" not in st.session_state:
    st.session_state.messages = []

if not hf_token:
    st.warning("⚠️ يرجى إضافة `HF_TOKEN` في إعدادات Secrets على Streamlit Cloud لتشغيل الدردشة.")
    st.stop()

client = InferenceClient(model=MODEL_ID, token=hf_token)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("اكتب رسالتك هنا..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    messages = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    def stream_gen(stream):
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            yield delta

    with st.chat_message("assistant"):
        try:
            stream = client.chat_completion(
                messages=messages,
                temperature=0.7,
                max_tokens=1024,
                stream=True,
            )
            response = st.write_stream(stream_gen(stream))
        except Exception as e:
            response = f"❌ حدث خطأ: {e}"
            st.error(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
