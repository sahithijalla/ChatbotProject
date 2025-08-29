import streamlit as st
from openai import OpenAI
import os
import json

OPENROUTER_API_KEY = st.secrets["OPENROUTER_API_KEY"]

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

st.set_page_config(page_title="🧠 Mistral Chatbot", layout="centered")
st.title("🧠 Mistral Chatbot")


if "messages" not in st.session_state:
    st.session_state.messages = []


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


if prompt := st.chat_input("Type your message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)


    response = client.chat.completions.create(
        model="mistralai/mistral-7b-instruct",
        messages=st.session_state.messages,
        max_tokens=512
    )
    reply = response.choices[0].message.content

    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)


st.sidebar.header("⚙️ Options")

if st.sidebar.button("🧹 Clear Chat"):
    st.session_state.messages = []
    st.rerun()


if st.sidebar.download_button(
    label="📥 Export Chat",
    data=json.dumps(st.session_state.messages, indent=2),
    file_name="chat_history.json",
    mime="application/json"
):
    st.sidebar.success("Chat exported!")
