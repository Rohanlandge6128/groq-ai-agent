import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

# 1. Load local .env variables and configure page
load_dotenv()
st.set_page_config(page_title="Groq AI Agent", page_icon="⚡")
st.title("⚡ AI Assistant")

# 2. Fetch API key from local .env OR Streamlit Cloud Secrets
api_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")

if not api_key:
    st.error("Missing GROQ_API_KEY. Add it to your .env file locally or Streamlit Secrets in the cloud.")
    st.stop()

client = Groq(api_key=api_key)

# 3. Store conversation history in session_state so it persists across reruns
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": "You are a helpful, concise AI assistant."}
    ]

# 4. Display existing chat history (skipping the system prompt)
for msg in st.session_state.messages:
    if msg["role"] != "system":
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# 5. Helper generator to yield text chunks from Groq's stream
def stream_generator(stream):
    for chunk in stream:
        content = chunk.choices[0].delta.content
        if content:
            yield content

# 6. Handle new user input
if user_input := st.chat_input("Ask me anything..."):
    # Add and display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Call Groq with streaming enabled and render live
    with st.chat_message("assistant"):
        try:
            stream = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=st.session_state.messages,
                stream=True,
            )
            # st.write_stream renders chunks live AND returns the complete string!
            full_reply = st.write_stream(stream_generator(stream))
            st.session_state.messages.append({"role": "assistant", "content": full_reply})
        except Exception as e:
            st.error(f"Error: {e}")
