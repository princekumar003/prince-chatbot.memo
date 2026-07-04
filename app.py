import streamlit as st
from mem0 import Memory
import requests
import time
import threading

# ---------------- CONFIG ----------------
config = {
    "llm": {
        "provider": "ollama",
        "config": {
            "model": "qwen2.5:1.5b",
            "ollama_base_url": "http://localhost:11434"
        }
    },
    "embedder": {
        "provider": "huggingface",
        "config": {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dims": 384
        }
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "path": "./prince_qdrant",
            "collection_name": "prince_memory",
            "embedding_model_dims": 384
        }
    }
}

# ---------------- MEM0 ----------------
@st.cache_resource
def load_memory():
    return Memory.from_config(config)

memory = load_memory()
USER_ID = "prince"

# ---------------- UI ----------------
st.set_page_config(
    page_title="Prince AI Assistant",
    page_icon="🤖"
)

st.title("🤖 Prince AI Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Show old messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# User input
prompt = st.chat_input("Ask anything...")

if prompt:
    # User message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):
        st.write(prompt)

    try:
        total_start = time.time()

        # ---------------- Memory Search ----------------
        t = time.time()

        memories = memory.search(
            prompt,
            filters={"user_id": USER_ID}
        )

        memory_time = round(
            time.time() - t,
            2
        )

        context = ""
        if memories.get("results"):
            context = "\n".join(
                [
                    m["memory"]
                    for m in memories["results"][:1]
                ]
            )

        # ---------------- Prompt ----------------
        final_prompt = f"""
You are a helpful AI assistant.

Relevant memory:
{context}

User: {prompt}

Answer naturally and briefly.
"""

        # ---------------- Ollama ----------------
        t = time.time()

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "gemma3:1b",
                "prompt": final_prompt,
                "stream": False,
                "options": {
                    "num_predict": 80,
                    "temperature": 0.5,
                    "num_ctx": 1024,
                    "num_gpu": 999
                }
            },
            timeout=120
        )

        ollama_time = round(
            time.time() - t,
            2
        )

        answer = response.json().get(
            "response",
            "No response."
        )

        # ---------------- Assistant ----------------
        with st.chat_message("assistant"):
            st.write(answer)

            st.caption(
                f"🔍 Memory: {memory_time}s | "
                f"🤖 Ollama: {ollama_time}s | "
                f"⚡ Total: "
                f"{round(time.time()-total_start,2)}s"
            )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        # ---------------- Background Save ----------------
        def save_memory():
            try:
                memory.add(
                    [
                        {
                            "role": "user",
                            "content": prompt
                        },
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    ],
                    user_id=USER_ID
                )
            except Exception:
                pass

        threading.Thread(
            target=save_memory,
            daemon=True
        ).start()

    except Exception as e:
        st.error(f"❌ Error: {e}")