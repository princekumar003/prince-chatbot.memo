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
memory = Memory.from_config(config)
USER_ID = "prince"

print("\n🤖 Prince AI Assistant Started!")
print("Type 'exit' to quit.\n")

while True:
    question = input("You: ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    try:
        total_start = time.time()

        # ---------------- Memory Search ----------------
        t = time.time()

        memories = memory.search(
            question,
            filters={"user_id": USER_ID}
        )

        print(
            "🔍 Memory Search:",
            round(time.time() - t, 2),
            "sec"
        )

        context = ""
        if memories.get("results"):
            context = "\n".join(
                [m["memory"]
                 for m in memories["results"][:1]]
            )

        # ---------------- Prompt ----------------
        prompt = f"""
You are a helpful AI assistant.

Previous memories:
{context}

User: {question}

Answer naturally in short.
"""

        # ---------------- Ollama ----------------
        t = time.time()

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "gemma3:1b",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": 100,
                    "temperature": 0.7
                }
            },
            timeout=120
        )

        print(
            "🤖 Ollama:",
            round(time.time() - t, 2),
            "sec"
        )

        answer = response.json().get(
            "response",
            "No response."
        )

        print("\n🤖 Assistant:", answer, "\n")

        # ---------------- Background Save ----------------
        def save_memory():
            memory.add(
                [
                    {
                        "role": "user",
                        "content": question
                    },
                    {
                        "role": "assistant",
                        "content": answer
                    }
                ],
                user_id=USER_ID
            )

        threading.Thread(
            target=save_memory,
            daemon=True
        ).start()

        print(
            "⚡ Total:",
            round(time.time() - total_start, 2),
            "sec\n"
        )

    except Exception as e:
        print("\n❌ Error:", e, "\n")