from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from rag_engine import answer_question
import uuid
from language_utils import enforce_language


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===============================
# SESSION MEMORY STORE
# ===============================
sessions = {}

@app.post("/chat")
def chat(data: dict):
    question = data["message"]
    session_id = data.get("session_id")
    history = data.get("history", [])

    # create session if not exists
    if not session_id:
        session_id = str(uuid.uuid4())
        sessions[session_id] = []

    if session_id not in sessions:
        sessions[session_id] = []

    # store user message
    sessions[session_id].append({"role": "user", "msg": question})

    # call your EXISTING model
    reply = answer_question(question, history)

    # force language match
    try:
        reply = enforce_language(question, reply)
    except Exception as exc:
        print("LANGUAGE ENFORCEMENT CRASHED:", exc)


    # store bot reply
    sessions[session_id].append({"role": "bot", "msg": reply})

    return {
        "reply": reply,
        "session_id": session_id,
        "history": sessions[session_id][-6:]  # send last few msgs
    }
