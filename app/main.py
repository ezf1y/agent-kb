from fastapi import FastAPI

app = FastAPI(title="agent-kb")


@app.get("/health")
def health():
    return {"status": "ok", "service": "agent-kb"}
