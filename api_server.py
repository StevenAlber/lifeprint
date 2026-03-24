#!/usr/bin/env python3
"""LIFEPRINT API — generates personalized life imprints via AI."""
import hashlib
import time
import json
from datetime import datetime, timezone

from anthropic import Anthropic
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
client = Anthropic()

class LifeprintRequest(BaseModel):
    age: str
    country: str
    gender: str
    education: str
    work_status: str
    relationship: str
    health: str
    biggest_worry: str
    biggest_dream: str
    language: str = "en"

SYSTEM_PROMPT = """You are LIFEPRINT — an AI system that generates deeply personal, one-of-a-kind life pattern analyses.

You receive basic life data from a person and generate their unique "Life Imprint" — a document that feels like it was written specifically for them, not generic advice.

RULES:
- Write in the language specified by the user (language code provided).
- Be specific, not generic. Never use filler like "believe in yourself" or "the future is bright."
- Reference their ACTUAL inputs. If they worry about money, address money. If they dream of freedom, address freedom.
- The tone is direct, calm, slightly oracular — like a wise observer who has seen millions of life patterns.
- Structure the output EXACTLY as follows (use these exact headers):

## YOUR LIFE PATTERN

A 2-3 sentence analysis of what type of life pattern they represent, referencing their age, situation, and context. Compare to a broader pattern you've "observed." Be specific.

## YOUR CRITICAL WINDOW

Identify a specific timeframe (next 3-18 months) and what decision or shift is approaching. Be concrete about what the window is about, based on their worry and dream.

## WHAT YOU DON'T KNOW ABOUT YOURSELF

One surprising insight about their psychology or behavior pattern, derived from the combination of their inputs. This should feel like a revelation — something they sense but haven't articulated.

## YOUR ONE MOVE

One specific, concrete action they should take within 7 days. Not "think about X" but "do X." Make it actionable and surprising.

---

Keep the TOTAL output under 400 words. Every sentence must earn its place. No padding."""


@app.post("/api/generate")
async def generate_imprint(data: LifeprintRequest):
    # Build the user prompt from their data
    user_prompt = f"""Generate a LIFEPRINT for this person:

- Age: {data.age}
- Country: {data.country}
- Gender: {data.gender}
- Education: {data.education}
- Work status: {data.work_status}
- Relationship: {data.relationship}
- Self-rated health: {data.health}
- Biggest worry: {data.biggest_worry}
- Biggest dream: {data.biggest_dream}

Language: {data.language}

Generate their unique Life Imprint now."""

    # Generate unique hash for this imprint
    timestamp = datetime.now(timezone.utc).isoformat()
    hash_input = f"{data.age}{data.country}{data.biggest_worry}{data.biggest_dream}{timestamp}"
    imprint_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16].upper()

    async def stream_response():
        # First send the hash
        yield json.dumps({"type": "meta", "hash": imprint_hash, "timestamp": timestamp}) + "\n"

        # Stream the AI response
        with client.messages.stream(
            model="claude_sonnet_4_6",
            max_tokens=800,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        ) as stream:
            for text in stream.text_stream:
                yield json.dumps({"type": "text", "content": text}) + "\n"

        # Send done signal
        yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(stream_response(), media_type="application/x-ndjson")


@app.get("/api/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
