from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel
from classifier import classify_ticket, load_metrics, load_model

app = FastAPI(
    title="TicketSort AI API",
    description="Automated customer support ticket classification & triage API.",
    version="1.0.0",
)

STATIC_INDEX = Path("static/index.html")

DEPARTMENT_MAP = {
    "Billing": "Billing Team",
    "Technical": "Tech Support",
    "Delivery": "Logistics & Delivery",
    "General": "General Support",
}
PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}

_pipeline_cache = None
_ticket_queue: list[dict] = []
_next_id = 1001


class TicketRequest(BaseModel):
    customer_name: str = "Anonymous Customer"
    message: str
    confidence_threshold: float = 0.45


def get_pipeline():
    global _pipeline_cache
    if _pipeline_cache is None:
        _pipeline_cache = load_model()
    return _pipeline_cache


def create_triaged_ticket(customer_name: str, message: str, threshold: float = 0.45) -> dict:
    global _next_id
    pred = classify_ticket(
        message, pipeline=get_pipeline(), confidence_threshold=threshold
    )
    ticket = {
        "ticket_id": f"#{_next_id}",
        "customer_name": customer_name.strip() or "Anonymous Customer",
        "message": pred.text,
        "category": pred.category,
        "department": DEPARTMENT_MAP.get(pred.category, pred.category),
        "priority": pred.priority,
        "priority_reason": pred.priority_reason,
        "confidence": round(pred.confidence * 100, 1),
        "needs_human_review": pred.needs_human_review,
        "top_keywords": pred.top_keywords,
    }
    _next_id += 1
    return ticket


def seed_initial_tickets() -> None:
    if _ticket_queue:
        return
    starters = [
        ("Adaeze Okafor", "I was charged twice on my credit card for my monthly plan!"),
        ("Daniel Mensah", "The mobile app crashes with a 500 error on checkout."),
        ("Chloe Bennett", "My parcel says delivered on tracking but nothing arrived."),
        ("Samuel Adeyemi", "Do you offer onboarding training for a team of 20?"),
    ]
    for name, msg in starters:
        _ticket_queue.append(create_triaged_ticket(name, msg))


@app.on_event("startup")
def startup_event():
    get_pipeline()
    seed_initial_tickets()


@app.get("/")
def serve_frontend():
    """Serve the custom HTML/CSS/JS support portal & agent inbox."""
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=404, detail="Frontend file static/index.html not found.")
    return FileResponse(STATIC_INDEX)


@app.get("/api/tickets")
def list_tickets(
    department: str = Query(default="All"),
    priority: str = Query(default="All"),
):
    """Return triaged tickets sorted by priority, plus inbox summary counts."""
    seed_initial_tickets()
    sorted_tickets = sorted(
        _ticket_queue, key=lambda t: PRIORITY_ORDER.get(t["priority"], 99)
    )

    filtered = sorted_tickets
    if department != "All":
        filtered = [t for t in filtered if t["department"] == department]
    if priority != "All":
        filtered = [t for t in filtered if t["priority"] == priority]

    summary = {
        "total": len(_ticket_queue),
        "high_priority": sum(1 for t in _ticket_queue if t["priority"] == "High"),
        "needs_review": sum(1 for t in _ticket_queue if t["needs_human_review"]),
    }
    return {"summary": summary, "tickets": filtered}


@app.post("/api/tickets", status_code=201)
def submit_ticket(payload: TicketRequest):
    """Accept a new customer ticket, classify it with ML, and add it to the inbox."""
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="Ticket message cannot be empty.")

    ticket = create_triaged_ticket(
        payload.customer_name,
        payload.message,
        threshold=payload.confidence_threshold,
    )
    _ticket_queue.append(ticket)
    return ticket


@app.get("/api/metrics")
def get_model_metrics():
    """Return saved ML evaluation metrics (optional dev endpoint)."""
    metrics = load_metrics()
    if metrics is None:
        raise HTTPException(status_code=404, detail="metrics.json not found.")
    return metrics