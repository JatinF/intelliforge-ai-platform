"""Architecture diagram definitions.

Writes docs/diagrams/sketch-*.svg. Edit the specs here, never the SVGs.
Output is deterministic (seeded jitter).
"""

from pathlib import Path

from sketch import write_all

OUT = Path(__file__).resolve().parent

DIAGRAMS = {
    "sketch-architecture": {
        "title": "IntelliForge: route one investigation by policy",
        "subtitle": "Why is SYN-PROC-ETCH-01 hot? The default path is a CPU mock. Dashed "
        "boxes are model slots that need a GPU or an API key.",
        "rows": [
            {
                "label": None,
                "chain": True,
                "boxes": [
                    ("eng", "Engineer", "bearer token", "white"),
                    ("api", "FastAPI /v1", "tenant copied from token", "blue"),
                    ("ret", "Tenant documents", "in-process store", "blue"),
                    ("graph", "Equipment graph walk", None, "blue"),
                ],
            },
            {
                "label": None,
                "boxes": [
                    ("router", "Policy router", "choose_route(policy)", "orange"),
                ],
            },
            {
                "label": "Policies (src/routing/policy.py)",
                "color": "orange",
                "boxes": [
                    ("q", "quality", "lora-local", "yellow"),
                    ("c", "cost", "baseline-local", "yellow"),
                    ("o", "open-weight", "vllm-qwen", "yellow"),
                    ("m", "commercial", "commercial-xai", "yellow"),
                ],
            },
            {
                "groups": [
                    {
                        "label": "Local heads (CPU)",
                        "color": "green",
                        "frac": 2,
                        "cols": 2,
                        "boxes": [
                            ("lora", "NumPy LoRA head", "rank 2 · seed 7", "green"),
                            ("base", "Unadapted linear head", "zero adapter", "green"),
                        ],
                    },
                    {
                        "label": "Model slots",
                        "color": "gray",
                        "frac": 2,
                        "fill": "white",
                        "dash": "6 5",
                        "cols": 2,
                        "boxes": [
                            ("vllm", "Qwen2.5-3B on vLLM", "weight load refused:\nno GPU here"),
                            ("xai", "grok-4.7 (x.ai)", "XAI_API_KEY unset"),
                        ],
                    },
                ]
            },
            {
                "groups": [
                    {
                        "label": "Tool and record",
                        "color": "green",
                        "frac": 2,
                        "chain": True,
                        "boxes": [
                            ("tool", "SciPy setpoint tool", "bounded scalar optimize", "green"),
                            ("aud", "Audit record", "evidence · model version\n"
                             "tokens · latency · cost", "yellow"),
                        ],
                    },
                    {
                        "label": "Slot outcome",
                        "color": "red",
                        "frac": 2,
                        "cols": 1,
                        "boxes": [
                            ("stop", "STOPPED", "completion_claimed false", "red"),
                        ],
                    },
                ]
            },
        ],
        "edges": [
            ("graph", "router", None),
            ("router", "q", None),
            ("router", "c", None),
            ("router", "o", None),
            ("router", "m", None),
            ("q", "lora", None),
            ("c", "base", None),
            ("o", "vllm", None),
            ("m", "xai", None),
            ("lora", "tool", None),
            ("base", "tool", None),
            ("vllm", "stop", None, {"dash": True}),
            ("xai", "stop", None, {"dash": True}),
        ],
        "notes": ["Decision: NO-GO until a GPU serving run and a hosted call are measured."],
    },
    "sketch-run-states": {
        "title": "Investigation and apply states",
        "subtitle": "Reader, engineer, approver. Apply waits for a different approver, and "
        "the tool reread must match.",
        "rows": [
            {"label": None, "boxes": [("run", "RUNNING", "investigation", "blue")]},
            {
                "label": None,
                "boxes": [
                    ("done", "COMPLETED", "diagnosis checks pass", "green"),
                    ("stop", "STOPPED", "head and document disagree,\nor remote slot unset",
                     "red"),
                    ("wait", "AWAITING_APPROVAL", "engineer requests apply", "yellow"),
                ],
            },
            {
                "label": None,
                "boxes": [
                    ("rej", "REJECTED", None, "red"),
                    ("exp", "EXPIRED", "past expiry", "gray"),
                    ("unv", "UNVERIFIED", "recomputed flow\ndoes not match", "red"),
                    ("app", "APPLIED", "different approver ·\ntool reread matches", "green"),
                ],
            },
        ],
        "edges": [
            ("run", "done", None), ("run", "stop", None),
            ("run", "wait", "request apply"),
            ("wait", "rej", None), ("wait", "exp", None),
            ("wait", "unv", None), ("wait", "app", None),
        ],
    },
}

if __name__ == "__main__":
    write_all(DIAGRAMS, OUT)
