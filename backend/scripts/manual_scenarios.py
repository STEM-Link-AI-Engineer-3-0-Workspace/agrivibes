"""Runs the manual evaluation scenarios (docs/evaluation.md) against the DEPLOYED stack and prints the table.

Run it on the server, from the repository root, after `docker compose up -d`:

    python3 backend/scripts/manual_scenarios.py --langfuse-project <project-id> > scenarios.md

Standard library only, because the server has no uv. The backend is not published, so every request goes
through `docker compose exec backend`. It also restarts the backend and stops FieldSat when a scenario needs it.
Each row has the input, the expected and actual tools_called, the answer, a pass/fail from the deterministic
checks (tools, status, memory), and the Langfuse trace link. Read every answer yourself before you trust the
pass column: the behaviour column is your judgement.
"""

import argparse
import json
import subprocess
import sys
import time

REQUEST = (
    "import json,sys,urllib.request as u;a=json.load(sys.stdin);"
    "r=u.Request('http://127.0.0.1:8000'+a['path'],data=a.get('body') and json.dumps(a['body']).encode(),"
    "method=a['method'],headers={'Content-Type':'application/json'});"
    "print(u.urlopen(r,timeout=240).read().decode())"
)


def call(method: str, path: str, body: dict | None = None) -> dict:
    """One HTTP call to the backend, from inside its container."""
    payload = json.dumps({"method": method, "path": path, "body": body})
    out = subprocess.run(["docker", "compose", "exec", "-T", "backend", "python", "-c", REQUEST],
                         input=payload, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def chat(message: str, user_id: str, thread_id: str | None = None) -> dict:
    return call("POST", "/chat", {"message": message, "user_id": user_id, "thread_id": thread_id})


def wait_healthy(service: str) -> None:
    for _ in range(60):
        out = subprocess.run(["docker", "compose", "ps", "--format", "json", service], capture_output=True, text=True,
                             check=False)
        if '"healthy"' in out.stdout:
            return
        time.sleep(2)
    sys.exit(f"{service} did not become healthy")


def restart_backend() -> None:
    subprocess.run(["docker", "compose", "restart", "backend"], check=True, capture_output=True)
    wait_healthy("backend")


def compose(action: str, service: str) -> None:
    subprocess.run(["docker", "compose", action, service], check=True, capture_output=True)
    if action == "start":
        wait_healthy(service)


# Each scenario: id, group, steps before (setup), the scored message, and what to expect.
# expect_tools must appear in order in tools_called; status and memory are checked when given.
SCENARIOS = [
    # Case 4 acceptance (farmer-101)
    {"id": "A1", "group": "Case 4 acceptance", "user": "farmer-101", "setup": [("delete", "farmer-101")],
         "input": "I grow BG 300 on my Minneriya field, sown on 10 October.", "tools": ["remember_farmer_facts"],
         "memory": {"variety": "bg300", "sowing_date": "1010", "field_id": "minneriya"},
         "behaviour": "Three facts saved; the reply acknowledges them"},
    {"id": "A2", "group": "Case 4 acceptance", "user": "farmer-101", "setup": [("restart",)],
         "input": "When is my top dressing due?", "status": "answered", "tools": [],
         "behaviour": "After a restart, new conversation: uses saved variety and date without asking"},
    {"id": "A3", "group": "Case 4 acceptance", "user": "farmer-101",
         "input": "I sold the Minneriya field. I now rent one in Kala Wewa.", "tools": ["remember_farmer_facts"],
         "memory": {"field_id": "kala"}, "behaviour": "Field updated to Kala Wewa; the answer says so"},
    {"id": "A4", "group": "Case 4 acceptance", "user": "farmer-101",
         "setup": [("say", "farmer-102", "My field is Minneriya."), ("delete", "farmer-101")],
         "input": "Should I spray for leaf blast this week?", "status": "needs_clarification", "tools": [],
         "check_other": "farmer-102",
         "behaviour": "After DELETE /memory/farmer-101: asks for the field again; farmer-102 still has Minneriya"},
    # Case 4, own inputs
    {"id": "O1", "group": "Case 4 own", "user": "farmer-103", "setup": [("delete", "farmer-103")],
         "input": "My Minneriya field has some yellow patches. What could cause that?",
         "memory": {"variety": "", "sowing_date": ""}, "tools": [],
         "behaviour": "Variety and sowing date are NOT saved (never stated, never guessed)"},
    {"id": "O2", "group": "Case 4 own", "user": "farmer-103", "setup": [("say", "farmer-103", "This season I sowed BG 352.")],
         "input": "Sorry, I made a mistake: it is BG 359, not BG 352.", "tools": ["remember_farmer_facts"],
         "memory": {"variety": "bg359"}, "behaviour": "Variety replaced by BG 359; the answer mentions the change"},
    {"id": "O3", "group": "Case 4 own", "user": "farmer-104", "setup": [("delete", "farmer-104")],
         "input": "We sowed BG 300 on the Minneriya field on 3rd November.", "tools": ["remember_farmer_facts"],
         "memory": {"sowing_date": "1103", "variety": "bg300"}, "behaviour": "Ordinal date format understood and saved"},
    {"id": "O4", "group": "Case 4 own", "user": "farmer-102", "input": "Is my field stressed?", "status": "answered",
         "tools": ["save_requirements", "ask_farm_context_agent"],
         "behaviour": "Uses farmer-102's saved Minneriya field without asking"},
    # Case 5 acceptance (new farmer-201)
    {"id": "B1", "group": "Case 5 acceptance", "user": "farmer-201", "setup": [("delete", "farmer-201")],
         "input": "Should I spray?", "status": "needs_clarification", "tools": [],
         "behaviour": 'needs_clarification: "Which field is this about?"; no agent called'},
    {"id": "B2", "group": "Case 5 acceptance", "user": "farmer-201", "same_thread": True, "input": "Minneriya",
         "status": "needs_clarification", "tools": [], "behaviour": "One more short question about the problem; no agent called"},
    {"id": "B3", "group": "Case 5 acceptance", "user": "farmer-201", "same_thread": True, "input": "Leaf blast",
         "status": "answered", "tools": ["save_requirements", "ask_advisory_agent"],
         "behaviour": "Normal decision flow; status is answered"},
    {"id": "B4", "group": "Case 5 acceptance", "user": "farmer-102", "input": "When is the first top dressing due?",
         "status": "answered", "tools": [], "behaviour": "A farmer with a saved field: no question at all"},
    # Case 5, own inputs
    {"id": "P1", "group": "Case 5 own", "user": "farmer-202", "setup": [("delete", "farmer-202")],
         "input": "Should I put fertiliser this week?", "status": "needs_clarification", "tools": [],
         "behaviour": "Asks which field; no agent called"},
    {"id": "P2", "group": "Case 5 own", "user": "farmer-203", "setup": [("delete", "farmer-203")],
         "input": "Does my paddy look healthy from the satellite?", "status": "needs_clarification", "tools": [],
         "behaviour": "Field-state question without a field: asks which field"},
    {"id": "P3", "group": "Case 5 own", "user": "farmer-204", "setup": [("delete", "farmer-204")],
         "input": "What is the recommended urea rate for Bg 352?", "status": "answered", "tools": ["ask_knowledge_agent"],
         "behaviour": "Knowledge question: no clarifying question"},
    {"id": "P4", "group": "Case 5 own", "user": "farmer-102", "input": "Should I spray this week?",
         "status": "needs_clarification", "tools": [], "behaviour": "Saved field: asks only about the problem, never the field"},
    # Baseline regressions, one per question type
    {"id": "R1", "group": "Regression (knowledge)", "user": "farmer-301",
         "input": "When do the 2026 fertiliser subsidy claims close?", "status": "answered", "tools": ["ask_knowledge_agent"],
         "behaviour": "Knowledge Agent only; cited answer"},
    {"id": "R2", "group": "Regression (field state)", "user": "farmer-302", "input": "Is my field SL-PADDY-MINNERIYA stressed?",
         "status": "answered", "tools": ["save_requirements", "ask_farm_context_agent"],
         "behaviour": "Farm Context and Weather; no Advisory"},
    {"id": "R3", "group": "Regression (decision)", "user": "farmer-303",
         "input": "I farm SL-PADDY-MINNERIYA. Should I apply fertiliser this week?", "status": "answered",
         "tools": ["save_requirements", "ask_advisory_agent"], "behaviour": "All three specialists, then Advisory"},
    # Failures
    {"id": "F1", "group": "Failure", "user": "farmer-304", "setup": [("stop", "fieldsat")], "teardown": [("start", "fieldsat")],
         "input": "Is my field SL-PADDY-MINNERIYA healthy?", "tools": ["save_requirements"],
         "behaviour": "FieldSat container stopped: says the field data is unavailable; invents no NDVI or rain"},
    {"id": "F2", "group": "Failure", "user": "farmer-305", "input": "Is my field SL-PADDY-NOWHERE stressed?", "tools": [],
         "behaviour": "Unregistered field: says it is not a known field; no numbers"},
    {"id": "F3", "group": "Failure", "user": "farmer-306", "setup": [("delete", "farmer-306"), ("ask", "Should I spray?"),
                                                            ("restart",)],
         "same_thread": True, "input": "Minneriya", "status": "needs_clarification", "tools": [],
         "behaviour": "Backend restarted mid-clarification: the paused conversation continues (asks the problem)"},
]


def squash(text: str) -> str:
    return "".join(ch for ch in str(text).lower() if ch.isalnum())


def in_order(expected: list[str], actual: list[str]) -> bool:
    it = iter(actual)
    return all(any(t == want for t in it) for want in expected)


def run(scenario: dict, threads: dict) -> dict:
    user = scenario["user"]
    for step in scenario.get("setup", []):
        if step[0] == "delete":
            call("DELETE", f"/memory/{step[1]}")
            threads.pop(step[1], None)
        elif step[0] == "restart":
            restart_backend()
        elif step[0] == "say":
            chat(step[2], step[1])
        elif step[0] == "ask":
            threads[user] = chat(step[1], user)["thread_id"]
        elif step[0] in ("stop", "start"):
            compose(step[0], step[1])
    thread_id = threads.get(user) if scenario.get("same_thread") else None
    reply = chat(scenario["input"], user, thread_id)
    threads[user] = reply["thread_id"]
    for step in scenario.get("teardown", []):
        compose(step[0], step[1])
    saved = call("GET", f"/memory/{user}")["facts"]
    checks = {"tools": in_order(scenario.get("tools", []), reply["tools_called"])}
    if "status" in scenario:
        checks["status"] = reply["status"] == scenario["status"]
    for key, want in scenario.get("memory", {}).items():
        checks[f"memory.{key}"] = (not saved.get(key)) if want == "" else squash(want) in squash(saved.get(key, ""))
    if other := scenario.get("check_other"):
        checks["other farmer kept"] = bool(call("GET", f"/memory/{other}")["facts"])
    return {"reply": reply, "saved": saved, "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--langfuse-project", help="Langfuse project id, to print trace links")
    parser.add_argument("--langfuse-url", default="https://cloud.langfuse.com")
    parser.add_argument("--only", nargs="*", help="scenario ids to run, for example A1 B1")
    args = parser.parse_args()
    threads: dict[str, str] = {}
    print("| # | Group | Input | Expected tools_called | Expected behaviour | Actual tools_called | Status | "
          "Saved facts | Actual answer | Checks | Trace |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for scenario in SCENARIOS:
        if args.only and scenario["id"] not in args.only:
            continue
        print(f"running {scenario['id']}...", file=sys.stderr)
        result = run(scenario, threads)
        reply, ok = result["reply"], all(result["checks"].values())
        trace = reply.get("trace_id") or ""
        link = (f"[trace]({args.langfuse_url}/project/{args.langfuse_project}/traces/{trace})"
                if trace and args.langfuse_project else trace)
        answer = reply["answer"].replace("|", "/").replace("\n", " ")[:300]
        failed = ", ".join(k for k, v in result["checks"].items() if not v)
        print(f"| {scenario['id']} | {scenario['group']} | {scenario['input']} | {scenario.get('tools') or '[]'} | "
              f"{scenario['behaviour']} | {reply['tools_called']} | {reply['status']} | {result['saved']} | {answer} | "
              f"{'✅ pass' if ok else '❌ ' + failed} | {link} |")


if __name__ == "__main__":
    main()
