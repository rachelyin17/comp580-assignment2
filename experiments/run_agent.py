"""Run the four configurations on dataset tasks with the Spartacus agent.

  baseline  Spartacus with its own tools
  content   the same, but read_file / grep / list_files / bash are passed
            through content.process (swapped in via Harness(extra_tools=...),
            so the harness itself is unchanged)
  task      policy.py in front of the baseline agent: each dataset's tasks are
            streamed in seq order; a safe match writes the verified answer to
            answer.json with no agent call, otherwise the agent runs and its
            answer is indexed only if verify.py passes it
  combined  policy.py in front of the content-reuse agent

One JSON record per task is written to results/runs/<pass>/<dataset>/; an
existing record is never re-run, so an interrupted run resumes for free.

Usage (from the comp580_assignment2 folder; GEMINI_API_KEY must be set):
    python experiments/run_agent.py --pass baseline --datasets tickets hosts --limit 1
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Spartacus-main"))

import content  # noqa: E402
import policy as P  # noqa: E402
from spartacus import Harness, provider, tools as sp_tools  # noqa: E402

# Rate limits (HTTP 429) are per minute; Spartacus retries 5 times over ~30 s.
# Give the same retry loop 8 attempts (~8 min). Retries are HTTP-level only:
# the agent sees nothing and they are not counted as model requests.
HTTP_RETRIES = 8
provider._post = lambda url, body, headers, retries=HTTP_RETRIES: provider._request(
    url, headers, json.dumps(body).encode(), HTTP_RETRIES)

MODEL = "gemini-3.5-flash-lite"
MAX_TURNS = 40
TASK_PROMPT = ("Solve the task in task.json by following INSTRUCTIONS.md in this directory. "
               "Write your final answer to answer.json.")
WRAPPED_TOOLS = ["read_file", "grep", "list_files", "bash"]
DATASETS = ["tickets", "bugs", "docs", "citations", "hosts", "configs", "code", "revisions"]


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dataset_dir(repo, ds):
    return os.path.join(repo, "assignment2", "datasets", ds)


def incoming_tasks(ds_dir):
    folder = os.path.join(ds_dir, "env", "incoming")
    tasks = []
    for name in os.listdir(folder):
        tasks.append(load_json(os.path.join(folder, name)))
    tasks.sort(key=lambda t: t["seq"])
    return tasks


def build_workdir(ds_dir, task, dest):
    """The agent's directory: INSTRUCTIONS.md, history.jsonl, db.json (citations),
    task.json, and for corpus datasets the task's scenario files at top level.
    incoming/ (other tasks) and hidden/ are never copied."""
    if os.path.exists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    env = os.path.join(ds_dir, "env")
    for name in ("INSTRUCTIONS.md", "history.jsonl", "db.json"):
        if os.path.exists(os.path.join(env, name)):
            shutil.copy(os.path.join(env, name), dest)
    with open(os.path.join(dest, "task.json"), "w", encoding="utf-8") as f:
        json.dump(task, f, indent=2)
    scenarios = os.path.join(env, "scenarios")
    if "scenario" in task and os.path.isdir(scenarios):
        for name in os.listdir(scenarios):
            if norm_id(name) == norm_id(task["scenario"]):
                shutil.copytree(os.path.join(scenarios, name), dest, dirs_exist_ok=True)
    return dest


def norm_id(value):
    out = ""
    for ch in str(value).lower():
        if ch.isalnum():
            out += ch
    return out


def posix_bash_tool(workdir):
    """Spartacus' bash runs through cmd.exe on Windows, which breaks the multi-line
    commands the model writes for a POSIX shell. Both passes get this same
    replacement (same name, same schema, same output cap) running Git Bash, so
    the environment matches the Linux one the harness was written for."""
    bash_exe = shutil.which("bash")
    original = None
    for t in sp_tools.core_tools(workdir):
        if t.name == "bash":
            original = t

    def bash(command, timeout="120"):
        script = 'python3() { python "$@"; }; ' + command
        try:
            done = subprocess.run([bash_exe, "-c", script], cwd=workdir, timeout=float(timeout),
                                  capture_output=True, text=True, errors="replace")
        except subprocess.TimeoutExpired:
            return "ERROR: timed out after %ss" % timeout
        output = (done.stdout + done.stderr).strip()
        if len(output) > sp_tools.BASH_MAX_CHARS:
            keep = sp_tools.BASH_MAX_CHARS // 2
            output = "%s\n... %d characters cut ...\n%s" % (
                output[:keep], len(output) - sp_tools.BASH_MAX_CHARS, output[-keep:])
        return output or "(exit %d, no output)" % done.returncode

    return sp_tools.Tool("bash", original.spec, bash)


def agent_tools(workdir, cache, pass_name):
    """Tools that replace Spartacus' built-ins by name: the POSIX bash in both
    passes, and in the content pass every reading tool routed through content.process."""
    replaced = {"bash": posix_bash_tool(workdir)}
    if pass_name != "content":
        return list(replaced.values())
    wrapped = []
    for t in sp_tools.core_tools(workdir):
        if t.name in WRAPPED_TOOLS:
            base = replaced.get(t.name, t)
            wrapped.append(sp_tools.Tool(t.name, t.spec, content.wrap_tool(cache, base.run, t.name)))
    return wrapped


def summarize_transcript(messages):
    """Tool calls and clipped results, for debugging failed runs."""
    lines = []
    for msg in messages:
        if msg["role"] == "assistant":
            for call in msg.get("tool_calls") or []:
                lines.append("CALL %s %s" % (call["name"], json.dumps(call["args"])[:200]))
            if msg.get("text"):
                lines.append("SAY " + msg["text"][:300])
        elif msg["role"] == "tool":
            lines.append("RESULT " + msg["text"][:300].replace(chr(10), " | "))
    return lines


def save(out_path, m):
    if m["error"] and ("HTTP " in m["error"] or "unreachable" in m["error"]):
        return          # API failure (rate limit, quota, billing, network): not a result;
                        # left unsaved so a rerun retries it
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)


def load_verifier(ds_dir):
    """Import a dataset's own verify.py (unchanged) as a module."""
    spec = importlib.util.spec_from_file_location("verify_" + os.path.basename(ds_dir),
                                                  os.path.join(ds_dir, "verify.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grade(verifier, tid, answer):
    checks = verifier.grade(tid, answer if answer is not None else {})
    return all(ok for ok, _ in checks.values())


def run_one(repo, out_root, pass_name, ds, task, verifier, max_turns=MAX_TURNS, policy=None):
    """One task. With a policy (task / combined passes) the MinHash lookup runs
    first and a safe match skips the agent entirely."""
    tid = task["tid"]
    out_path = os.path.join(out_root, "runs", pass_name, ds, tid + ".json")
    if os.path.exists(out_path):
        return load_json(out_path)
    workdir = build_workdir(dataset_dir(repo, ds), task,
                            os.path.join(out_root, "work", pass_name, ds, tid))
    m = {"dataset": ds, "tid": tid, "seq": task["seq"], "pass": pass_name,
         "model_requests": 0, "input_tokens": 0, "output_tokens": 0, "tool_calls": 0,
         "reused": False, "lookup_seconds": 0.0, "error": None}

    if policy is not None:
        decision = P.lookup(policy, task)
        m["lookup_seconds"] = decision["lookup_seconds"]
        m["decision"] = {"reuse": decision["reuse"], "matched": decision["matched"],
                         "similarity": decision["similarity"], "reason": decision["reason"]}
        if decision["reuse"]:
            with open(os.path.join(workdir, "answer.json"), "w", encoding="utf-8") as f:
                json.dump(decision["answer"], f)
            m["reused"] = True
            m["seconds"] = decision["lookup_seconds"]
            m["answer"] = decision["answer"]
            m["passed"] = grade(verifier, tid, decision["answer"])
            save(out_path, m)
            return m

    def on_event(kind, payload):
        if kind == "assistant":
            m["model_requests"] += 1
            usage = payload.get("usage") or {}
            m["input_tokens"] += usage.get("input", 0)
            m["output_tokens"] += usage.get("output", 0)
        elif kind == "tool_start":
            m["tool_calls"] += 1

    use_content = pass_name in ("content", "combined")
    cache = content.new_cache()
    extra = agent_tools(workdir, cache, "content" if use_content else "baseline")
    agent = Harness(workdir, model=MODEL, extra_tools=extra, on_event=on_event,
                    max_turns=max_turns, persist=False, enable_subagents=False)
    start = time.perf_counter()
    try:
        agent.run(TASK_PROMPT)
    except Exception as error:      # a failed run is a failed task, not a crash
        m["error"] = "%s: %s" % (type(error).__name__, str(error)[:300])
    m["seconds"] = time.perf_counter() - start + m["lookup_seconds"]

    answer = None
    answer_path = os.path.join(workdir, "answer.json")
    if os.path.exists(answer_path):
        try:
            answer = load_json(answer_path)
        except ValueError:
            answer = None
    m["answer"] = answer
    m["passed"] = grade(verifier, tid, answer)
    m["content_stats"] = cache["stats"] if use_content else None
    m["transcript"] = summarize_transcript(agent.messages)
    save(out_path, m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass", dest="pass_name", choices=["baseline", "content", "task", "combined"],
                    required=True)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--repo", default=os.path.join(ROOT, "Assignment2_COMP_580-main"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--limit", type=int, default=0, help="first N tasks per dataset (0 = all)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    key_file = os.path.join(os.path.expanduser("~"), ".config", "spartacus", "env")
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("SPARTACUS_API_KEY")
            or os.path.exists(key_file)):
        sys.exit("set GEMINI_API_KEY or put it in " + key_file)

    streams = {}
    verifiers = {}
    total = 0
    for ds in args.datasets:
        verifiers[ds] = load_verifier(dataset_dir(args.repo, ds))
        tasks = incoming_tasks(dataset_dir(args.repo, ds))
        if args.limit:
            tasks = tasks[:args.limit]
        streams[ds] = tasks
        total += len(tasks)

    lock = threading.Lock()
    done = [0]

    def report(m):
        with lock:
            done[0] += 1
            print("[%d/%d] %s %-9s %s pass=%s reused=%s req=%d tools=%d in_tok=%d %.0fs %s" % (
                done[0], total, args.pass_name, m["dataset"], m["tid"], m["passed"],
                m.get("reused", False), m["model_requests"], m["tool_calls"], m["input_tokens"],
                m.get("seconds", 0), m["error"] or ""), flush=True)
        return m

    def work_task(job):
        ds, task = job
        return report(run_one(args.repo, args.out, args.pass_name, ds, task, verifiers[ds]))

    def work_stream(ds):
        """task / combined: one dataset in seq order, so a task can reuse the
        verified answer of an earlier one."""
        pol = P.new_policy(ds)
        P.load_history(pol, os.path.join(dataset_dir(args.repo, ds), "env", "history.jsonl"))
        out = []
        for task in streams[ds]:
            m = run_one(args.repo, args.out, args.pass_name, ds, task, verifiers[ds], policy=pol)
            if not m.get("reused"):
                P.record_result(pol, task, m.get("answer"), m["passed"])
            out.append(report(m))
        return out

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.pass_name in ("task", "combined"):
            for chunk in pool.map(work_stream, list(streams)):
                results.extend(chunk)
        else:
            jobs = []
            for ds in streams:
                for task in streams[ds]:
                    jobs.append((ds, task))
            results = list(pool.map(work_task, jobs))
    passed = sum(1 for m in results if m["passed"])
    tokens = sum(m["input_tokens"] for m in results)
    print("done: %d/%d passed, %d input tokens" % (passed, len(results), tokens))


if __name__ == "__main__":
    main()
