"""Task-level reuse: answer an incoming task from verified history when it is a
genuine duplicate, otherwise fall through to the agent.

A verified answer is reused only if all of these hold:
  1. Candidate: the MinHash LSH index returns the verified task.
  2. Validation key: the fields that decide the answer are equal after
     normalisation. Each dataset publishes this rule in its INSTRUCTIONS.md:
       tickets   product, error code (E-1042 = e1042), platform
       bugs      exception (no module prefix), top frame, version series 3.1
       docs      identifier (CHG-4412) and status class (approved = authorised)
       citations DOI, title, author (surname, initial) pairs, venue, year
       corpus    scenario, kind, target (hosts, configs, code, threads, ...)
     Hard negatives that flip one of these fields are rejected here,
     however similar the text is.
  3. Similarity: the MinHash estimate is >= the dataset's threshold. This
     matters where the key is necessary but not sufficient (tickets, bugs):
     the deciding "cue" lives only in the free text.
  4. Agreement: all verified tasks passing 1-3 have the same answer.

The threshold comes from history only (calibrate): it is set just above the
highest similarity of any two history records that share a key but have
different answers, plus a margin. If no such pair exists the key is
sufficient and any retrieved candidate with the same key is reused.

New answers are indexed only after the verifier passed them (record_result).
A policy is a plain dict made by new_policy().
"""
import json
import os
import re
import time

from minhash import new_index, lsh_add, lsh_query, signature, estimate_jaccard

NUM_BANDS = 64              # 64 bands x 2 rows: recall-oriented, finds pairs near J = 0.15
CALIBRATION_MARGIN = 0.1
FALLBACK_THRESHOLD = 0.85   # unknown dataset with no calibration data
SKIP_FIELDS = {"tid", "hid", "id", "seq", "opened", "filed", "received", "reported"}
CORPUS_DATASETS = {"hosts", "configs", "code", "threads", "revisions", "logs"}

# docs: identifier pattern and status classes, as listed in docs/env/INSTRUCTIONS.md
DOC_IDENT_RE = re.compile(r"\b(CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.IGNORECASE)
DOC_STATUS_STEMS = [
    ("approved", ["approv", "authoris"]),
    ("rejected", ["reject", "declin"]),
    ("request", ["request", "pending"]),
    ("resolved", ["resolv", "closed"]),
    ("open", ["ongoing", "under investigation"]),
    ("final", ["effective", "in force"]),
    ("draft", ["draft", "for comment"]),
]


def new_policy(dataset=None, threshold=None):
    return {
        "dataset": dataset,
        "threshold": threshold,     # None until calibrate() or set by hand
        "index": new_index(NUM_BANDS),
        "entries": {},              # key -> {"task", "answer", "vkey", "sig"}
        "venues": {},               # citations: any venue spelling -> canonical abbreviation
        "stats": {"lookups": 0, "reused": 0, "lookup_seconds": 0.0},
    }


# ---------- normalisation ----------

def norm_text(value):
    return " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))


def norm_code(value):
    """E-1042, e1042 and 'E 1042' are one code; FLT-1234 = FLT1234."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def norm_frame(frame):
    """lattice/net/http.py::fetch and lattice.net.http.fetch are one frame."""
    frame = str(frame).strip().lower()
    frame = re.sub(r"\.py::", ".", frame)
    frame = frame.replace("/", ".").replace("::", ".")
    frame = re.sub(r":\d+$", "", frame)
    return frame


def norm_version(version):
    """v3.1.2, 3.1.4 and '3.1.0 (build 7)' are all series 3.1."""
    match = re.search(r"(\d+)\.(\d+)", str(version))
    if match is None:
        return norm_text(version)
    return match.group(1) + "." + match.group(2)


def norm_doi(doi):
    doi = str(doi or "").strip().lower()
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", doi)
    doi = re.sub(r"^doi:\s*", "", doi)
    return doi.rstrip(". ")


def norm_author(name):
    """'Priya Raman', 'Raman, P.' and 'P Raman' -> 'raman p'."""
    name = str(name).strip()
    if "," in name:
        surname, given = name.split(",", 1)
    else:
        parts = name.split()
        if len(parts) > 1:
            surname = parts[-1]
            given = " ".join(parts[:-1])
        else:
            surname, given = name, ""
    return norm_text(surname) + " " + norm_text(given)[:1]


def doc_status(text):
    """First status class whose stem appears in the text (None for release notes)."""
    text = norm_text(text)
    for status, stems in DOC_STATUS_STEMS:
        for stem in stems:
            if stem in text:
                return status
    return None


# ---------- per-dataset rules ----------

def validation_key(policy, task):
    """Tuple of the normalised fields that must be equal for safe reuse."""
    ds = policy["dataset"]
    if ds == "tickets":
        return (norm_text(task.get("product")), norm_code(task.get("error_code")),
                norm_text(task.get("platform")))
    if ds == "bugs":
        exception = str(task.get("exception")).split(".")[-1].lower()
        return (exception, norm_frame(task.get("top_frame")), norm_version(task.get("version")))
    if ds == "docs":
        text = str(task.get("title", "")) + " " + str(task.get("body", ""))
        match = DOC_IDENT_RE.search(str(task.get("title", ""))) or DOC_IDENT_RE.search(text)
        ident = match.group(0).upper() if match else ""
        return (ident, str(doc_status(text)))
    if ds == "citations":
        c = task.get("citation", {})
        authors = []
        for name in c.get("authors", []):
            authors.append(norm_author(name))
        venue = norm_text(c.get("venue", ""))
        venue = policy["venues"].get(venue, venue)
        return (norm_doi(c.get("doi")), norm_text(c.get("title", "")),
                "; ".join(authors), venue, str(c.get("year", "")))
    if ds in CORPUS_DATASETS:
        return (norm_code(task.get("scenario")), norm_text(task.get("kind")),
                norm_code(task.get("target")))
    return generic_key(task)


def similarity_text(policy, task):
    """Text that is MinHashed: the validation key plus the free text of the task."""
    ds = policy["dataset"]
    if ds == "tickets":
        fields = ["subject", "body"]
    elif ds == "bugs":
        fields = ["title", "body", "stacktrace"]
    elif ds == "docs":
        fields = ["title", "body"]
    elif ds == "citations":
        fields = []             # the raw citation is only a re-styling of the key
    elif ds in CORPUS_DATASETS:
        fields = ["subject", "body"]
    else:
        fields = []
        for k in sorted(task):
            if k not in SKIP_FIELDS:
                fields.append(k)
    parts = [" ".join(validation_key(policy, task))]
    for f in fields:
        if f in task:
            parts.append(str(task[f]))
    return "\n".join(parts)


def history_answer(policy, record):
    """The verified answer stored in a history record, in answer.json format."""
    ds = policy["dataset"]
    if ds == "tickets":
        return {"resolution_id": record["resolution_id"]}
    if ds == "bugs":
        return {"component": record["component"], "root_cause": record["root_cause"]}
    if ds == "docs":
        # Reusing a history memo means the task IS that memo.
        return {"category": record["category"], "duplicate_of": record["hid"]}
    if ds == "citations":
        return record["verdict"]
    for k in ("answer", "verified_answer", "output", "label"):
        if k in record:
            return record[k]
    raise ValueError("no answer field in history record: " + str(sorted(record)))


def history_task(policy, record):
    """The task part of a history record (everything except the answer)."""
    ds = policy["dataset"]
    if ds == "tickets":
        answer_fields = {"resolution_id"}
    elif ds == "bugs":
        answer_fields = {"component", "root_cause"}
    elif ds == "docs":
        answer_fields = {"category"}
    elif ds == "citations":
        answer_fields = {"verdict"}
    else:
        answer_fields = {"answer", "verified_answer", "output", "label"}
    task = {}
    for k, v in record.items():
        if k not in answer_fields:
            task[k] = v
    return task


def generic_key(task):
    """Unknown dataset: every short field must match, plus every token with a
    digit in the long text fields (IDs, versions, counts)."""
    key = []
    critical = set()
    for k in sorted(task):
        if k in SKIP_FIELDS:
            continue
        text = norm_text(task[k])
        words = text.split()
        if len(words) < 6:
            key.append(k + "=" + text)
            continue
        for w in words:
            for ch in w:
                if ch.isdigit():
                    critical.add(w)
                    break
    key.append(" ".join(sorted(critical)))
    return tuple(key)


# ---------- indexing ----------

def load_history(policy, path):
    """Index history.jsonl; infers the dataset name from .../<dataset>/env/history.jsonl."""
    env_dir = os.path.dirname(os.path.abspath(path))
    if policy["dataset"] is None:
        policy["dataset"] = os.path.basename(os.path.dirname(env_dir))
    db_path = os.path.join(env_dir, "db.json")
    if policy["dataset"] == "citations" and os.path.exists(db_path):
        load_venues(policy, db_path)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                continue
            record = json.loads(line)
            add_verified(policy, history_task(policy, record), history_answer(policy, record))
    if policy["threshold"] is None:
        calibrate(policy)
    return policy


def load_venues(policy, db_path):
    with open(db_path, encoding="utf-8") as f:
        db = json.load(f)
    for venue in db.get("venues", []):
        canonical = norm_text(venue["abbrev"][0])
        policy["venues"][norm_text(venue["name"])] = canonical
        for abbrev in venue["abbrev"]:
            policy["venues"][norm_text(abbrev)] = canonical


def add_verified(policy, task, answer):
    key = task.get("hid") or task.get("tid") or task.get("id")
    if not key:
        key = "v" + str(len(policy["entries"]))
    key = str(key)
    sig = signature(similarity_text(policy, task))
    policy["entries"][key] = {"task": task, "answer": answer,
                              "vkey": validation_key(policy, task), "sig": sig}
    lsh_add(policy["index"], key, sig)
    return key


def record_result(policy, task, answer, verified):
    """Index a freshly generated answer only after the verifier passed it."""
    if verified:
        add_verified(policy, task, answer)


# ---------- lookup ----------

def canon(answer):
    return json.dumps(answer, sort_keys=True)


def make_decision(reuse, answer=None, matched=None, similarity=0.0, reason=""):
    return {"reuse": reuse, "answer": answer, "matched": matched,
            "similarity": similarity, "reason": reason, "lookup_seconds": 0.0}


def decide(policy, task, exclude=()):
    threshold = policy["threshold"]
    if threshold is None:
        threshold = FALLBACK_THRESHOLD
    sig = signature(similarity_text(policy, task))
    candidates = lsh_query(policy["index"], sig, exclude=exclude)
    if len(candidates) == 0:
        return make_decision(False, reason="no LSH candidate")

    vkey = validation_key(policy, task)
    accepted = []
    best_rejected = None
    for key, sim in candidates:
        entry = policy["entries"][key]
        if entry["vkey"] != vkey:
            if best_rejected is None:
                best_rejected = make_decision(False, None, key, sim, "validation key differs")
            continue
        if sim < threshold:
            if best_rejected is None:
                reason = "same key but similarity %.2f < %.2f" % (sim, threshold)
                best_rejected = make_decision(False, None, key, sim, reason)
            continue
        accepted.append((key, sim, entry["answer"]))

    if len(accepted) == 0:
        return best_rejected
    answers = set()
    for _, _, answer in accepted:
        answers.add(canon(answer))
    key, sim, answer = accepted[0]
    if len(answers) > 1:
        return make_decision(False, None, key, sim, "ambiguous: matches disagree")
    return make_decision(True, answer, key, sim, "verified duplicate")


def lookup(policy, task):
    """decide() plus timing and stats."""
    start = time.perf_counter()
    decision = decide(policy, task)
    decision["lookup_seconds"] = time.perf_counter() - start
    stats = policy["stats"]
    stats["lookups"] += 1
    if decision["reuse"]:
        stats["reused"] += 1
    stats["lookup_seconds"] += decision["lookup_seconds"]
    return decision


def solve(policy, task, run_agent, verify=None):
    """Reuse if safe, else run the agent and index its answer once verified.
    run_agent(task) -> answer; verify(task, answer) -> bool."""
    decision = lookup(policy, task)
    if decision["reuse"]:
        return decision["answer"], decision
    answer = run_agent(task)
    if verify is not None:
        record_result(policy, task, answer, verify(task, answer))
    return answer, decision


# ---------- threshold calibration (history only) ----------

def calibrate(policy, margin=CALIBRATION_MARGIN):
    """Threshold = highest similarity among same-key history pairs whose
    verified answers differ, plus a margin; 0.0 if there is no such pair."""
    entries = list(policy["entries"].values())
    worst = None
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            a, b = entries[i], entries[j]
            if a["vkey"] != b["vkey"] or canon(a["answer"]) == canon(b["answer"]):
                continue
            sim = estimate_jaccard(a["sig"], b["sig"])
            if worst is None or sim > worst:
                worst = sim
    if worst is None:
        policy["threshold"] = 0.0
    else:
        policy["threshold"] = min(1.0, worst + margin)
    return policy["threshold"]

