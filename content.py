"""Content-level reuse: within one agent trajectory, replace a tool output that
repeats or nearly repeats an earlier one with a reference plus the exact
line diff.

Safety rules:
  - Only outputs the model has seen in full can be referenced, so a
    reference never points at something the model never saw.
  - MinHash/LSH only proposes candidates. The text sent to the model comes
    from an exact difflib line diff. Every changed line is shown verbatim, so
    changed numbers, IDs and config values are kept.
  - The original output is returned when it is short, when there is no
    similar earlier output, or when the diff saves less than min_savings.

Abbreviated results start with "[reuse]", the marker the dataset
instructions tell the agent to expect.
The cache is a plain dict made by new_cache(); make a new one for each task.
"""
import difflib
import hashlib
import re
import time

from minhash import new_index, lsh_add, lsh_query, signature

THRESHOLD = 0.5         # min estimated Jaccard to try a diff
MIN_CHARS = 300         # shorter outputs are passed through
MIN_SAVINGS = 0.3       # the diff must cut at least this fraction of characters
MIN_LINE_OVERLAP = 0.5  # difflib ratio below this means "not really a duplicate"
NUMBER_RE = re.compile(r"\d+")
LINE_NO_RE = re.compile(r"^\d+\t")   # read_file prefixes each line with "N<TAB>"


def new_cache(threshold=THRESHOLD, min_chars=MIN_CHARS, min_savings=MIN_SAVINGS):
    return {
        "threshold": threshold,
        "min_chars": min_chars,
        "min_savings": min_savings,
        "index": new_index(),
        "seen": {},             # ref -> (label, full text)
        "by_hash": {},          # sha256 of text -> ref
        "stats": {"outputs": 0, "exact": 0, "diffed": 0, "passthrough": 0,
                  "chars_in": 0, "chars_out": 0, "overhead_seconds": 0.0},
    }


def process(cache, output, tool="tool", args=None):
    """Return the text to pass to the model in place of `output`."""
    start = time.perf_counter()
    if isinstance(output, str):
        text = output
    else:
        text = str(output)

    result, kind = reuse_or_pass(cache, text, make_label(tool, args))

    stats = cache["stats"]
    stats[kind] += 1
    stats["outputs"] += 1
    stats["chars_in"] += len(text)
    stats["chars_out"] += len(result)
    stats["overhead_seconds"] += time.perf_counter() - start
    return result


def wrap_tool(cache, tool_fn, name):
    """Return a version of tool_fn whose outputs go through process()."""
    def wrapped(**kwargs):
        return process(cache, tool_fn(**kwargs), name, kwargs)
    return wrapped


def tokens_saved(cache):
    """Rough estimate at about 4 characters per token."""
    stats = cache["stats"]
    return (stats["chars_in"] - stats["chars_out"]) // 4


def reuse_or_pass(cache, text, label):
    """Return (text for the model, kind) where kind is exact/diffed/passthrough."""
    digest = hashlib.sha256(text.encode()).hexdigest()

    # 1. Exact repeat of something the model already saw.
    if digest in cache["by_hash"]:
        prior_label = cache["seen"][cache["by_hash"][digest]][0]
        return "[reuse] Identical to " + prior_label + ", shown earlier.", "exact"

    # 2. Too short to be worth compressing (and not worth indexing).
    if len(text) < cache["min_chars"]:
        return text, "passthrough"

    # 3. Near-duplicate: try a diff against the most similar earlier output.
    sig = signature(mask_numbers(strip_line_numbers(text)))
    candidates = lsh_query(cache["index"], sig, min_sim=cache["threshold"])
    if len(candidates) > 0:
        ref, sim = candidates[0]
        compressed = diff_message(cache["seen"][ref], text, label)
        max_len = (1 - cache["min_savings"]) * len(text)
        if compressed is not None and len(compressed) <= max_len:
            # Not indexed: the model only saw a diff, never this full text.
            return compressed, "diffed"

    # 4. Pass through in full and remember it as a future reference.
    ref = "#" + str(len(cache["seen"]) + 1)
    cache["seen"][ref] = (label, text)
    cache["by_hash"][digest] = ref
    lsh_add(cache["index"], ref, sig)
    return text, "passthrough"


def diff_message(prior, text, label):
    """Exact line diff of `text` against the earlier output, numbered by line of
    the earlier output. Returns None if the outputs barely overlap."""
    prior_label, old = prior
    old_lines = strip_line_numbers(old).splitlines()
    new_lines = strip_line_numbers(text).splitlines()
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    if matcher.ratio() < MIN_LINE_OVERLAP:
        return None

    # Line numbers refer to the earlier output, which the model already has:
    #   "L14: text"         line 14 is replaced by this text
    #   "L60-61 removed"    lines 60-61 are not in this output
    #   "+L59: text"        this line is inserted after line 59 (+L0 = at the top)
    body = []
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            continue
        if op == "replace" and i2 - i1 == j2 - j1:
            for k in range(i2 - i1):
                body.append("L" + str(i1 + k + 1) + ": " + new_lines[j1 + k])
            continue
        if op == "replace" or op == "delete":
            if i2 - i1 == 1:
                body.append("L" + str(i1 + 1) + " removed")
            else:
                body.append("L" + str(i1 + 1) + "-" + str(i2) + " removed")
        if op == "replace" or op == "insert":
            for j in range(j1, j2):
                body.append("+L" + str(i1) + ": " + new_lines[j])
    if len(body) == 0:          # same lines, different whitespace or trailing newline
        body.append("(no line-level differences)")

    header = ("[reuse] " + label + " is identical to " + prior_label
              + " (shown earlier) except the lines below. Line numbers refer to "
              + prior_label + "; '+Ln: text' is a line inserted after line n.")
    return header + "\n" + "\n".join(body)


def strip_line_numbers(text):
    """Drop read_file's "N<TAB>" prefixes when every line has one, so that one
    inserted line does not make every later line look different."""
    lines = text.splitlines()
    for line in lines:
        if not LINE_NO_RE.match(line):
            return text
    stripped = []
    for line in lines:
        stripped.append(LINE_NO_RE.sub("", line, count=1))
    return "\n".join(stripped)


def mask_numbers(text):
    """Replace every digit run with 0, for the similarity estimate only.
    Two host snapshots or two log files differ in nearly every number but are
    the same text otherwise; the exact diff still shows each changed number."""
    return NUMBER_RE.sub("0", text)


def make_label(tool, args):
    """How an output is named in a [reuse] reference, e.g. inventory/web-01.txt."""
    if isinstance(args, dict) and tool == "read_file" and "path" in args:
        return str(args["path"])
    parts = []
    if isinstance(args, dict):
        for k, v in args.items():
            parts.append(str(k) + "=" + repr(v))
    elif args:
        for a in args:
            parts.append(repr(a))
    return tool + "(" + ", ".join(parts)[:120] + ")"
