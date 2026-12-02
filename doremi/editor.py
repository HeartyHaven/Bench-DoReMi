"""The two interaction loops between an LLM editor and the sandbox. Both are provider-independent.

    run_code_loop   tiers A2 / A3-*: tools `run_python(code)` and `finish(report)`; the repair is whatever the weights
                    inside `target` are when the run ends
    run_read_loop   tier A1: tools `read_weights`, `read_example`, `finish(report, patch)`; no code, no model runs; the
                    repair is an explicit list of [parameter_name, [index, ...], new_value]

One turn = one model response. A response without a tool call is answered with a fixed "continue" message and counts as
a turn. A run ends when the editor calls `finish`, when the turn budget is used up, when the sandbox kernel dies, or
when the API keeps failing.

Every event is appended to transcript.jsonl:
    {"event": "assistant", "content", "tool_calls": [{"id", "type", "function": {"name", "arguments"}}], "finish_reason"}
    {"event": "tool", "name", "code" | "args", "result": {"ok", "stdout", "stderr", "budget_remaining"}}
    {"event": "finish", "report"}   {"event": "explicit_patch", ...}   {"event": "api_error", ...}   {"event": "abort", ...}
"""
from __future__ import annotations
import json, time
from . import conditions as C, prompts as PR
from .providers import FatalAPIError

API_ATTEMPTS = 4          # per turn; waits of 5, 10, 15, 20 s between attempts


class RunLogger:
    def __init__(self, path):
        self.f = open(path, "a")

    def log(self, **kw):
        self.f.write(json.dumps({"t": time.time(), **kw}, default=str) + "\n"); self.f.flush()


def format_result(r: dict) -> str:
    """What the editor sees after run_python."""
    s = ""
    if r.get("stdout"): s += r["stdout"]
    if r.get("stderr"): s += ("\n[stderr]\n" + r["stderr"])
    if not s.strip(): s = "(no output)"
    s += f"\n[budget_remaining={json.dumps(r.get('budget_remaining'))}]"
    return s


def _step(conv, logger, attempts=API_ATTEMPTS, sleep=time.sleep):
    """One model response, with the retry rule. Returns None when the run must be aborted."""
    for attempt in range(attempts):
        try:
            return conv.step()
        except FatalAPIError as e:
            logger.log(event="api_error", attempt=attempt, error=str(e)[:500], fatal=True)
            logger.log(event="abort", reason="api_fatal"); return None
        except Exception as e:
            logger.log(event="api_error", attempt=attempt, error=str(e)[:500]); sleep(5 * (attempt + 1))
    logger.log(event="abort", reason="api_errors"); return None


def _as_report(v):
    if isinstance(v, str):      # a provider without free-form object arguments passes the report as JSON text
        try:
            j = json.loads(v)
            return j if isinstance(j, dict) else {"raw": v}
        except Exception:
            return {"raw": v}
    return v if isinstance(v, dict) else {"raw": v}


def run_code_loop(provider, prompt, sandbox, logger, max_turns=C.MAX_TURNS, max_output_tokens=C.MAX_OUTPUT_TOKENS):
    conv = provider.start(PR.SYSTEM_CODE, prompt, PR.CODE_TOOLS, max_output_tokens)
    report = None; turns = 0; t0 = time.time(); aborted = False
    while turns < max_turns:
        turn = _step(conv, logger)
        if turn is None:
            aborted = True; break
        logger.log(event="assistant", content=turn.text, tool_calls=[tc.as_log() for tc in turn.tool_calls], finish_reason=turn.stop,
                   **({"reasoning": turn.reasoning} if turn.reasoning else {}))
        if turn.stop == "refusal":
            logger.log(event="abort", reason="refusal"); aborted = True; break
        if not turn.tool_calls:
            # the model stopped without calling a tool: ask it to continue
            if turns < max_turns - 1 and report is None:
                conv.add_user(PR.NUDGE_CODE); turns += 1; continue
            break
        done = False; results = []
        for tc in turn.tool_calls:
            args = tc.arguments if tc.arguments is not None else {"code": tc.raw}   # unparsable arguments are run as code, which returns the error
            if tc.name == "run_python":
                code = args.get("code", "")
                r = sandbox.run(code if isinstance(code, str) else str(code)); results.append((tc, format_result(r)))
                logger.log(event="tool", name=tc.name, code=code, result=r)
                if r.get("dead"): done = True
            elif tc.name == "finish":
                report = _as_report(args.get("report", args)); done = True
                logger.log(event="finish", report=report); results.append((tc, "submitted"))
            else:
                results.append((tc, f"unknown tool {tc.name}"))
        conv.add_tool_results(results)
        turns += 1
        if done: break
    return {"report": report, "turns": turns, "usage": conv.usage, "wall_seconds": time.time() - t0, "aborted": aborted}


def normalise_patch(patch):
    """[[name, [i, j, ...], value], ...] with index lists and values given as JSON text decoded; anything else is left as is."""
    out = []
    for e in patch if isinstance(patch, list) else []:
        if isinstance(e, str):
            try: e = json.loads(e)
            except Exception: pass
        if isinstance(e, (list, tuple)) and len(e) == 3:
            name, idx, val = e
            for _ in range(2):
                if isinstance(idx, str):
                    try: idx = json.loads(idx)
                    except Exception: break
            if isinstance(val, str):
                try: val = float(val)
                except Exception: pass
            e = [name, idx, val]
        out.append(e)
    return out


def apply_explicit_patch(sandbox, patch):
    """Turn an explicit [name, indices, value] list into set_param calls inside the sandbox."""
    code = ("import json\n_p = json.loads(%r)\n_sd = {}\nfor name, idx, val in _p:\n    t = _sd.get(name)\n    if t is None:\n"
            "        t = target.get_param(name); _sd[name] = t\n    t[tuple(int(i) for i in idx)] = float(val)\n"
            "for name, t in _sd.items():\n    target.set_param(name, t)\nprint('applied', len(_p), 'entries to', list(_sd))" % json.dumps(patch))
    return sandbox.run(code)


def _int(v, default):
    try:
        return int(v if v not in (None, "") else default) or default
    except Exception:
        return default


def run_read_loop(provider, prompt, sandbox, logger, n_examples, max_turns=C.MAX_TURNS, max_output_tokens=C.MAX_OUTPUT_TOKENS_READ):
    setup = "_W = target.state_dict()\n" + ("_D = target.practice_data()\n" if n_examples else "") + "print('ready')"
    logger.log(event="a1_setup", result=sandbox.run(setup))
    conv = provider.start(PR.SYSTEM_READ, prompt, PR.READ_TOOLS, max_output_tokens)
    report = None; turns = 0; t0 = time.time(); aborted = False
    while turns < max_turns:
        turn = _step(conv, logger)
        if turn is None:
            aborted = True; break
        logger.log(event="assistant", content=turn.text, tool_calls=[tc.as_log() for tc in turn.tool_calls], finish_reason=turn.stop,
                   **({"reasoning": turn.reasoning} if turn.reasoning else {}))
        if turn.stop == "refusal":
            logger.log(event="abort", reason="refusal"); aborted = True; break
        if not turn.tool_calls:
            if turns < max_turns - 1:
                conv.add_user(PR.NUDGE_READ); turns += 1; continue
            break
        done = False; results = []
        for tc in turn.tool_calls:
            args = tc.arguments if tc.arguments is not None else {}
            s, c = _int(args.get("start"), 0), min(C.READ_CHUNK, _int(args.get("count"), C.READ_CHUNK))
            if tc.name == "read_weights":
                code = (f"_t = _W[{str(args.get('name'))!r}]; _f = _t.flatten()[{s}:{s + c}]\n"
                        f"print('shape', list(_t.shape), 'values', {s}, 'to', {s} + len(_f)); print(' '.join(f'{{v:.4g}}' for v in _f.tolist()))")
                out = sandbox.run(code)
            elif tc.name == "read_example" and n_examples:
                i = _int(args.get("i"), 0)
                code = (f"_x = _D[0][{i}].flatten()[{s}:{s + c}]\n"
                        f"print('label', int(_D[1][{i}]), 'values', {s}, 'to', {s} + len(_x)); print(' '.join(f'{{float(v):.4g}}' for v in _x.tolist()))")
                out = sandbox.run(code)
            elif tc.name == "finish":
                report = _as_report(args.get("report", {})); done = True
                if args.get("patch"):
                    patch = normalise_patch(args["patch"])
                    r = apply_explicit_patch(sandbox, patch); logger.log(event="explicit_patch", n=len(patch), result=r)
                    report["_explicit_patch_result"] = (r.get("stdout", "") + r.get("stderr", ""))[-300:]
                results.append((tc, "submitted")); logger.log(event="finish", report=report); continue
            else:
                out = {"ok": False, "stdout": "", "stderr": f"tool {tc.name} is not available"}
            text = (out.get("stdout", "") + (("\n[error]\n" + out["stderr"]) if out.get("stderr") else "")) or "(no output)"
            results.append((tc, text)); logger.log(event="tool", name=tc.name, args=args, result=out)
        conv.add_tool_results(results)
        turns += 1
        if done: break
    return {"report": report, "turns": turns, "usage": conv.usage, "wall_seconds": time.time() - t0, "aborted": aborted}
