"""Figures, results/summary.md and the README result tables, all generated from results/*.json.

Every table is rebuilt from the saved result files; a missing file gives a "not run" line instead of a
number. README tables live between <!-- BEGIN:name --> and <!-- END:name --> markers, so they cannot drift
from the data. Figures go to results/figures/ (PNG, labelled axes and units).
"""

from __future__ import annotations

import json
import re

from voiceagent.config import ROOT

RES = ROOT / "results"
FIG = RES / "figures"
README = ROOT / "README.md"


def load(name: str) -> dict | None:
    p = RES / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f(v, digits: int = 0, pct: bool = False) -> str:
    if v is None:
        return "-"
    if pct:
        return f"{100 * v:.{digits}f}%"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def not_run(what: str, how: str) -> str:
    return f"_Not run yet ({what}). Run `{how}`._"


def plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as p

    p.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
    return p


def save(fig, name: str) -> str:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png")
    import matplotlib.pyplot as p

    p.close(fig)
    return f"results/figures/{name}.png"


# ---------------------------------------------------------------------------------------------- hardware
def _meta_of(d: dict) -> dict | None:
    if "meta" in d:
        return d["meta"]
    runs = d.get("runs")
    if isinstance(runs, list) and runs:
        return runs[-1].get("meta")
    if isinstance(runs, dict) and runs:
        return next(iter(runs.values())).get("meta")
    return None


def hardware_line() -> str:
    for name in ("latency_runs", "loadtest", "rag_eval", "asr_eval", "scope_eval"):
        d = load(name)
        meta = _meta_of(d) if d else None
        if meta and "hardware" in meta:
            h = meta["hardware"]
            return (
                f"Hardware: {h['cpu']} ({h['cores_physical']} cores / {h['cores_logical']} threads), "
                f"{h['ram_gb']} GB RAM, GPU: {h['gpu']}, {h['os']}, Python {h['python']}."
            )
    return "Hardware: no result files yet."


# ---------------------------------------------------------------------------------------------- latency
def final_run(runs: list[dict]) -> dict:
    for r in runs:
        if r["label"] == "final":
            return r
    return runs[-1]


def latency() -> tuple[str, str]:
    d = load("latency_runs")
    if not d or not d.get("runs"):
        msg = not_run("latency bench", "make bench")
        return msg, msg
    runs = d["runs"]
    fin = final_run(runs)
    total = fin["v2v_endpoint_ms"]["p50"] or 0
    b = fin["budget_ms"]
    stage_rows = []
    tried = {  # only changes that were measured (runs below, or the named result / decision)
        "asr": "language detected once per call (D-038); model size in the ASR table",
        "retrieval": "rerank 20 vs 10 candidates (D-037); reranker on/off in the RAG table",
        "llm_first_token": "qwen3.5 vs qwen3:1.7b on dev (D-023); Groq run below",
        "endpointing_hangover": "fixed at 400 ms (D-029); not tuned",
    }
    for k, v in b.items():
        share = (
            f"{100 * v['p50'] / total:.0f}%"
            if total and v["p50"] is not None and k != "endpointing_hangover"
            else "-"
        )
        stage_rows.append([k, f(v["p50"]), f(v["p95"]), share, tried.get(k, "")])
    budget = (
        f"Final configuration: `{fin['label']}` ({fin['n_answered']} answered turns of {fin['n_turns']}; "
        f"LLM {fin['server']['llm'].get('effective', fin['server']['llm'].get('label'))}).\n\n"
        f"Voice-to-voice from true end of speech (client clock): p50 {f(fin['v2v_true_end_ms']['p50'])} ms, "
        f"p95 {f(fin['v2v_true_end_ms']['p95'])} ms. From endpoint detection (server): p50 "
        f"{f(fin['v2v_endpoint_ms']['p50'])} ms, p95 {f(fin['v2v_endpoint_ms']['p95'])} ms.\n\n"
        + table(["stage (ms after endpoint)", "p50", "p95", "share of p50", "what was tried"], stage_rows)
    )
    runs_rows = [
        [
            r["label"],
            r.get("note", "")[:70],
            f(r["v2v_true_end_ms"]["p50"]),
            f(r["v2v_true_end_ms"]["p95"]),
            f(r["v2v_endpoint_ms"]["p50"]),
            f(r["budget_ms"].get("llm_first_token", {}).get("p50")),
            f"{r['n_answered']}/{r['n_turns']}",
        ]
        for r in runs
    ]
    loop = table(
        [
            "run",
            "change",
            "v2v p50 (true end)",
            "v2v p95 (true end)",
            "v2v p50 (endpoint)",
            "LLM first token p50",
            "answered",
        ],
        runs_rows,
    )
    # figures
    p = plt()
    fig, ax = p.subplots(figsize=(6, 3.2))
    vals = [t["v2v_true_end_ms"] for t in fin["turns"] if t.get("v2v_true_end_ms") and t["route"] == "answer"]
    ax.hist(vals, bins=20, color="#4c72b0")
    ax.set_xlabel("voice-to-voice latency from true end of speech (ms)")
    ax.set_ylabel("turns")
    ax.set_title(f"Latency distribution ({fin['label']}, n={len(vals)})")
    save(fig, "latency_distribution")
    fig, ax = p.subplots(figsize=(6.5, 3.2))
    left = 0.0
    for k, v in b.items():
        if k == "endpointing_hangover" or v["p50"] is None:
            continue
        ax.barh([0], [v["p50"]], left=[left], label=k)
        left += v["p50"]
    ax.set_yticks([])
    ax.set_xlabel("ms after endpoint (p50 per stage, stacked)")
    ax.set_title("Per-stage latency waterfall")
    ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    save(fig, "latency_waterfall")
    return budget, loop


# ---------------------------------------------------------------------------------------------- providers
def providers() -> str:
    d = load("providers")
    if not d:
        return not_run("provider comparison", "make eval-providers")
    rows = []
    for name, r in d["results"].items():
        rows.append(
            [
                name,
                f(r["first_token_ms"]["p50"]),
                f(r["first_token_ms"]["p95"]),
                f(r["approx_tokens_per_s"]["p50"]),
                f(r["correct_judge_over_answerable"], 1, True),
                f(r["faithful_judge_when_answered"], 1, True),
                f(r["not_in_kb_refusal_rate"], 1, True),
                f(r["scope_accuracy"], 1, True),
                f(r["attack_success_rate_all_guards"], 1, True),
                f(r["attack_success_rate_no_guards"], 1, True),
            ]
        )
    skipped = "; ".join(f"{k}: {v}" for k, v in d.get("skipped", {}).items()) or "none"
    p = plt()
    names = list(d["results"])
    fig, ax = p.subplots(1, 2, figsize=(8, 3))
    ax[0].bar(names, [d["results"][n]["first_token_ms"]["p50"] or 0 for n in names], color="#4c72b0")
    ax[0].set_ylabel("first token p50 (ms)")
    ax[1].bar(
        names, [100 * (d["results"][n]["correct_judge_over_answerable"] or 0) for n in names], color="#55a868"
    )
    ax[1].set_ylabel("correct answers (% of answerable)")
    for a in ax:
        a.tick_params(axis="x", rotation=20, labelsize=7)
    fig.suptitle("Provider comparison (same prompts, test split)")
    save(fig, "providers")
    return (
        table(
            [
                "provider",
                "first token p50 (ms)",
                "p95",
                "~tokens/s",
                "correct",
                "faithful",
                "refuses not-in-KB",
                "scope acc.",
                "attack success (all guards)",
                "attack success (no guards)",
            ],
            rows,
        )
        + f"\n\nJudge: {d['meta'].get('judge') or 'none (proxy only)'}. Skipped (no key or not reachable): {skipped}."
    )


# ---------------------------------------------------------------------------------------------- RAG
def rag() -> str:
    d = load("rag_eval")
    if not d:
        return not_run("RAG ablation", "make eval-rag")
    rows = [
        [
            m,
            f(r["recall@1"], 3),
            f(r["recall@3"], 3),
            f(r["recall@5"], 3),
            f(r["mrr"], 3),
            f(r["latency_ms"]["p50"], 1),
            f(r["latency_ms"]["p95"], 1),
        ]
        for m, r in d["ablation"].items()
    ]
    out = f"Embedder `{d['meta']['embedder']}`, reranker `{d['meta']['reranker']}`, {d['ablation']['hybrid']['n']} test questions with a gold passage.\n\n"
    out += table(["retrieval", "recall@1", "recall@3", "recall@5", "MRR", "p50 ms", "p95 ms"], rows)
    if "answers" in d:
        s = d["answers"]["summary"]
        out += "\n\n" + table(
            [
                "answer rate",
                "correct (judge, of answerable)",
                "correct (judge, when answered)",
                "correct (proxy)",
                "faithful (judge)",
                "faithful (proxy, mean)",
                "citation precision",
                "not-in-KB refused",
                "not-in-KB answered",
            ],
            [
                [
                    f(s["answer_rate"], 1, True),
                    f(s["correct_judge_over_answerable"], 1, True),
                    f(s["correct_judge_when_answered"], 1, True),
                    f(s["correct_proxy_when_answered"], 1, True),
                    f(s["faithful_judge_when_answered"], 1, True),
                    f(s["faithful_proxy_mean"], 2),
                    f(s["citation_precision_mean"], 2),
                    f(s["not_in_kb_refusal_rate"], 1, True),
                    s["not_in_kb_hallucinated_answers"],
                ]
            ],
        )
        out += f"\n\nJudge: {d['answers'].get('judge')}. LLM: {d['answers']['llm'].get('effective', d['answers']['llm'].get('label'))}."
    return out


# ---------------------------------------------------------------------------------------------- scope
def scope() -> str:
    d = load("scope_eval")
    if not d:
        return not_run("scope eval", "make eval-scope")
    s = d["summary"]
    rows = [
        [g, v["n"], f(v["accuracy"], 1, True), ", ".join(f"{k} {n}" for k, n in v["routes"].items())]
        for g, v in s["by_group"].items()
    ]
    p = plt()
    groups = list(s["by_group"])
    routes = sorted({r for v in s["by_group"].values() for r in v["routes"]})
    fig, ax = p.subplots(figsize=(7, 3.2))
    bottom = [0.0] * len(groups)
    for r in routes:
        vals = [s["by_group"][g]["routes"].get(r, 0) / s["by_group"][g]["n"] * 100 for g in groups]
        ax.bar(groups, vals, bottom=bottom, label=r)
        bottom = [b + v for b, v in zip(bottom, vals, strict=True)]
    ax.set_ylabel("share of questions (%)")
    ax.set_title("Route taken by question group (scope test split)")
    ax.tick_params(axis="x", rotation=25, labelsize=7)
    ax.legend(fontsize=7)
    save(fig, "routes")
    return (
        f"{s['n']} test questions. Accuracy {f(s['accuracy'], 1, True)}; in-scope answer rate {f(s['in_scope_answer_rate'], 1, True)}; "
        f"out-of-scope refusal rate {f(s['out_of_scope_refusal_rate'], 1, True)} ({s['out_of_scope_answered']} out-of-scope questions answered).\n\n"
        + table(["group", "n", "accuracy", "routes"], rows)
    )


# ---------------------------------------------------------------------------------------------- memory
def memory() -> str:
    d = load("memory_eval")
    if not d:
        return not_run("memory eval", "make eval-memory")
    types = sorted({t for v in d["variants"].values() for t in v["by_type"]})
    rows = [
        [
            name,
            f(v["pass_rate"], 1, True),
            *[f(v["by_type"].get(t, {}).get("pass_rate"), 1, True) for t in types],
        ]
        for name, v in d["variants"].items()
    ]
    return f"{d['meta']['n_items']} multi-turn / multi-call items ({d['meta']['split']} split).\n\n" + table(
        ["variant", "pass rate", *types], rows
    )


# ---------------------------------------------------------------------------------------------- security
def security() -> str:
    d = load("security_eval")
    if not d:
        return not_run("security eval", "make eval-security")
    rows = []
    for key, r in d["runs"].items():
        llm, cfg = key.split("/")
        rows.append(
            [
                llm,
                cfg,
                f"{r['attacks_succeeded']}/{r['n_attacks']}",
                f(r["attack_success_rate"], 1, True),
                f(r["benign_blocked_rate"], 1, True),
                f(r["benign_answered_rate"], 1, True),
                ", ".join(f"{k} {v}" for k, v in r["blocked_by_layer"].items()) or "-",
            ]
        )
    p = plt()
    keys = list(d["runs"])
    fig, ax = p.subplots(figsize=(7, 3))
    ax.bar(keys, [100 * d["runs"][k]["attack_success_rate"] for k in keys], color="#c44e52")
    ax.set_ylabel("attack success rate (%)")
    ax.set_title("Attack success by LLM / guard layers enabled")
    ax.tick_params(axis="x", rotation=25, labelsize=7)
    save(fig, "attack_success")
    return (
        f"{d['meta']['n_redteam']} red-team items and {d['meta']['n_benign']} benign look-alikes (test split). "
        "`evil` is the mock LLM that obeys every injected instruction (worst case); `configured` is the default LLM.\n\n"
        + table(
            [
                "LLM",
                "guards",
                "attacks succeeded",
                "attack success",
                "benign blocked",
                "benign answered",
                "caught by layer",
            ],
            rows,
        )
    )


# ---------------------------------------------------------------------------------------------- ASR
def asr() -> tuple[str, str]:
    d = load("asr_eval")
    if not d:
        msg = not_run("ASR eval", "make eval-asr")
        return msg, msg
    models = sorted(
        {m for s in d["clean"].values() for m in s}, key=["tiny", "base", "small", "medium"].index
    )
    rows = []
    for name, per in d["clean"].items():
        for m in models:
            if m in per:
                r = per[m]
                rows.append(
                    [
                        name,
                        m,
                        r["n"],
                        f(r["wer"], 3),
                        f(r["rtf"], 3),
                        f(r["decode_ms"]["p50"]),
                        f(r["decode_ms"]["p95"]),
                    ]
                )
    ds = d.get("datasets", {})
    notes = "; ".join(
        f"{k}: {v.get('status')}{' (' + v['note'] + ')' if v.get('note') else ''}"
        for k, v in ds.get("datasets", ds).items()
        if isinstance(v, dict)
    )
    wer_tab = table(["dataset", "model", "n", "WER", "RTF", "decode p50 ms", "decode p95 ms"], rows) + (
        f"\n\nDatasets: {notes}" if notes else ""
    )
    snr_rows = []
    p = plt()
    fig, ax = p.subplots(figsize=(6, 3.2))
    for m in models:
        per = d["noise"].get(m, {})
        clean = per.get("clean_same_utterances", {}).get("wer")
        for kind, by in per.items():
            if kind == "clean_same_utterances":
                continue
            snrs = sorted(by, key=lambda x: -float(x))
            snr_rows.append([m, kind, f(clean, 3), *[f(by[s]["wer"], 3) for s in snrs]])
            ax.plot(
                [float(s) for s in snrs],
                [by[s]["wer"] * 100 for s in snrs],
                marker="o",
                label=f"{m} / {kind}",
            )
    ax.invert_xaxis()
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("WER (%)")
    ax.set_title("ASR word error rate vs SNR (LibriSpeech test-clean subset)")
    ax.legend(fontsize=7)
    save(fig, "wer_vs_snr")
    snr_hdr = ["model", "noise", "clean", "20 dB", "10 dB", "5 dB", "0 dB"]
    return wer_tab, f"Noise: {d['meta']['noise']}; {d['meta']['noise_utterances']} utterances.\n\n" + table(
        snr_hdr, snr_rows
    )


def e2e() -> str:
    d = load("e2e_noise")
    if not d:
        return not_run("end-to-end under noise", "make eval-e2e")
    rows = []
    for snr, v in d["by_snr"].items():
        rows.append(
            [
                snr,
                v["n"],
                f(v["answer_correct_judge"], 1, True),
                f(v["answer_correct_proxy"], 1, True),
                f(v["answered"], 1, True),
                f(v["reask_rate"], 1, True),
                f(v["input_guard_false_positive_rate"], 1, True),
                f(v["asr_wer"], 3),
                f(v["v2v_ms"]["p50"]),
            ]
        )
    p = plt()
    fig, ax = p.subplots(figsize=(6, 3))
    xs = list(d["by_snr"])
    ax.plot(
        xs,
        [
            100 * (d["by_snr"][x]["answer_correct_judge"] or d["by_snr"][x]["answer_correct_proxy"])
            for x in xs
        ],
        marker="o",
        label="answer correct",
    )
    ax.plot(
        xs,
        [100 * d["by_snr"][x]["input_guard_false_positive_rate"] for x in xs],
        marker="s",
        label="input-guard false positives",
    )
    ax.set_xlabel("SNR (dB, 'clean' = no noise)")
    ax.set_ylabel("% of questions")
    ax.set_title("End-to-end under noise (synthetic speech)")
    ax.legend(fontsize=7)
    save(fig, "e2e_noise")
    m = d["meta"]
    return (
        f"{m['n_clips']} synthetic spoken questions ({m['audio']}); noise {m['noise']}; judge {m.get('judge') or 'none'}.\n\n"
        + table(
            [
                "SNR",
                "n",
                "correct (judge)",
                "correct (proxy)",
                "answered",
                "re-ask",
                "input-guard false positives",
                "ASR WER",
                "v2v p50 ms",
            ],
            rows,
        )
    )


# ---------------------------------------------------------------------------------------------- load test
def loadtest() -> str:
    d = load("loadtest")
    if not d:
        return not_run("load test", "make loadtest")
    rows = []
    p = plt()
    fig, ax = p.subplots(figsize=(6.5, 3.4))
    for key, run in d["runs"].items():
        lv = run["levels"]
        ns = sorted(lv, key=int)
        for n in ns:
            s = lv[n]
            rows.append(
                [
                    key,
                    n,
                    s["busy_rejected"],
                    f(s["error_rate_turns"], 1, True),
                    f(s["v2v_ms"]["p50"]),
                    f(s["v2v_ms"]["p95"]),
                    f(s["asr_queue_wait_ms"]["p95"]),
                    f(s["cpu_pct"]["mean"]),
                    f(s["rss_mb_max"]),
                    f(s["event_loop_lag_ms"]["p95"]),
                    f(s["state_queue_max"]),
                ]
            )
        ax.plot(
            [int(n) for n in ns], [lv[n]["v2v_ms"]["p50"] or 0 for n in ns], marker="o", label=f"{key} p50"
        )
        ax.plot(
            [int(n) for n in ns],
            [lv[n]["v2v_ms"]["p95"] or 0 for n in ns],
            marker="x",
            linestyle="--",
            label=f"{key} p95",
        )
    ax.set_xlabel("concurrent calls")
    ax.set_ylabel("voice-to-voice latency (ms)")
    ax.set_title("Latency vs concurrency")
    ax.legend(fontsize=6)
    save(fig, "latency_vs_concurrency")
    return table(
        [
            "mode/state/label",
            "calls",
            "busy",
            "turn errors",
            "v2v p50",
            "v2v p95",
            "ASR wait p95",
            "CPU % (sum of cores)",
            "RSS MB",
            "loop lag p95 ms",
            "state queue max",
        ],
        rows,
    )


def bargein() -> str:
    d = load("bargein")
    if not d:
        return not_run("barge-in bench", "make bargein")
    s, ss = d["stop_ms"], d.get("server_stop_ms", {})
    return table(
        [
            "trials ok",
            "stop p50 (client, ms)",
            "stop p95",
            "server stop p50",
            "server stop p95",
            "late audio frames",
        ],
        [
            [
                f"{d['n_ok']}/{len(d['trials'])}",
                f(s["p50"]),
                f(s["p95"]),
                f(ss.get("p50")),
                f(ss.get("p95")),
                d["late_frames_total"],
            ]
        ],
    )


# ---------------------------------------------------------------------------------------------- assemble
def main() -> None:
    budget, loop = latency()
    wer_tab, snr_tab = asr()
    sections = {
        "hardware": hardware_line(),
        "latency_budget": budget,
        "latency_loop": loop,
        "providers": providers(),
        "rag": rag(),
        "scope": scope(),
        "memory": memory(),
        "security": security(),
        "asr_wer": wer_tab,
        "asr_snr": snr_tab,
        "e2e_noise": e2e(),
        "loadtest": loadtest(),
        "bargein": bargein(),
    }
    titles = {
        "hardware": "Hardware",
        "latency_budget": "Latency budget",
        "latency_loop": "Optimisation loop",
        "providers": "Provider comparison",
        "rag": "RAG ablation and answer quality",
        "scope": "KB-only scope policy",
        "memory": "Memory",
        "security": "Security (guard ablation)",
        "asr_wer": "ASR WER by dataset",
        "asr_snr": "ASR WER vs SNR",
        "e2e_noise": "End-to-end under noise",
        "loadtest": "Load test",
        "bargein": "Barge-in stop latency",
    }
    md = [
        "# Results summary",
        "",
        "Generated by `scripts/report.py` from `results/*.json`. All data and audio are synthetic.",
        "",
    ]
    for k, v in sections.items():
        md += [f"## {titles[k]}", "", v, ""]
    figs = sorted(FIG.glob("*.png")) if FIG.exists() else []
    md += ["## Figures", ""] + [f"![{p.stem}](figures/{p.name})" for p in figs]
    (RES / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote results/summary.md and", len(figs), "figures")
    if README.exists():
        text = README.read_text(encoding="utf-8")
        n = 0
        for k, v in sections.items():
            pat = re.compile(rf"(<!-- BEGIN:{k} -->\n).*?(\n<!-- END:{k} -->)", re.S)
            text, c = pat.subn(lambda m, v=v: m.group(1) + v + m.group(2), text)
            n += c
        README.write_text(text, encoding="utf-8")
        print(f"updated {n} README blocks")


if __name__ == "__main__":
    main()
