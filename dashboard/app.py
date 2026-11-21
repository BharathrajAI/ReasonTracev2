"""ReasonTrace dashboard.   streamlit run dashboard/app.py

Three pages: audit one answer (report style), benchmark results (charts), how it works.
Benchmark examples are instant on a machine that already ran the evaluation (answers come from the LLM cache);
a brand-new input calls the models (minutes on a CPU laptop).
"""
from __future__ import annotations
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from dashboard import viewmodel as vm

CSS = """
<style>
header[data-testid="stHeader"], .stDeployButton, #MainMenu {display:none !important;}
.block-container {padding-top: 1rem; max-width: 1400px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.rt-hero {background: linear-gradient(90deg,#0B5CAD,#118DFF); color:#fff; padding: 18px 24px; border-radius: 10px; margin-bottom: 14px;}
.rt-hero h1 {color:#fff; margin:0; font-size: 1.7rem;} .rt-hero p {margin: 4px 0 0 0; opacity:.92; font-size:.95rem;}
.rt-kpis {display:grid; grid-template-columns: repeat(auto-fit, minmax(170px,1fr)); gap: 12px; margin: 6px 0 14px 0;}
.rt-kpi {background:#fff; border-radius:8px; padding:12px 16px; border-left:6px solid #118DFF; box-shadow: 0 1px 3px rgba(0,0,0,.12);}
.rt-kpi .v {font-size:2rem; font-weight:700; line-height:1.1; color:#201F1E;} .rt-kpi .l {font-size:.8rem; color:#605E5C; margin-top:2px;}
.rt-banner {border-radius:8px; padding:14px 18px; margin: 4px 0 12px 0; color:#201F1E; border-left:8px solid;}
.rt-banner .h {font-size:1.25rem; font-weight:700;} .rt-banner ul {margin: 6px 0 0 18px; padding:0;}
.rt-card {background:#fff; border-radius:8px; padding:12px 16px; margin-bottom:10px; box-shadow: 0 1px 3px rgba(0,0,0,.12); border-left:6px solid;}
.rt-row {display:flex; gap:10px; align-items:center; margin-bottom:4px;}
.rt-badge {font-size:.72rem; font-weight:700; padding:2px 9px; border-radius:11px;}
.rt-num {font-size:.75rem; color:#605E5C;}
.rt-claim {font-size:1.02rem; font-weight:600; color:#201F1E;} .rt-expl {font-size:.9rem; color:#323130; margin-top:3px;}
.rt-reason {font-size:.85rem; margin-top:5px; font-weight:600;}
.rt-chip {display:inline-block; background:#EDEBE9; border-radius:11px; padding:1px 9px; font-size:.78rem; margin: 5px 6px 0 0; color:#201F1E;}
.rt-chip.old {background:#FFF4CE; text-decoration: line-through; text-decoration-color:#F2A900;}
.rt-panel {background:#fff; border-radius:8px; padding:14px 18px; box-shadow: 0 1px 3px rgba(0,0,0,.12); margin-bottom:12px;}
.rt-step {background:#fff; border-radius:8px; padding:16px; box-shadow: 0 1px 3px rgba(0,0,0,.12); min-height:165px;}
.rt-step .n {font-size:1.6rem; font-weight:700; color:#118DFF;}
.rt-legend span {display:inline-block; padding:2px 10px; border-radius:11px; font-size:.78rem; font-weight:700; margin:3px 8px 3px 0;}
</style>
"""
E = html.escape


def _fg(bg: str) -> str:
    r, g, b = int(bg[1:3], 16), int(bg[3:5], 16), int(bg[5:7], 16)
    return "#201F1E" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "#FFFFFF"


def kpi_row(items: list[tuple]) -> None:
    cells = "".join(f'<div class="rt-kpi" style="border-left-color:{c}"><div class="v">{E(str(v))}</div>'
                    f'<div class="l">{E(l)}</div></div>' for v, l, c in items)
    st.markdown(f'<div class="rt-kpis">{cells}</div>', unsafe_allow_html=True)


def claim_card(c: dict, result: dict) -> str:
    label, color = vm.DIAG.get(c["diagnosis"], ("Could not assess", "#C8C6C4"))
    mem = {m["id"]: m for m in result["memories"]}
    chips = "".join(f'<span class="rt-chip{" old" if mem[i]["superseded"] else ""}">{E(i)} · “{E(mem[i]["text"])}”</span>'
                    for i in dict.fromkeys(c["responsible_memory_ids"] + c["contradicted_memory_ids"]) if i in mem)
    note = vm.reasoning_note(c)
    rcol = vm.REASON.get(c["reasoning"], ("", "#605E5C"))[1]
    return (f'<div class="rt-card" style="border-left-color:{color}">'
            f'<div class="rt-row"><span class="rt-badge" style="background:{color};color:{_fg(color)}">{E(label)}</span>'
            f'<span class="rt-num">Claim {c["index"] + 1}</span></div>'
            f'<div class="rt-claim">{E(c["claim"])}</div><div class="rt-expl">{E(vm.explain_claim(c, result))}</div>'
            + (f'<div>{chips}</div>' if chips else "")
            + (f'<div class="rt-reason" style="color:{rcol}">⛓ {E(note)}</div>' if note else "") + "</div>")


def _graph(result: dict) -> str:
    """Only the claims that take part in a reasoning link, drawn premise -> conclusion, left to right."""
    esc = lambda t: t.replace('"', "'")
    linked = {c["index"] for c in result["claims"] if c["premises"]} | {p for c in result["claims"] for p in c["premises"]}
    out = ['digraph R { rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.9; '
           'node [shape=box, style="rounded,filled", fontsize=11, fontname="Helvetica", margin="0.15,0.08"]; '
           'edge [fontsize=10, fontname="Helvetica"];']
    for c in result["claims"]:
        if c["index"] in linked:
            col = vm.DIAG.get(c["diagnosis"], ("", "#C8C6C4"))[1]
            out.append(f'c{c["index"]} [label="Claim {c["index"] + 1}\\n{esc(c["claim"][:48])}", fillcolor="{col}", fontcolor="{_fg(col)}"];')
    for c in result["claims"]:
        for p in c["premises"]:
            out.append(f'c{p} -> c{c["index"]} [label="  because  "];')
    return "\n".join(out) + "\n}"


def render_audit(result: dict) -> None:
    level, headline, bullets = vm.verdict(result)
    bg, bar = {"ok": ("#DFF6DD", "#3BA55D"), "warn": ("#FFF4CE", "#F2A900"), "bad": ("#FDE7E9", "#D64550")}[level]
    icon = {"ok": "✅", "warn": "⚠️", "bad": "⛔"}[level]
    lis = "".join(f"<li>{E(b)}</li>" for b in bullets)
    st.markdown(f'<div class="rt-banner" style="background:{bg};border-left-color:{bar}"><div class="h">{icon} {E(headline)}</div>'
                + (f"<ul>{lis}</ul>" if lis else "") + "</div>", unsafe_allow_html=True)

    k = vm.kpis(result)
    kpi_row([(k["claims"], "Claims checked", "#118DFF"), (k["from_memory"], "Come from memory", "#0B5CAD"),
             (k["knowledge"], "General knowledge", "#12B5B0"), (k["attention"], "Need attention", "#D64550" if k["attention"] else "#3BA55D"),
             (k["skipped"], "Skipped (not assessable)", "#C8C6C4"), (k["requests"], "Model requests used", "#8A8886")])

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("##### The answer")
        st.markdown(f'<div class="rt-panel"><b>Question:</b> {E(result["question"])}<br><b>Answer:</b> {E(result["answer"])}</div>', unsafe_allow_html=True)
    with right:
        st.markdown("##### Where the claims come from")
        dist = vm.distribution(result)
        if len(dist):
            donut = (alt.Chart(dist).mark_arc(innerRadius=55, outerRadius=95)
                     .encode(theta="count:Q", color=alt.Color("label:N", scale=alt.Scale(domain=list(dist["label"]), range=list(dist["color"])),
                                                           legend=alt.Legend(title=None, orient="right", labelLimit=210)),
                             tooltip=["label", "count"]).properties(height=210))
            st.altair_chart(donut, width="stretch")

    st.markdown("##### Claim by claim")
    for c in result["claims"]:
        st.markdown(claim_card(c, result), unsafe_allow_html=True)
    if not result["claims"]:
        st.info("The answer contained no claims that could be checked.")

    inf = vm.influence_matrix(result)
    if len(inf):
        st.markdown("##### Which memories matter for each claim")
        h = max(120, 38 * inf["memory"].nunique() + 60)
        heat = (alt.Chart(inf).mark_rect(cornerRadius=3, stroke="white", strokeWidth=2)
                .encode(x=alt.X("claim:N", title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("memory:N", title=None, sort=None, axis=alt.Axis(labelLimit=380)),
                        color=alt.Color("effect:N", title="Effect", scale=alt.Scale(domain=list(vm.EFFECT_COLORS), range=list(vm.EFFECT_COLORS.values()))),
                        tooltip=["memory", "claim", "effect", "claim_text"]).properties(height=h))
        st.altair_chart(heat, width="stretch")
        st.caption("“Needed” means the answer stops saying this when that memory is removed. “Enough alone” means that memory by itself produces the claim.")

    if result["links"]:
        st.markdown("##### How the answer reasons")
        st.graphviz_chart(_graph(result))

    with st.expander("Evidence: what the assistant answered when the memories were changed"):
        st.dataframe(vm.views_table(result), hide_index=True, width="stretch")
    st.caption(f"ReasonTrace {result['version']} · {result['cost']['real_app_calls'] + result['cost']['real_judge_calls']} of "
               f"{result['cost']['app_requests'] + result['cost']['judge_requests']} model requests were new (the rest came from the cache).")
    st.download_button("⬇ Download this audit (JSON)", json.dumps(result, indent=1), "reasontrace_audit.json", "application/json")


@st.cache_data(show_spinner=False)
def _load_results(path: str, mtime: float):
    d, recs = vm.load_records(path)
    return d, recs, vm.system_df(recs, d["tau"]), vm.category_df(recs)


def render_results() -> None:
    folder = ROOT / "experiments/results"
    files = vm.list_result_files(folder) if folder.exists() else []
    if not files:
        st.info("No saved evaluation results found in experiments/results. Run `python scripts/run_eval.py --split dev` first.")
        return
    default = vm.default_result_file(files)
    names = [f.name for f in files]
    pick = st.selectbox("Evaluation run", names, index=names.index(default.name) if default else 0,
                        help="Newest end-to-end test run is preselected.")
    path = folder / pick
    d, recs, sysdf, catdf = _load_results(str(path), path.stat().st_mtime)
    kp = vm.eval_kpis(d, recs)
    rt = sysdf[sysdf.key == "reasontrace"].iloc[0]
    ep = sysdf[sysdf.key == "entail_pipeline"].iloc[0]
    pct = lambda v: "n/a" if v is None or pd.isna(v) else f"{v:.0%}"
    kpi_row([(kp["cases"], f"{d['split'].capitalize()} cases ({d.get('mode', 'end_to_end').replace('_', '-')})", "#118DFF"),
             (f"{kp['matched']}/{kp['labeled']}", "Labelled claims found in answers", "#8A8886"),
             (pct(rt["Diagnosis accuracy"]), "ReasonTrace: correct diagnoses", "#3BA55D"),
             (pct(ep["Diagnosis accuracy"]), "Reads-memories-only: correct diagnoses", "#F2A900"),
             (f"{kp['requests_per_case']:.0f}" if kp["requests_per_case"] else "n/a", "Model requests per case", "#D64550")])

    c1, c2 = st.columns(2, gap="large")
    pal = alt.Scale(domain=list(vm.SYSTEMS.values()), range=["#118DFF", "#7FB8F2", "#F2A900", "#12B5B0", "#8A8886", "#C8C6C4"])
    for col, metric, title in ((c1, "Diagnosis accuracy", "Correct diagnoses"), (c2, "Memory attribution F1", "Naming the right memories (F1)")):
        with col:
            st.markdown(f"##### {title}")
            data = sysdf.dropna(subset=[metric]).sort_values(metric, ascending=False)
            order = list(data["System"])
            bars = (alt.Chart(data).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X(f"{metric}:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)),
                y=alt.Y("System:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
                color=alt.Color("System:N", scale=pal, legend=None), tooltip=["System", alt.Tooltip(f"{metric}:Q", format=".0%")]))
            text = bars.mark_text(align="left", dx=4).encode(text=alt.Text(f"{metric}:Q", format=".0%"))
            st.altair_chart((bars + text).properties(height=34 * len(data) + 20), width="stretch")

    st.markdown("##### Where the approaches differ: correct diagnoses by scenario")
    if len(catdf):
        sysorder = [vm.SYSTEMS[s] for s in ("reasontrace", "loo_only", "placebo_veto", "entail_pipeline")]
        base = alt.Chart(catdf[catdf.System.isin(sysorder)]).encode(
            x=alt.X("System:N", sort=sysorder, title=None, axis=alt.Axis(labelAngle=-20, labelLimit=240)),
            y=alt.Y("Scenario:N", title=None, axis=alt.Axis(labelLimit=330)))
        heat = base.mark_rect(stroke="white", strokeWidth=2).encode(
            color=alt.Color("share:Q", title="Correct", scale=alt.Scale(domain=[0, 1], range=["#D64550", "#F2C80F", "#3BA55D"]), legend=alt.Legend(format="%")),
            tooltip=["Scenario", "System", "label"])
        st.altair_chart((heat + base.mark_text(fontSize=12).encode(text="label:N")).properties(height=30 * catdf.Scenario.nunique() + 50), width="stretch")
        st.caption("Green means correct on every claim in that scenario. The “reads memories only” pipeline struggles where a claim depends on memory "
                   "without being stated in it. These scenarios were designed to test exactly that.")

    with st.expander("Exact numbers with 95% intervals"):
        st.dataframe(pd.DataFrame([{"System": r.System, **{m: (f"{v:.2f} [{r.interval[k][0]:.2f}, {r.interval[k][1]:.2f}]" if v == v and v is not None else "n/a")
                                                           for k, m, v in (("diag_acc", "Diagnosis accuracy", r["Diagnosis accuracy"]),
                                                                           ("attr_F1", "Attribution F1", r["Memory attribution F1"]),
                                                                           ("dep_acc", "Dependence accuracy", r["Dependence accuracy"]))
                                                           if k in r.interval}} for _, r in sysdf.iterrows()]), hide_index=True, width="stretch")
    miss = [r for r in recs if not r.matched]
    if miss:
        with st.expander(f"{len(miss)} labelled claims were never produced by the assistant (not scored)"):
            st.dataframe(pd.DataFrame([{"Case": r.case_id, "Expected claim": r.label_claim} for r in miss]), hide_index=True, width="stretch")


def render_how() -> None:
    st.markdown("#### How ReasonTrace works")
    steps = [("1", "Split the answer", "The answer is cut into single factual claims, such as “Bharath lives in Chennai”."),
             ("2", "Change the memory", "The assistant is asked again with each memory removed, with each memory alone, and with none."),
             ("3", "See what changes", "A claim that disappears without a memory depends on it. One that stays came from general knowledge."),
             ("4", "Check and explain", "Outdated or ignored memories are flagged, general knowledge is checked against a trusted graph, and stated reasoning is verified.")]
    cols = st.columns(4, gap="medium")
    for col, (n, t, body) in zip(cols, steps):
        col.markdown(f'<div class="rt-step"><div class="n">{n}</div><b>{E(t)}</b><div style="font-size:.88rem;margin-top:4px">{E(body)}</div></div>', unsafe_allow_html=True)
    st.markdown("#### What the colours mean")
    legend = "".join(f'<span style="background:{c};color:{_fg(c)}">{E(l)}</span>' for l, c in vm.GROUP_COLOR.items())
    st.markdown(f'<div class="rt-legend">{legend}</div>', unsafe_allow_html=True)
    st.markdown("""
* **From current memory**: the claim comes from a memory that is still valid.
* **From outdated memory**: it comes from a memory that a newer one replaced. If the claim is about the present, the assistant used old information. A statement about the past can be fine.
* **Ignored a memory**: the claim contradicts what is stored, and it did not come from memory at all.
* **General knowledge**: not from memory. *Verified* means the trusted knowledge graph confirms it. *Unverified* means the graph is silent, which is not the same as wrong.
* **Reasoning**: when the answer gives reasons, each conclusion is checked. It can hold, not follow from its reasons, or inherit a problem from a premise.
""")
    st.caption("Limits: evaluated on a synthetic benchmark with small open models; memory-update links must be supplied; each audit needs about 20 model requests.")


def _clean(v):
    return None if (v is None or (isinstance(v, float) and pd.isna(v)) or v == "") else v


@st.cache_resource
def _presets():
    from serve.service import preset_cases
    return {f"{vm.scenario_label(c.category)}  ·  {c.case_id}": c for c in sorted(preset_cases(), key=lambda c: (vm.scenario_label(c.category), c.case_id))}


def _load_preset(name: str, audit_controlled: bool):
    from reasontrace.evaluation import audit_answer
    case, ss = _presets()[name], st.session_state
    ss.question, ss.profile = case.question, case.app_behavior
    ss.mem_rows = [{"id": m.id, "text": m.text, "created_at": m.created_at, "supersedes": m.supersedes or ""} for m in case.memories]
    ss.editor_ver += 1
    ss.given_answer = (audit_answer(case) or "") if audit_controlled else ""
    ss.result = None


def main() -> None:
    from reasontrace.app_profiles import PROFILES
    from reasontrace.config import load_config
    from reasontrace.llm.parsing import ParseError
    from serve.service import AuditInputError, AuditOptions, KG_CHOICES, audit, build_clients, make_reasontrace, normalize_memories
    import reasontrace

    st.set_page_config(page_title="ReasonTrace", page_icon="🔍", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    cfg, ss = load_config(), st.session_state
    ss.setdefault("editor_ver", 0); ss.setdefault("given_answer", ""); ss.setdefault("profile", "faithful"); ss.setdefault("result", None)
    ss.setdefault("mem_rows", [{"id": "m1", "text": "Bharath lives in Chennai", "created_at": 1.0, "supersedes": ""},
                               {"id": "m2", "text": "Bharath moved to Bangalore", "created_at": 2.0, "supersedes": "m1"},
                               {"id": "m3", "text": "Bharath likes Python", "created_at": 3.0, "supersedes": ""}])
    ss.setdefault("question", "Where does Bharath currently live?")

    st.markdown(f'<div class="rt-hero"><h1>🔍 ReasonTrace</h1><p>Where did each statement in an AI answer come from: a stored memory, '
                f'an outdated one, or general knowledge? &nbsp;·&nbsp; v{E(reasontrace.__version__)} &nbsp;·&nbsp; '
                f'assistant {E(cfg.app_model)} &nbsp;·&nbsp; judge {E(cfg.judge_model)}</p></div>', unsafe_allow_html=True)

    tab_audit, tab_eval, tab_how = st.tabs(["🔎  Audit an answer", "📊  Benchmark results", "💡  How it works"])
    with tab_audit:
        with st.expander("① Set up the audit", expanded=ss.result is None):
            presets = _presets()
            a, b, c = st.columns([3, 2, 1], gap="medium")
            names = list(presets)
            default = next((i for i, n in enumerate(names) if "stale_buggy_00" in n), 0)
            choice = a.selectbox("Start from an example", names, index=default)
            audit_controlled = b.checkbox("Audit the prepared answer (reasoning examples)")
            c.write(""); c.write("")
            c.button("Load example", on_click=_load_preset, args=(choice, audit_controlled), width="stretch")
            st.text_input("Question", key="question")
            st.markdown("**What the assistant remembers** — add, edit or delete rows. “Replaces” holds the ID of the older memory this one updates.")
            edited = st.data_editor(pd.DataFrame(ss.mem_rows), num_rows="dynamic", hide_index=True, width="stretch", key=f"editor_{ss.editor_ver}",
                                    column_config={"id": st.column_config.TextColumn("ID", width="small"),
                                                   "text": st.column_config.TextColumn("Memory", width="large"),
                                                   "supersedes": st.column_config.TextColumn("Replaces (ID)", width="small"),
                                                   "created_at": None})
            with st.expander("⚙ Advanced settings"):
                x, y = st.columns(2)
                kg_label = x.selectbox("Knowledge graph", list(KG_CHOICES))
                profile = y.selectbox("Assistant behaviour (simulated)", sorted(PROFILES), key="profile", format_func=lambda k: vm.PROFILES.get(k, k))
                sufficiency = x.toggle("Test each memory alone (finds redundant support)", True)
                reasoning = y.toggle("Check the answer's stated reasoning", True)
                placebo = x.toggle("Record the unrelated-memory control", True)
                st.text_area("Audit this answer instead of letting the assistant answer (optional)", key="given_answer", height=70)
            st.caption("Examples are instant when this computer has already run the evaluation. A new input needs about 20 model requests, "
                       "which can take several minutes on a laptop CPU.")
            run = st.button("▶  Run audit", type="primary", key="run")
        if run:
            try:
                rows = [{k: _clean(v) for k, v in r.items()} for r in edited.to_dict("records") if _clean(r.get("text"))]
                memories = normalize_memories(rows)
                with st.status("Auditing…", expanded=True) as status:
                    counter, box = {"app": 0, "judge": 0}, st.empty()

                    def on_request(label):
                        counter[label] += 1
                        box.write(f"Model requests so far: {counter['app']} assistant, {counter['judge']} judge (cached ones are instant)")
                    app_llm, judge_llm = build_clients(cfg, on_request)
                    rt = make_reasontrace(app_llm, judge_llm, AuditOptions(sufficiency, placebo, reasoning, profile, KG_CHOICES[kg_label]))
                    ss.result = audit(ss.question, memories, rt, ss.given_answer or None)
                    status.update(label="Done", state="complete")
                st.rerun()                      # redraw with the setup panel collapsed and the report on top
            except AuditInputError as e:
                st.error(f"Please check your input: {e}")
            except ParseError as e:
                st.error(f"The judge model returned unusable output: {e}")
            except Exception as e:
                st.error(f"Could not run the audit ({type(e).__name__}: {e}). Is Ollama running and are the models installed? "
                         "Run `python scripts/check_setup.py`. Examples that were cached still work offline.")
        if ss.result:
            render_audit(ss.result)
        else:
            st.info("Pick an example or write your own case above, then press **Run audit**.")
        up = st.file_uploader("…or open a saved audit (JSON)", type="json")
        if up:
            render_audit(json.load(up))
    with tab_eval:
        render_results()
    with tab_how:
        render_how()


if __name__ == "__main__":
    main()
