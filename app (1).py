"""SPECTRE: molecular identification from tandem mass spectra.

A Streamlit summary of the SPECTRE project for the Enveda CASMI 2026 Kaggle
competition. The app holds summary figures and equations only. It contains no
competition data, no spectra and no model weights.

Run locally:  streamlit run app.py
"""

import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------
# Edit these once the final standings are known. Leave a value as None and the
# app shows "to be added" instead of a number.
# --------------------------------------------------------------------------
AUTHOR = "Isaiah Washington - Applied Mathematics and Data Science"
FINAL = {
    "private_score": 0.364,      # final private leaderboard MRR@25
    "final_rank": None,         # e.g. "123 of 456"
    "pick4res": None,           # public score of spectre-r531-pick4res
    "pickemres": None,          # public score of spectre-r531-pickemres
}
WRAP_UP_URL = None              # link to the written report, if you publish one

INK = "#1f3a5f"       # base series
ACCENT = "#c8553d"    # highlighted series
MUTED = "#9aa5b1"     # reference series

st.set_page_config(page_title="SPECTRE | CASMI 2026", page_icon="🧪", layout="wide")


# ------------------------------- helpers ----------------------------------
def fmt(value, digits=3):
    return "to be added" if value is None else f"{value:.{digits}f}"


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def hbar(df, value, label, group=None, colors=None, x_title="", domain=None, height=None):
    """Horizontal bar chart with the value printed at the end of each bar."""
    x_scale = alt.Scale(domain=domain) if domain else alt.Scale()
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X(f"{value}:Q", title=x_title, scale=x_scale),
        tooltip=[alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q")],
    )
    if group and colors:
        bars = base.mark_bar().encode(
            color=alt.Color(
                f"{group}:N",
                scale=alt.Scale(domain=list(colors.keys()), range=list(colors.values())),
                legend=alt.Legend(title=None, orient="bottom"),
            )
        )
    else:
        bars = base.mark_bar(color=INK)
    text = base.mark_text(align="left", dx=4, color="#333333").encode(text=alt.Text(f"{value}:Q"))
    chart = bars + text
    if height:
        chart = chart.properties(height=height)
    return chart


def table(rows, columns):
    st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True)


# -------------------------------- pages -----------------------------------
def page_overview():
    st.title("SPECTRE")
    st.subheader("Identifying molecules from tandem mass spectra · Enveda CASMI 2026")
    st.caption(f"{AUTHOR} · September 30 to December 14, 2026")

    st.markdown(
        "SPECTRE ranks candidate 2D structures for molecules measured by LC-MS/MS, "
        "aimed at natural products that may be absent from every training set and "
        "database. Over roughly 175 numbered experiments it moved from a mathematical "
        "theory of candidate graphs, through validation on fresh Enveda standards, to a "
        "reranking stack built on a public competition pipeline and published neural judges."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best public score", "0.531", help="The public 0.531 notebook with SPECTRE's pick cell; the pick cell added nothing, so the score belongs to the public notebook.")
    c2.metric("SPECTRE's AS355 stack", "0.521", help="Public MRR@25 of the AS355 pipeline with neural judges.")
    c3.metric("Early SPECTRE submission", "0.124", help="Public MRR@25 before the neural judges were added.")
    c4.metric("Final private score", fmt(FINAL["private_score"]))

    st.markdown("#### What the project found")
    st.markdown(
        "- Changes that gained on the development panels did not gain on Kaggle. Every "
        "SPECTRE addition to the AS355 base scored between 0.495 and 0.517, against 0.521 for the base.\n"
        "- The leading explanation is that the hidden test's misses are mostly structures "
        "the system never generates. This is an explanation, not an established result: "
        "the panels cannot show how the hidden test differs.\n"
        "- If it holds, further gains need new chemical evidence, not new ways of combining "
        "the scores already in the stack."
    )
    st.info(
        "This app shows summary figures and equations only. Competition data is used under "
        "the competition rules and is not redistributed here. The neural judges are published "
        "models by other researchers; see Credits."
    )
    if WRAP_UP_URL:
        st.markdown(f"Full written report: [{WRAP_UP_URL}]({WRAP_UP_URL})")


def page_metric():
    st.title("The problem and the metric")
    st.markdown(
        "Each test molecule receives up to 25 ranked structures from its tandem mass spectra "
        "alone. A correct structure at rank *r* earns 1/*r*; beyond rank 25 it earns nothing. "
        "A match is judged on 2D connectivity: the first 14 characters of the InChIKey after "
        "tautomer canonicalization."
    )
    st.latex(r"\mathrm{MRR@25}=\frac{1}{N}\sum_{i=1}^{N}\frac{\mathbb{1}[r_i\le 25]}{r_i}")

    st.markdown("#### What a rank is worth")
    left, right = st.columns([1, 2])
    with left:
        old = st.slider("Current rank of the correct structure (26 = not in the list)", 1, 26, 4)
        new = st.slider("New rank", 1, 26, 2)
        rr = lambda r: 0.0 if r > 25 else 1.0 / r
        st.metric("Change for this molecule", f"{rr(new) - rr(old):+.3f}")
        st.caption("Rank 2 to rank 1 is worth 0.5, the same as placing a missing structure at rank 2.")
    with right:
        df = pd.DataFrame({"rank": list(range(1, 26)), "credit": [1.0 / r for r in range(1, 26)]})
        st.altair_chart(
            alt.Chart(df).mark_bar(color=INK).encode(
                x=alt.X("rank:O", title="Rank of the correct structure"),
                y=alt.Y("credit:Q", title="Credit (1 / rank)"),
                tooltip=["rank", alt.Tooltip("credit:Q", format=".3f")],
            ).properties(height=260)
        )

    st.markdown("#### Coverage caps the score")
    st.markdown(
        "A correct structure that is missing from the list scores zero however good the "
        "ordering is. If the candidate lists contain the correct structure for *K* of *N* molecules:"
    )
    st.latex(r"\mathrm{MRR@25}\le\frac{K}{N}")
    st.latex(
        r"1-\mathrm{MRR}=\underbrace{P(\text{correct structure absent})}_{\text{coverage}}"
        r"+\underbrace{\textstyle\sum_{r=2}^{25}P(r)\,\bigl(1-\tfrac{1}{r}\bigr)}_{\text{ordering}}"
    )
    st.markdown(
        "Measured example, 58 out-of-pool molecules on the c1 tuning half "
        "(local run of the public 0.531 notebook):"
    )
    df = pd.DataFrame(
        {
            "case": [
                "Measured",
                "If every correct structure the generated tier ranks first became rank 1",
                "If every correct structure the generated tier holds became rank 1 (46 of 58)",
            ],
            "MRR": [0.231, 0.430, 0.793],
        }
    )
    st.altair_chart(hbar(df, "MRR", "case", x_title="MRR@25 on the 58 molecules", domain=[0, 1], height=170))


def page_foundations():
    st.title("Foundations")
    st.markdown(
        "SPECTRE began on September 30, 2026 as an arithmetic-first reconstruction system, "
        "not a machine-learning ranker. Neural judges entered only in early December. The "
        "early work treated identification as an inverse problem and kept every fragment "
        "explanation as an object separate from the graph that supports it."
    )
    st.latex(r"G^{*}=\underset{G\in\mathcal{C}}{\arg\max}\;\Phi(G,S),\qquad S=\{(m_i,I_i)\}_{i=1}^{n}")

    tab_x4, tab_cyc, tab_jensen, tab_scores = st.tabs(
        ["X4 joint cut budget", "Cyclic controls", "Intensity identity", "Scores before the competition pipeline"]
    )

    with tab_x4:
        st.markdown(
            "A witness places a child fragment inside an intermediate fragment. It has two cut "
            "sizes: *r*, the bonds leaving the intermediate fragment, and *t*, the bonds between "
            "the child and the loss region. X4 requires **one** witness to meet both budgets, so "
            "two separately favorable witnesses cannot be combined into one that does not exist."
        )
        st.latex(r"B(R,T)=\mathbb{1}\{\exists\,w:\ r_w\le R\ \wedge\ t_w\le T\}")
        st.markdown("Edit the witnesses and watch the budget grid:")
        default = pd.DataFrame({"witness": ["A", "B"], "r": [1, 2], "t": [2, 1]})
        w = st.data_editor(default, num_rows="dynamic", hide_index=True, key="x4")
        try:
            pairs = [(int(r), int(t)) for r, t in zip(w["r"], w["t"]) if pd.notna(r) and pd.notna(t)]
        except (TypeError, ValueError):
            pairs = []
        budgets = [(1, 1), (1, 2), (2, 1), (2, 2)]
        bits = [int(any(r <= R and t <= T for r, t in pairs)) for R, T in budgets]
        a, b = st.columns(2)
        with a:
            table([[f"({R}, {T})", bit] for (R, T), bit in zip(budgets, bits)], ["Budget (R, T)", "B"])
        with b:
            st.metric("Profile", "".join(str(x) for x in bits))
            if pairs:
                naive = (min(p[0] for p in pairs), min(p[1] for p in pairs))
                attained = any(p[0] <= naive[0] and p[1] <= naive[1] for p in pairs)
                st.write(f"Coordinate-wise minimum: {naive}")
                if attained:
                    st.success("One witness attains it, so minimizing each cut separately is safe here.")
                else:
                    st.warning("No single witness attains it. Minimizing each cut separately would report evidence that does not exist.")
        st.caption(
            "B never decreases as budgets relax, so only six complete profiles are possible "
            "(0000, 0001, 0011, 0101, 0111, 1111) and two branches give at most 36 combinations."
        )

    with tab_cyc:
        st.markdown(
            "RCS1 asked whether a candidate's fragment support is specific to the measured "
            "spectrum or an artifact of a large theoretical fragment alphabet. Each peak mass is "
            "rotated by a whole number of daltons, keeping its fractional part, and the real "
            "matching count is compared with the average over all rotations."
        )
        st.latex(r"\tau_d(m)=1+\bigl((m-1+d)\bmod L\bigr),\qquad L=\lfloor P\rfloor-1,\quad m\in[1,L+1)")
        st.latex(r"Z_G=L\,n_G(0)-\sum_{d=0}^{L-1}n_G(d)")
        c1, c2, c3 = st.columns(3)
        P = c1.number_input("Precursor mass P", min_value=50.0, max_value=2000.0, value=301.14, step=0.01)
        L = int(math.floor(P)) - 1
        m = c2.number_input("Peak mass m", min_value=1.0, max_value=2000.0, value=153.02, step=0.01)
        d = c3.slider("Shift d", 0, max(L - 1, 1), 0)
        if 1 <= m < L + 1:
            shifted = 1 + ((m - 1 + d) % L)
            st.metric(f"τ_{d}(m) with L = {L}", f"{shifted:.4f}")
            st.caption("The fractional part is unchanged, and d = 0 leaves the mass where it was.")
        else:
            st.warning(f"m must lie in [1, {L + 1}). A peak outside that range would be wrapped even at d = 0, which is why the domain restriction matters.")
        st.markdown("RCS1 scored 0.420 on the expanded pool and did not meet its advancement criteria.")

    with tab_jensen:
        st.markdown(
            "Averaging square-root intensities and squaring the result underestimates the mean "
            "intensity by exactly the variance of the square roots."
        )
        st.latex(r"\mathbb{E}[I]-\bigl(\mathbb{E}[\sqrt{I}]\bigr)^{2}=\operatorname{Var}(\sqrt{I})\ \ge 0")
        spread = st.slider("Spread of simulated intensities (log scale)", 0.0, 2.0, 0.8, 0.05)
        rng = np.random.default_rng(7)
        I = np.exp(rng.normal(0.0, spread, 5000))
        root = np.sqrt(I)
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean intensity", f"{I.mean():.4f}")
        c2.metric("(mean of √I)²", f"{root.mean() ** 2:.4f}")
        c3.metric("Var(√I) = the gap", f"{root.var():.4f}")
        st.caption("Simulated values for illustration. The more intensity varies between observations, the more this aggregation suppresses it.")

    with tab_scores:
        st.markdown(
            "Each row is a separate benchmark with its own molecules and candidate pool, so rows "
            "should not be compared with each other. The highest numbers came from small exposed "
            "sets where answers were visible during development."
        )
        table(
            [
                ["Exposed development, October", "Stored retrieval 0.329; X4 0.700 original pool, 0.622 expanded; X14 0.714 expanded", "10 exposed molecules"],
                ["Exposed development, November 1 to 13", "RCS1 0.420 and ACR1 0.456 expanded (both failed); pooled boundary correction 0.750", "Same 10"],
                ["Exposed development, November 19", "0.853 rising to 1.000, each rule built with answers visible", "Same 10"],
                ["S2-M3-B0, October 25", "Proxy 0.752; 0.647 with same-source references excluded", "64 training-derived molecules"],
                ["Retrospective CASMI 2022", "249 of 249 judged features first, evidence chosen after outcomes were known", "CASMI 2022"],
                ["R61", "0.125 to 0.234 with fragment evidence", "32 public masked acquisitions"],
                ["R139", "0.367 pooled", "400 molecules, two fresh Enveda panels"],
                ["R147", "0.404 for the R144 comparator; no gain", "600 new identities"],
                ["R166", "0.183", "48 fresh Enveda standards"],
                ["R168 wider", "0.165 on AS; 0.209 on AU, the last fresh score", "48 fresh standards each"],
                ["R175", "AP 0.516, AQ 0.260; natural products 0.080 to 0.219 with a source prior", "48 each; 250 natural products"],
            ],
            ["Phase", "Result (MRR@25 unless stated)", "Data"],
        )
        st.caption("The fresh Enveda standards are the honest prospective tests. The 0.50 gate on fresh standards was never passed; the best fresh score was 0.209.")


def page_pipeline():
    st.title("The final pipeline")
    st.markdown(
        "The competition stack combines two candidate sources, retrieved catalog structures "
        "and generated structures, and decides between them at a gated merge."
    )
    st.graphviz_chart(
        """
        digraph {
            rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef2f7", color="#1f3a5f", fontname="Helvetica"];
            spectra [label="Tandem spectra"];
            retrieve [label="Catalog retrieval"];
            generate [label="Generated tier\\n(biotransformation steps)"];
            judges [label="Neural judges\\nMIST, ICEBERG, GLACIER,\\nFLARE, MS-AGG, FIORA"];
            merge [label="Linked merge\\n(gated)", fillcolor="#f6dcd5", color="#c8553d"];
            out [label="Top 25 structures"];
            spectra -> retrieve -> judges -> merge;
            spectra -> generate -> merge;
            merge -> out;
        }
        """
    )
    st.caption("The merge is the decisive step: it controls whether a generated candidate can displace the list's leader.")

    tab_slate, tab_merge, tab_blend = st.tabs(["Slate-ordering equation", "Linked merge", "Blending and flippability"])

    with tab_slate:
        st.markdown("Found by a search over about 995 candidate formulas. It orders the generated candidates for one molecule.")
        st.latex(r"\mathrm{score}(c)=\mathrm{hound}(c)^{2}\cdot\sqrt{\mathrm{anchor}(c)}\cdot\sqrt{\mathrm{npar}(c)}")
        st.markdown(
            "- **hound**: score-weighted mean structural similarity of the candidate to the 25 nearest spectral relatives\n"
            "- **anchor**: closest similarity to the list's current top five\n"
            "- **npar**: number of known molecules one biotransformation step away"
        )
        cols = st.columns(2)
        scores = []
        for i, col in enumerate(cols):
            with col:
                st.markdown(f"**Candidate {'AB'[i]}**")
                h = st.slider("hound", 0.0, 1.0, [0.55, 0.45][i], 0.01, key=f"h{i}")
                a = st.slider("anchor", 0.0, 1.0, [0.40, 0.80][i], 0.01, key=f"a{i}")
                n = st.slider("npar", 0, 10, [1, 3][i], key=f"n{i}")
                s = h ** 2 * math.sqrt(a) * math.sqrt(n)
                scores.append(s)
                st.metric("score", f"{s:.4f}")
        if scores[0] != scores[1]:
            st.write(f"Candidate {'A' if scores[0] > scores[1] else 'B'} is ordered first.")
        st.caption("With this equation the first pick was the correct structure 27% of the time, against 18% for the earlier rank-sum.")

    with tab_merge:
        st.markdown("A logistic model estimates the probability that the first generated pick is correct (fitted on 592 molecules).")
        st.latex(r"p=\sigma\Bigl(\beta_0+\sum_j\beta_j\,\frac{x_j-\mu_j}{s_j}\Bigr)")
        st.markdown("Set each feature in standard deviations from its mean:")
        c1, c2, c3 = st.columns(3)
        z1 = c1.slider("dmax: hound gap of the pick over the list (β = 1.263)", -3.0, 3.0, 0.0, 0.1)
        z2 = c2.slider("an1: anchor of the pick (β = 0.710)", -3.0, 3.0, 0.0, 0.1)
        z3 = c3.slider("n1: parent count of the pick (β = 0.833)", -3.0, 3.0, 0.0, 0.1)
        p = sigmoid(-3.234 + 1.263 * z1 + 0.710 * z2 + 0.833 * z3)
        a_r = [0.61, 0.127, 0.05, 0.046, 0.022]
        slot = next((i + 1 for i, a in enumerate(a_r) if p > a), None)
        m1, m2 = st.columns(2)
        m1.metric("P(pick is correct)", f"{p:.3f}")
        m2.metric("Inserted at", f"rank {slot}" if slot else "below rank 5")
        st.caption(
            "The pick goes to the highest slot r where p exceeds a_r, the measured chance that the "
            "list's own rank-r item is correct (0.61, 0.127, 0.05, 0.046, 0.022). An average pick "
            "has p near 0.04, so it rarely displaces the leader."
        )

    with tab_blend:
        st.markdown("Inside the generated tier, each neural scorer is z-scored within the slate and added to the tier's own score.")
        st.latex(r"\mathrm{comb}(c)=s(c)+\sum_m w_m\,z_m(c),\qquad z_m(c)=\frac{x_m(c)-\bar{x}_m}{\mathrm{sd}(x_m)}")
        st.markdown(
            "The tier's own score enters raw, so a weight has no fixed strength: it is measured "
            "against the spread of *s*, which ranged from 0.26 to 0.88 between slates. A vote of "
            "weight *w* can change the first candidate only if the top-two gap is below *w*·Δz."
        )
        flip = pd.DataFrame(
            {
                "w": ["0.05", "0.10", "0.15", "0.25", "0.375"] * 2,
                "share": [15, 28, 37, 55, 71, 37, 63, 77, 87, 95],
                "case": ["Typical vote (Δz = 1)"] * 5 + ["Upper bound (Δz = 3)"] * 5,
            }
        )
        st.altair_chart(
            alt.Chart(flip).mark_line(point=True).encode(
                x=alt.X("w:N", title="Vote weight w", sort=None),
                y=alt.Y("share:Q", title="Slates where the vote could flip rank 1 (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("case:N", scale=alt.Scale(range=[INK, MUTED]), legend=alt.Legend(title=None, orient="bottom")),
                tooltip=["w", "case", "share"],
            ).properties(height=280)
        )
        st.markdown("Rescue room against damage risk on the c1 tuning half (typical vote):")
        table([["0.03", 0, 1], ["0.05", 0, 1], ["0.10", 0, 2], ["0.15", 1, 3]], ["w", "Rank 1s a vote could fix", "Rank 1s it could break"])
        st.caption("Measured on 233 slates with a median top-two gap of 0.23. A capped extra voter had no room.")


def page_results():
    st.title("Results")
    st.markdown("#### Kaggle public leaderboard (MRR@25)")
    rows = [
        ["Public 0.531 notebook + SPECTRE pick cell", 0.531, "Public notebook"],
        ["AS355 base with neural judges", 0.521, "AS355 base"],
        ["Gated promotion", 0.517, "SPECTRE addition"],
        ["Promotion + coverage guard", 0.517, "SPECTRE addition"],
        ["Guard + pick at rank 4", 0.517, "SPECTRE addition"],
        ["Safe v2", 0.515, "SPECTRE addition"],
        ["Tail", 0.514, "SPECTRE addition"],
        ["Gate v2", 0.510, "SPECTRE addition"],
        ["Safe-deep", 0.503, "SPECTRE addition"],
        ["Gamble-deep", 0.500, "SPECTRE addition"],
        ["Keep-formula", 0.496, "SPECTRE addition"],
        ["Bold", 0.495, "SPECTRE addition"],
        ["Early SPECTRE submission", 0.124, "Before neural judges"],
    ]
    for name, key in [("spectre-r531-pick4res", "pick4res"), ("spectre-r531-pickemres", "pickemres")]:
        if FINAL[key] is not None:
            rows.insert(1, [name, FINAL[key], "Public notebook"])
    df = pd.DataFrame(rows, columns=["submission", "score", "kind"])
    st.altair_chart(
        hbar(
            df, "score", "submission", group="kind",
            colors={"Public notebook": MUTED, "AS355 base": ACCENT, "SPECTRE addition": INK, "Before neural judges": "#c9d1d9"},
            x_title="Public MRR@25", domain=[0, 0.62], height=420,
        )
    )
    st.caption(
        "The 0.531 score equals the public notebook's own score, so it is credited to that notebook. "
        "Every SPECTRE addition scored below the AS355 base. The leaderboard top on December 9 was 0.578."
    )
    c1, c2 = st.columns(2)
    c1.metric("Final private score", fmt(FINAL["private_score"]))
    c2.metric("Final rank", FINAL["final_rank"] or "to be added")

    st.markdown("#### Local panels against Kaggle")
    st.markdown(
        "Inserting SPECTRE's pick at rank 4 gained on every development panel for out-of-pool "
        "molecules and broke no correct rank 1. On Kaggle it added +0.000 on two bases."
    )
    pick = pd.DataFrame(
        {
            "panel": ["c1", "c2", "p2", "p9", "p5", "p7"],
            "gain": [0.0717, 0.0641, 0.0357, 0.0167, 0.0083, 0.0050],
        }
    )
    st.altair_chart(hbar(pick, "gain", "panel", x_title="Out-of-pool gain over AS355 (MRR@25)", domain=[0, 0.09], height=220))
    st.caption(
        "Pick hit rate among out-of-pool molecules: about 15% on p2, 17% on p9 and 2% on p7. "
        "p7 was the panel that matched Kaggle."
    )


def page_diagnosis():
    st.title("Diagnosis")
    st.markdown("#### The generated tier is often right, but rarely decides")
    funnel = pd.DataFrame(
        {
            "stage": [
                "Out-of-pool molecules (c1 tuning half)",
                "Generated tier holds the correct structure",
                "Generated tier ranks it first",
                "It becomes the final rank 1",
            ],
            "molecules": [58, 46, 17, 2],
        }
    )
    st.altair_chart(hbar(funnel, "molecules", "stage", x_title="Molecules", domain=[0, 64], height=200))
    st.markdown(
        "Of the 17, seven stopped at rank 2 and eight were never inserted. All eight were "
        "positive-mode-only molecules, a group where the base pipeline switches the tier off on purpose."
    )

    st.markdown("#### Break-even arithmetic for a promotion")
    st.markdown(
        "Promoting a new candidate to rank 1 gains *G* when it is right and loses 0.5 when the old rank 1 was right."
    )
    st.latex(r"p\,G>(1-p)\cdot\tfrac{1}{2}\ \Longrightarrow\ p>\frac{0.5}{G+0.5}")
    G = st.slider("Gain when right, G (0.5 if the correct structure was at rank 2, 1 if it was missing)", 0.5, 1.0, 0.77, 0.01)
    st.metric("The promotion must be right more often than", f"{0.5 / (G + 0.5):.0%}")

    st.markdown("#### A rank 2 to rank 1 swap across six panels")
    payoff = pd.DataFrame(
        {
            "panel": ["c1", "c2", "p2", "p5", "p7", "p9"],
            "lists": [18, 19, 43, 49, 53, 36],
            "correct at rank 2": [7, 7, 12, 0, 0, 0],
            "correct at rank 1": [5, 8, 11, 42, 23, 23],
            "neither": [6, 4, 20, 7, 30, 13],
        }
    )
    chosen = st.multiselect("Panels to include", list(payoff["panel"]), default=list(payoff["panel"]))
    sel = payoff[payoff["panel"].isin(chosen)]
    wins, losses = int(sel["correct at rank 2"].sum()), int(sel["correct at rank 1"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Swap gains 0.5", wins)
    c2.metric("Swap loses 0.5", losses)
    c3.metric("Net change (sum of reciprocal ranks)", f"{0.5 * (wins - losses):+.1f}")
    st.dataframe(sel, hide_index=True)
    st.caption(
        "Every rescuable case came from the three easiest panels. p5 and p9 hold only 30 "
        "out-of-pool molecules of 600 by construction, so p7 is the clearest evidence."
    )

    st.markdown("#### Prior-shift EM: a synthetic illustration")
    st.markdown(
        "The out-of-pool detector was trained where 38.1% of molecules were out-of-pool. The "
        "test share π is unknown, so it was estimated from the detector's own outputs "
        "(Saerens, Latinne and Decaestecker, 2002):"
    )
    st.latex(
        r"q_i=\frac{\frac{\pi}{\pi_0}p_i}{\frac{\pi}{\pi_0}p_i+\frac{1-\pi}{1-\pi_0}(1-p_i)},"
        r"\qquad \pi\leftarrow\frac{1}{N}\sum_i q_i"
    )
    c1, c2, c3 = st.columns(3)
    true_pi = c1.slider("True out-of-pool share", 0.05, 0.95, 0.60, 0.05)
    sep = c2.slider("Detector separation", 0.5, 3.0, 1.5, 0.1)
    sharp = c3.slider("Detector confidence (1 = calibrated)", 0.3, 2.0, 1.0, 0.1)
    pi0 = 0.381
    rng = np.random.default_rng(11)
    y = rng.random(4000) < true_pi
    x = rng.normal(np.where(y, sep / 2, -sep / 2), 1.0)
    logit = sharp * (sep * x + math.log(pi0 / (1 - pi0)))
    p = 1 / (1 + np.exp(-logit))
    pi, path = pi0, [pi0]
    for _ in range(60):
        num = (pi / pi0) * p
        q = num / (num + ((1 - pi) / (1 - pi0)) * (1 - p))
        pi = float(q.mean())
        path.append(pi)
    em = pd.DataFrame({"iteration": range(len(path)), "estimated share": path})
    line = alt.Chart(em).mark_line(color=INK).encode(
        x=alt.X("iteration:Q", title="EM iteration"),
        y=alt.Y("estimated share:Q", title="Estimated out-of-pool share", scale=alt.Scale(domain=[0, 1])),
    )
    rule = alt.Chart(pd.DataFrame({"y": [true_pi]})).mark_rule(color=ACCENT, strokeDash=[6, 4]).encode(y="y:Q")
    st.altair_chart((line + rule).properties(height=260))
    st.caption(
        f"Dashed line: the true share. Final estimate: {path[-1]:.0%}. These are simulated detector "
        "outputs, not competition data. With a calibrated detector the estimate settles near the truth. "
        "Below 1 the detector's probabilities are too flat and the estimate runs toward an extreme; above 1 "
        "they are too sharp and it is pulled toward the middle. On the real test inputs the estimate ran to "
        "86 to 100% every time, so the cap in the shipped rule did the limiting. The cause of that runaway "
        "was not established."
    )


def page_lessons():
    st.title("Lessons and open directions")
    st.markdown(
        "1. **Decompose the loss before optimizing.** Splitting 1 − MRR into missing candidates and "
        "misordered candidates showed early that coverage, not ranking, capped the score.\n"
        "2. **Count the room before training.** Simple counts on saved runs (how often a vote can flip "
        "a slate; rescues against damage) closed three ideas in one afternoon.\n"
        "3. **A development panel is only as honest as its negatives.** Hiding known compounds from the "
        "pool does not simulate novel ones, so out-of-pool gains on easy panels overstated real gains.\n"
        "4. **Contaminated judges cannot be evaluated fairly.** Scorers that had seen panel answers "
        "looked better on those panels than they will on a test.\n"
        "5. **Engineering fixes are not scientific gains.** Several careful repairs improved spectra or "
        "matching without moving the ranking.\n"
        "6. **Write the prediction down first.** A stated expectation makes a result informative "
        "whichever way it goes.\n"
        "7. **Reuse erodes a validation set.** A fixed reserve opened once is worth protecting."
    )
    st.markdown("#### The main lesson as mathematics")
    st.markdown(
        "A validation panel estimates the expected gain under the panel's own distribution. The "
        "panels' out-of-pool molecules were known compounds removed from the pool, which are usually "
        "one biotransformation step from another known compound. The hidden test's novel compounds "
        "need not be, so the chance that the correct structure is reachable in one step was higher on "
        "the panels than on the test."
    )
    st.markdown("#### Open directions")
    st.markdown(
        "- **Negative-mode fragmentation rules for natural products**, as a new judge for same-formula isomers.\n"
        "- **Ionization-mode preference as evidence** about compound class.\n"
        "- **Biosynthetic attachment-site rules**: for correct structures never generated, 12 of 23 near-misses "
        "were attachments at sites the current rules do not cover.\n"
        "- **An honest out-of-pool benchmark** of novel structures, before any merge rule is trusted."
    )


def page_credits():
    st.title("Credits, data and licensing")
    st.markdown(
        "The neural judges in the final pipeline are published models developed by other "
        "researchers. SPECTRE combined and evaluated them but did not create them."
    )
    table(
        [
            ["MS-AGG", "Yinkai Wang, Yan Zhou Chen, Soha Hassoun", "Department of Computer Science, Tufts University"],
            ["FLARE", "Yan Zhou Chen, Blake Rushing, Soha Hassoun", "Hassoun lab, Tufts University"],
            ["JESTR", "Apurva Kalia, Yan Zhou Chen, D. Krishnan, Soha Hassoun", "Tufts University"],
            ["ICEBERG", "Samuel Goldman, Janet Li, Connor W. Coley", "Massachusetts Institute of Technology"],
            ["GLACIER", "Rui-Xi Wang, Runzhong Wang, Connor W. Coley", "Massachusetts Institute of Technology"],
            ["MIST", "Samuel Goldman and colleagues, Connor W. Coley's group", "Massachusetts Institute of Technology"],
            ["FIORA", "Original authors (citation to be added)", ""],
        ],
        ["Model", "Authors", "Institution"],
    )
    st.markdown(
        "- **Competition and data:** Enveda CASMI 2026, hosted by Enveda on Kaggle. Competition data "
        "is used under the competition rules and is not redistributed.\n"
        "- **Enveda-180:** Krettler and colleagues, July 2026 release, © 2026 Enveda, CC BY 4.0.\n"
        "- **Base pipeline:** the public 0.531 notebook, whose score is SPECTRE's best public result. "
        "Its authors' scorers, merge rules and score are theirs.\n"
        "- **MS-AGG** was used with Professor Hassoun's permission and with attribution to all three authors.\n"
        "- **Structure catalogs:** PubChem, COCONUT, ChEBI, LIPID MAPS, ChEMBL, and the PFAS suspect "
        "lists of Schymanski and colleagues.\n"
        "- **Prior-shift EM:** Saerens, Latinne and Decaestecker, Neural Computation, 2002.\n"
        "- **Excluded by rule:** NIST, METLIN and SIRIUS online services were not used."
    )


PAGES = {
    "Overview": page_overview,
    "Problem and metric": page_metric,
    "Foundations": page_foundations,
    "Final pipeline": page_pipeline,
    "Results": page_results,
    "Diagnosis": page_diagnosis,
    "Lessons": page_lessons,
    "Credits": page_credits,
}

st.sidebar.title("SPECTRE")
st.sidebar.caption("Enveda CASMI 2026")
choice = st.sidebar.radio("Section", list(PAGES.keys()))
st.sidebar.divider()
st.sidebar.caption(f"{AUTHOR}\n\nSummary figures only. No competition data.")
PAGES[choice]()
