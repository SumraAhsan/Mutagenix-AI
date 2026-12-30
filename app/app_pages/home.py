"""Home and overview page for Mutagenix AI v1.2.0 — mockup-inspired Bento dashboard."""
from __future__ import annotations

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from app.shared import render_no_data_onboarding
from src.utils.config import (
    BENCHMARK_SOURCE,
    CORE_METHOD,
    METHOD_DOI,
    PROJECT_NAME,
    PROJECT_OWNER,
    PROJECT_SUBTITLE,
    PROJECT_TAGLINE,
    PUBLISHED_BENCHMARKS,
    SCIENTIFIC_DISCLAIMER,
)
from src.utils.helpers import fmt_metric, fmt_score
from src.visualization.charts import (
    exp_vs_pred_scatter,
    fitness_distribution_plot,
    protein_3d_backbone_plot,
)

ws = st.session_state.get("_workspace")
status_badge = (
    f"Active: {ws['metadata'].get('virus_short', 'Loaded')} ({ws['data_mode']})"
    if ws is not None
    else "Ready · Select Sample Data or Load Dataset"
)

HERO_SVG = """
<svg viewBox="0 0 220 170" width="205" height="158" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <radialGradient id="gGlow" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#06B6D4" stop-opacity="0.35"/>
      <stop offset="65%" stop-color="#8B5CF6" stop-opacity="0.16"/>
      <stop offset="100%" stop-color="#060E1F" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="strandA" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#06B6D4"/>
      <stop offset="100%" stop-color="#3B82F6"/>
    </linearGradient>
    <linearGradient id="strandB" x1="100%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#A78BFA"/>
      <stop offset="100%" stop-color="#F48FB1"/>
    </linearGradient>
  </defs>
  <circle cx="110" cy="85" r="82" fill="url(#gGlow)"/>
  <path d="M52 24 C85 45, 135 55, 168 85 C135 115, 85 125, 52 146" fill="none" stroke="url(#strandA)" stroke-width="5.5" stroke-linecap="round"/>
  <path d="M168 24 C135 45, 85 55, 52 85 C85 115, 135 125, 168 146" fill="none" stroke="url(#strandB)" stroke-width="5" stroke-linecap="round"/>
  <line x1="68" y1="36" x2="152" y2="36" stroke="#67E8F9" stroke-width="2" opacity="0.65"/>
  <line x1="82" y1="60" x2="138" y2="60" stroke="#93C5FD" stroke-width="2" opacity="0.65"/>
  <line x1="82" y1="110" x2="138" y2="110" stroke="#C4B5FD" stroke-width="2" opacity="0.65"/>
  <line x1="68" y1="134" x2="152" y2="134" stroke="#F48FB1" stroke-width="2" opacity="0.65"/>
  <circle cx="52" cy="24" r="5" fill="#06B6D4"/>
  <circle cx="168" cy="24" r="5" fill="#A78BFA"/>
  <circle cx="110" cy="85" r="6.5" fill="#67E8F9"/>
  <circle cx="52" cy="146" r="5" fill="#3B82F6"/>
  <circle cx="168" cy="146" r="5" fill="#F48FB1"/>
</svg>
"""

st.html(
    f"""
    <div class="mtx-hero">
      <div class="mtx-hero-content">
        <span class="mtx-badge mtx-badge-cyan">{status_badge}</span>
        <span class="mtx-badge mtx-badge-blue">{CORE_METHOD}</span>
        <span class="mtx-badge mtx-badge-pink">{BENCHMARK_SOURCE}</span>
        <div class="mtx-hero-title">Mutagenix <span>AI</span></div>
        <div class="mtx-hero-sub">{PROJECT_SUBTITLE}</div>
        <div class="mtx-hero-tagline">{PROJECT_TAGLINE}</div>
        <div style="font-size:0.82rem;color:#94A3B8;margin-top:0.35rem;">
          Independent Bioinformatics &amp; ML Application &middot;
          Owner &amp; Developer: <strong style="color:#E2E8F0;">{PROJECT_OWNER}</strong> &middot;
          DOI: <code style="color:#67E8F9;">{METHOD_DOI}</code>
        </div>
      </div>
      <div class="mtx-hero-art">{HERO_SVG}</div>
    </div>
    """
)

# Quick hero CTA row
cta1, cta2, _ = st.columns([1.2, 1.2, 2.6], gap="small")
with cta1:
    st.page_link("app_pages/mutation_analysis.py", label="Start Analysis", icon=":material/play_arrow:", width="stretch")
with cta2:
    st.page_link("app_pages/dataset_explorer.py", label="Explore Datasets", icon=":material/database:", width="stretch")

# Interactive 3D Glowing DNA & Molecular Particle Canvas (zero external deps, touch & mouse interactive)
INTERACTIVE_3D_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: radial-gradient(circle at 20% 25%, rgba(6,182,212,0.16), transparent 45%),
                radial-gradient(circle at 80% 75%, rgba(139,92,246,0.18), transparent 48%),
                #071226;
    font-family: Inter, Segoe UI, sans-serif;
    user-select: none;
    border-radius: 14px;
  }
  #wrap {
    position: relative; width: 100%; height: 220px;
    border: 1px solid rgba(56,189,248,0.28);
    border-radius: 14px; overflow: hidden;
    box-shadow: inset 0 0 28px rgba(6,182,212,0.10);
  }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }
  canvas:active { cursor: grabbing; }
  .hud {
    position: absolute; left: 14px; bottom: 10px;
    color: #94A3B8; font-size: 11.5px; pointer-events: none;
    background: rgba(6,14,31,0.68); padding: 4px 10px; border-radius: 999px;
    border: 1px solid rgba(56,189,248,0.25);
  }
  .hud strong { color: #67E8F9; }
</style>
</head>
<body>
<div id="wrap">
  <canvas id="c"></canvas>
  <div class="hud"><strong>3D Interactive Helix</strong> &middot; Drag or swipe to rotate &middot; Click for bio-pulse</div>
</div>
<script>
(function() {
  const canvas = document.getElementById("c");
  const ctx = canvas.getContext("2d");
  let w = 0, h = 0, dpr = Math.min(window.devicePixelRatio || 1, 2);
  function resize() {
    const r = canvas.getBoundingClientRect();
    w = r.width; h = r.height;
    canvas.width = Math.max(1, Math.floor(w * dpr));
    canvas.height = Math.max(1, Math.floor(h * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  window.addEventListener("resize", resize);
  resize();

  let rotY = 0.3, rotX = 0.22, velY = 0.008, velX = 0.0;
  let dragging = false, lastX = 0, lastY = 0, pulse = 0.0, t = 0;

  const particles = Array.from({length: 34}, () => ({
    x: (Math.random() - 0.5) * 2.2,
    y: (Math.random() - 0.5) * 1.4,
    z: (Math.random() - 0.5) * 2.0,
    r: 1.2 + Math.random() * 2.2,
    sp: 0.4 + Math.random() * 0.9,
    hue: Math.random() > 0.5 ? "#06B6D4" : "#A78BFA"
  }));

  function ptrDown(x, y) { dragging = true; lastX = x; lastY = y; }
  function ptrMove(x, y) {
    if (!dragging) return;
    const dx = x - lastX, dy = y - lastY;
    velY = dx * 0.006; velX = dy * 0.004;
    rotY += velY; rotX += velX;
    lastX = x; lastY = y;
  }
  function ptrUp() { dragging = false; }

  canvas.addEventListener("mousedown", e => ptrDown(e.clientX, e.clientY));
  window.addEventListener("mousemove", e => ptrMove(e.clientX, e.clientY));
  window.addEventListener("mouseup", ptrUp);
  canvas.addEventListener("click", () => { pulse = 1.0; });
  canvas.addEventListener("touchstart", e => { if (e.touches[0]) ptrDown(e.touches[0].clientX, e.touches[0].clientY); }, {passive: true});
  canvas.addEventListener("touchmove", e => { if (e.touches[0]) ptrMove(e.touches[0].clientX, e.touches[0].clientY); }, {passive: true});
  canvas.addEventListener("touchend", ptrUp);

  function project(x, y, z) {
    const cy = Math.cos(rotY), sy = Math.sin(rotY);
    const cx = Math.cos(rotX), sx = Math.sin(rotX);
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cx - z1 * sx;
    const z2 = y * sx + z1 * cx;
    const fov = 3.2;
    const scale = fov / (fov + z2 + 1.4);
    return { sx: w * 0.5 + x1 * Math.min(w, h * 2.1) * 0.36 * scale, sy: h * 0.5 + y2 * h * 0.36 * scale, scale, z: z2 };
  }

  function frame() {
    t += 0.025;
    if (!dragging) {
      rotY += velY;
      rotX += velX;
      velY = velY * 0.96 + 0.008 * 0.04;
      velX *= 0.92;
      rotX = Math.max(-0.7, Math.min(0.7, rotX));
    }
    pulse *= 0.93;
    ctx.clearRect(0, 0, w, h);

    // Floating background bio-particles
    for (const p of particles) {
      const py = p.y + Math.sin(t * p.sp + p.x * 4) * 0.08;
      const pr = project(p.x, py, p.z);
      ctx.globalAlpha = Math.max(0.15, Math.min(0.75, pr.scale * 0.55));
      ctx.fillStyle = p.hue;
      ctx.beginPath();
      ctx.arc(pr.sx, pr.sy, p.r * pr.scale, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1.0;

    // 3D Double Helix (horizontal orientation across wide banner)
    const steps = 28;
    const pts = [];
    for (let i = 0; i < steps; i++) {
      const u = (i / (steps - 1)) * 2 - 1;
      const ang = u * Math.PI * 2.4 + t * 0.85;
      const rad = 0.42 + pulse * 0.08 * Math.sin(i * 0.6);
      const a = project(u * 1.45, Math.sin(ang) * rad, Math.cos(ang) * rad);
      const b = project(u * 1.45, Math.sin(ang + Math.PI) * rad, Math.cos(ang + Math.PI) * rad);
      pts.push({ a, b, i });
    }

    // Draw rungs + strands sorted back-to-front
    pts.sort((p1, p2) => (p2.a.z + p2.b.z) - (p1.a.z + p1.b.z));
    for (const { a, b, i } of pts) {
      const g = ctx.createLinearGradient(a.sx, a.sy, b.sx, b.sy);
      g.addColorStop(0, "rgba(6, 182, 212, 0.55)");
      g.addColorStop(0.5, "rgba(139, 92, 246, 0.40)");
      g.addColorStop(1, "rgba(244, 143, 177, 0.55)");
      ctx.strokeStyle = g;
      ctx.lineWidth = 1.6 * ((a.scale + b.scale) * 0.5);
      ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();

      for (const [node, col, glow] of [[a, "#67E8F9", "rgba(6,182,212,0.75)"], [b, "#F48FB1", "rgba(244,143,177,0.75)"]]) {
        const r = (4.2 + pulse * 2.4) * node.scale;
        ctx.save();
        ctx.shadowColor = glow;
        ctx.shadowBlur = 14 + pulse * 14;
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(node.sx, node.sy, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }
    requestAnimationFrame(frame);
  }
  frame();
})();
</script>
</body>
</html>
"""
components.html(INTERACTIVE_3D_HTML, height=224)

st.space("small")

if ws is None:
    # Rich empty-state overview matching the 4-tile mockup + 1-click sample cards
    with st.grid(4, min_column_width=195, gap="medium"):
        with st.card("AminoGrapes Engine", icon=":material/science:", caption="Zero-shot scoring"):
            st.caption("Combines weighted MSA log-odds (θ=0.2, ε=0.01) with AlphaFold2 residue burial (1−RSA).")
        with st.card("Ranking & Comparison", icon=":material/leaderboard:", caption="Top & bottom variants"):
            st.caption("Ranks mutations, compares substitutions side by side, and runs 20-AA site scans.")
        with st.card("Statistical Evaluation", icon=":material/monitoring:", caption="Spearman & ablations"):
            st.caption("Evaluates predictions against experimental DMS data with alignment-only baselines.")
        with st.card("Open & Reproducible", icon=":material/verified_user:", caption="CSV, JSON, PNG, PDF"):
            st.caption("CPU-compatible Python pipeline with SQLite workspace memory and exportable reports.")

    st.space("small")
    render_no_data_onboarding("Mutagenix AI")
    st.space("small")
else:
    meta = ws["metadata"]
    stats = ws["summary_stats"]
    ev = ws["eval_metrics"]
    ranked_df = ws["ranked_df"]
    score_col = ws.get("primary_score_col", "predicted_score")

    with st.grid(4, min_column_width=185, gap="medium"):
        st.metric(
            "Active dataset",
            meta.get("virus_short", "Dataset"),
            f"{meta['sequence_length']} aa WT",
            border=True,
            height="stretch",
        )
        st.metric(
            "Scored mutations",
            f"{stats['scored_mutations']:,}",
            f"{stats['valid_mutations']:,} valid",
            border=True,
            height="stretch",
        )
        st.metric(
            "Live Spearman ρ",
            fmt_metric(ev.get("spearman_rho"), 4),
            f"n = {ev.get('n_samples', 0):,} paired",
            border=True,
            height="stretch",
        )
        st.metric(
            "MSA depth / Neff",
            f"{meta['msa_neff']:.1f}",
            f"{meta['msa_num_seqs_used']:,} sequences",
            border=True,
            height="stretch",
        )

    st.space("small")

    # Bento Row 1: Top-5 Ranking | Fitness Distribution | Experimental vs Predicted
    b1, b2, b3 = st.columns([1.25, 1.35, 1.4], gap="medium")

    with b1.card("Mutation Fitness Ranking", icon=":material/leaderboard:", caption="Top 5 predicted tolerance"):
        valid_top = ranked_df[pd.to_numeric(ranked_df[score_col], errors="coerce").notna()].head(5)
        if valid_top.empty:
            st.info("No scored mutations available yet.")
        else:
            q66 = stats.get("q75_score") if stats.get("q75_score") is not None else 0.0
            q33 = stats.get("q25_score") if stats.get("q25_score") is not None else -1.0
            rows_html = ""
            for _, r in valid_top.iterrows():
                val = float(r[score_col])
                if val >= q66:
                    pill = '<span class="mtx-pill mtx-pill-high">High</span>'
                elif val >= q33:
                    pill = '<span class="mtx-pill mtx-pill-med">Moderate</span>'
                else:
                    pill = '<span class="mtx-pill mtx-pill-low">Low</span>'
                rk = int(r["rank"]) if pd.notna(r.get("rank")) else "-"
                rows_html += (
                    f"<tr><td>{rk}</td><td><code>{r['mutation']}</code></td>"
                    f"<td><strong>{val:+.4f}</strong></td><td>{pill}</td></tr>"
                )
            st.html(
                f"""
                <div class="mtx-table-wrap">
                  <table class="mtx-table">
                    <thead><tr><th>Rank</th><th>Mutation</th><th>Score</th><th>Tier</th></tr></thead>
                    <tbody>{rows_html}</tbody>
                  </table>
                </div>
                """
            )
        st.space("stretch")
        st.page_link("app_pages/mutation_rankings.py", label="View All Results →", icon=":material/arrow_forward:", width="stretch")

    plot_df = ranked_df.copy()
    if score_col != "predicted_score":
        plot_df["predicted_score"] = plot_df[score_col]

    with b2.card("Fitness Distribution", icon=":material/ssid_chart:", caption="AminoGrapes score histogram"):
        st.plotly_chart(
            fitness_distribution_plot(plot_df, title="", height=275),
            width="stretch",
            alt="Histogram of predicted fitness scores",
        )

    with b3.card("Experimental vs. Predicted", icon=":material/scatter_plot:", caption="Colored by burial (1−RSA)"):
        paired = ev["paired_df"].copy()
        if not paired.empty and score_col != "predicted_score":
            paired["predicted_score"] = paired[score_col]
        st.plotly_chart(
            exp_vs_pred_scatter(paired, spearman_rho=ev.get("spearman_rho"), title="", height=275),
            width="stretch",
            alt="Scatter plot of experimental DMS versus predicted fitness scores",
        )

    st.space("small")

    # Bento Row 2: Key Insights | 3D Structure Preview | Model Evaluation Summary
    k1, k2, k3 = st.columns(3, gap="medium")

    with k1.card("Key Insights", icon=":material/lightbulb:", caption="Computed live from active dataset"):
        delta_b = ev.get("burial_delta_spearman")
        delta_txt = (
            f"Structural burial weighting changed Spearman ρ by **{delta_b:+.4f}** vs. alignment-only."
            if delta_b is not None
            else "Upload both MSA & PDB to measure structural burial gain."
        )
        st.markdown(
            f"""
- :green[:material/check_circle:] Scored **{stats['scored_mutations']:,}** of **{stats['total_records']:,}** records (`{ws['data_mode']}` mode).
- :blue[:material/analytics:] Score span: `{fmt_score(stats.get('min_score'))}` to `{fmt_score(stats.get('max_score'))}` (median `{fmt_score(stats.get('median_score'))}`).
- :violet[:material/layers:] {delta_txt}
            """
        )

    with k2.card("Protein Structure (3D)", icon=":material/view_in_ar:", caption="AlphaFold2 Cα burial profile"):
        if not ws["struct_df"].empty:
            st.plotly_chart(
                protein_3d_backbone_plot(ws["struct_df"], title="", height=230),
                width="stretch",
                alt="3D C-alpha protein backbone colored by burial weight",
            )
        else:
            st.info("Upload a `.pdb` file to inspect 3D residue burial.")
        st.page_link("app_pages/mutation_analysis.py", label="Open 3D Mutation View →", icon=":material/open_in_new:", width="stretch")

    with k3.card("Model Evaluation", icon=":material/monitoring:", caption="Current single-assay metrics"):
        st.markdown(
            f"""
- **Spearman ρ:** `{fmt_metric(ev.get('spearman_rho'), 4)}`
- **Pearson r:** `{fmt_metric(ev.get('pearson_r'), 4)}`
- **z-MAE / z-RMSE:** `{fmt_metric(ev.get('mae_z'), 3)}` / `{fmt_metric(ev.get('rmse_z'), 3)}`
- **Evaluated pairs:** `{ev.get('n_samples', 0):,}`
            """
        )
        st.space("stretch")
        st.page_link("app_pages/model_evaluation.py", label="View Detailed Report →", icon=":material/arrow_forward:", width="stretch")

    st.space("small")

c1, c2 = st.columns(2, gap="medium")
with c1.card("About Mutagenix AI", icon=":material/info:"):
    st.markdown(
        r"""
Mutagenix AI integrates the closed-form **AminoGrapes Model 01** methodology with an accessible research workflow:
$$S(m) = \sum_{i \in m} (1 - \mathrm{RSA}_i)\left[\ln f_i(a_i^{\mathrm{mut}}) - \ln f_i(a_i^{\mathrm{wt}})\right]$$
All metrics, rankings, and charts are computed strictly from authentic data with zero fitted viral parameters. AminoGrapes is validated on **viral** protein assays.
        """
    )

with c2.card("Published reference benchmarks", icon=":material/verified:", caption="Historical 31-assay figures — not computed here"):
    bench_df = pd.DataFrame(PUBLISHED_BENCHMARKS)[["Method", "Mean_Spearman", "Type"]]
    st.dataframe(
        bench_df,
        hide_index=True,
        width="stretch",
        column_config={"Mean_Spearman": st.column_config.NumberColumn("Mean ρ", format="%.4f")},
        alt="Published reference Spearman correlations across 31 viral assays in ProteinGym v1.3",
    )

st.info(SCIENTIFIC_DISCLAIMER, title="Scientific disclaimer", icon=":material/info:")
