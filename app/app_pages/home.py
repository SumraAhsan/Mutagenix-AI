"""Home and overview page for Mutagenix AI v1.2.0 — Clean Dark Monochrome."""
from __future__ import annotations

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from app.shared import render_no_data_onboarding
from src.utils.helpers import fmt_metric, fmt_score
from src.visualization.charts import (
    exp_vs_pred_scatter,
    fitness_distribution_plot,
    protein_3d_backbone_plot,
)

ws = st.session_state.get("_workspace")
eyebrow_text = (
    f"Active: {ws['metadata'].get('virus_short', 'Dataset')} · {ws['metadata'].get('sequence_length', '?')} amino acids"
    if ws is not None
    else "ProteinGym v1.3 · AminoGrapes Model 01"
)

HERO_SVG = """
<svg viewBox="0 0 180 140" width="170" height="132" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M36 22 C66 42, 114 48, 144 70 C114 92, 66 98, 36 118" fill="none" stroke="#FFFFFF" stroke-width="3.2" stroke-linecap="round"/>
  <path d="M144 22 C114 42, 66 48, 36 70 C66 92, 114 98, 144 118" fill="none" stroke="#6B7280" stroke-width="2.6" stroke-linecap="round"/>
  <line x1="52" y1="32" x2="128" y2="32" stroke="#4B5563" stroke-width="1.5"/>
  <line x1="66" y1="52" x2="114" y2="52" stroke="#6B7280" stroke-width="1.5"/>
  <line x1="66" y1="88" x2="114" y2="88" stroke="#6B7280" stroke-width="1.5"/>
  <line x1="52" y1="108" x2="128" y2="108" stroke="#4B5563" stroke-width="1.5"/>
  <circle cx="36" cy="22" r="4.5" fill="#FFFFFF"/>
  <circle cx="144" cy="22" r="4" fill="#9CA3AF"/>
  <circle cx="90" cy="70" r="5" fill="#FFFFFF"/>
  <circle cx="36" cy="118" r="4" fill="#9CA3AF"/>
  <circle cx="144" cy="118" r="4.5" fill="#FFFFFF"/>
</svg>
"""

st.html(
    f"""
    <div class="mtx-hero">
      <div class="mtx-hero-content">
        <div class="mtx-eyebrow">{eyebrow_text}</div>
        <div class="mtx-hero-title">Mutagenix AI</div>
        <div class="mtx-hero-sub">Understand how viral mutations affect protein fitness.</div>
        <p class="mtx-hero-desc">
          Score, rank, and inspect protein mutations using evolutionary history and 3D structure —
          fast, reproducible, and ready without GPU training.
        </p>
      </div>
      <div class="mtx-hero-art">{HERO_SVG}</div>
    </div>
    """
)

cta1, cta2, _ = st.columns([1.2, 1.2, 2.6], gap="small")
with cta1:
    st.page_link("app_pages/mutation_analysis.py", label="Analyze a Mutation", icon=":material/science:", width="stretch")
with cta2:
    st.page_link("app_pages/dataset_explorer.py", label="Datasets & Sequence", icon=":material/database:", width="stretch")

st.space("small")

INTERACTIVE_3D_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: #11141B;
    font-family: Inter, Segoe UI, sans-serif;
    user-select: none;
  }
  #wrap {
    position: relative; width: 100%; height: 205px;
    border: 1px solid #242A36;
    border-radius: 12px; overflow: hidden;
    background: radial-gradient(circle at 50% 50%, rgba(255,255,255,0.04), transparent 68%), #11141B;
  }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }
  canvas:active { cursor: grabbing; }
  .hud {
    position: absolute; left: 14px; bottom: 12px;
    color: #9CA3AF; font-size: 11.5px; pointer-events: none;
    background: rgba(11, 13, 17, 0.85); padding: 4px 10px; border-radius: 6px;
    border: 1px solid #242A36;
  }
  .hud strong { color: #FFFFFF; }
</style>
</head>
<body>
<div id="wrap">
  <canvas id="c"></canvas>
  <div class="hud"><strong>3D Helix View</strong> &middot; Drag to rotate &middot; Click to pulse</div>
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

  let rotY = 0.25, rotX = 0.18, velY = 0.006, velX = 0.0;
  let dragging = false, lastX = 0, lastY = 0, pulse = 0.0, t = 0;

  const particles = Array.from({length: 26}, () => ({
    x: (Math.random() - 0.5) * 2.2,
    y: (Math.random() - 0.5) * 1.3,
    z: (Math.random() - 0.5) * 1.8,
    r: 1.0 + Math.random() * 1.5,
    sp: 0.35 + Math.random() * 0.7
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
    t += 0.022;
    if (!dragging) {
      rotY += velY;
      rotX += velX;
      velY = velY * 0.96 + 0.006 * 0.04;
      velX *= 0.92;
      rotX = Math.max(-0.65, Math.min(0.65, rotX));
    }
    pulse *= 0.92;
    ctx.clearRect(0, 0, w, h);

    for (const p of particles) {
      const py = p.y + Math.sin(t * p.sp + p.x * 4) * 0.06;
      const pr = project(p.x, py, p.z);
      ctx.globalAlpha = Math.max(0.10, Math.min(0.40, pr.scale * 0.3));
      ctx.fillStyle = "#9CA3AF";
      ctx.beginPath();
      ctx.arc(pr.sx, pr.sy, p.r * pr.scale, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1.0;

    const steps = 28;
    const pts = [];
    for (let i = 0; i < steps; i++) {
      const u = (i / (steps - 1)) * 2 - 1;
      const ang = u * Math.PI * 2.4 + t * 0.75;
      const rad = 0.42 + pulse * 0.07 * Math.sin(i * 0.6);
      const a = project(u * 1.45, Math.sin(ang) * rad, Math.cos(ang) * rad);
      const b = project(u * 1.45, Math.sin(ang + Math.PI) * rad, Math.cos(ang + Math.PI) * rad);
      pts.push({ a, b });
    }

    pts.sort((p1, p2) => (p2.a.z + p2.b.z) - (p1.a.z + p1.b.z));
    for (const { a, b } of pts) {
      ctx.strokeStyle = "rgba(156, 163, 175, 0.35)";
      ctx.lineWidth = 1.4 * ((a.scale + b.scale) * 0.5);
      ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();

      for (const [node, col] of [[a, "#FFFFFF"], [b, "#6B7280"]]) {
        const r = (4.0 + pulse * 2.0) * node.scale;
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(node.sx, node.sy, r, 0, Math.PI * 2);
        ctx.fill();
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
components.html(INTERACTIVE_3D_HTML, height=210)

st.space("small")

if ws is None:
    render_no_data_onboarding("your analysis")
else:
    meta = ws["metadata"]
    stats = ws["summary_stats"]
    ev = ws["eval_metrics"]
    ranked_df = ws["ranked_df"]
    score_col = ws.get("primary_score_col", "predicted_score")

    with st.grid(4, min_column_width=190, gap="medium"):
        st.metric(
            "Active Protein",
            meta.get("virus_short", "Dataset"),
            f"{meta['sequence_length']} amino acids",
            help="The viral protein currently loaded for analysis.",
            border=True,
            height="stretch",
        )
        st.metric(
            "Mutations Scored",
            f"{stats['scored_mutations']:,}",
            f"{stats['valid_mutations']:,} valid",
            help="Total single or multi-site mutations scored by the model.",
            border=True,
            height="stretch",
        )
        st.metric(
            "Accuracy (Spearman)",
            fmt_metric(ev.get("spearman_rho"), 4),
            f"{ev.get('n_samples', 0):,} tested pairs",
            help="Rank correlation (0 to 1) comparing predicted order against real lab measurements.",
            border=True,
            height="stretch",
        )
        st.metric(
            "Sequences Used",
            f"{meta['msa_num_seqs_used']:,}",
            f"Effective depth: {meta['msa_neff']:.1f}",
            help="Related viral sequences used to measure evolutionary conservation.",
            border=True,
            height="stretch",
        )

    st.space("medium")

    # Clean 2x2 Bento Grid: Top 5 | Distribution, Lab vs Predicted | 3D Structure
    b1, b2 = st.columns([1.0, 1.25], gap="medium")

    with b1.card("Top 5 Mutations", icon=":material/leaderboard:", caption="Highest predicted tolerance"):
        valid_top = ranked_df[pd.to_numeric(ranked_df[score_col], errors="coerce").notna()].head(5)
        if valid_top.empty:
            st.info("No scored mutations available.")
        else:
            q66 = stats.get("q75_score") if stats.get("q75_score") is not None else 0.0
            q33 = stats.get("q25_score") if stats.get("q25_score") is not None else -1.0
            rows_html = ""
            for _, r in valid_top.iterrows():
                val = float(r[score_col])
                if val >= q66:
                    pill = '<span class="mtx-pill mtx-pill-high">High</span>'
                elif val >= q33:
                    pill = '<span class="mtx-pill mtx-pill-med">Medium</span>'
                else:
                    pill = '<span class="mtx-pill mtx-pill-low">Low</span>'
                rk = int(r["rank"]) if pd.notna(r.get("rank")) else "-"
                rows_html += (
                    f"<tr><td>{rk}</td><td><code>{r['mutation']}</code></td>"
                    f"<td><strong>{val:+.3f}</strong></td><td>{pill}</td></tr>"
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
        st.page_link("app_pages/mutation_rankings.py", label="View Full Rankings", icon=":material/arrow_forward:", width="stretch")

    plot_df = ranked_df.copy()
    if score_col != "predicted_score":
        plot_df["predicted_score"] = plot_df[score_col]

    with b2.card("Score Distribution", icon=":material/ssid_chart:", caption="Spread of predicted scores"):
        st.plotly_chart(
            fitness_distribution_plot(plot_df, title="", height=280),
            width="stretch",
            alt="Histogram of predicted fitness scores",
        )

    st.space("medium")

    k1, k2 = st.columns([1.25, 1.0], gap="medium")

    with k1.card("Lab vs. Predicted", icon=":material/scatter_plot:", caption="Compared with experimental data"):
        paired = ev["paired_df"].copy()
        if not paired.empty and score_col != "predicted_score":
            paired["predicted_score"] = paired[score_col]
        st.plotly_chart(
            exp_vs_pred_scatter(paired, spearman_rho=ev.get("spearman_rho"), title="", height=270),
            width="stretch",
            alt="Scatter plot of experimental versus predicted scores",
        )
        st.caption("Points following the diagonal line show strong agreement with real lab tests.")
        st.page_link("app_pages/model_evaluation.py", label="Open Full Evaluation", icon=":material/arrow_forward:", width="stretch")

    with k2.card("3D Protein Structure", icon=":material/view_in_ar:", caption="Shaded by core burial"):
        if not ws["struct_df"].empty:
            st.plotly_chart(
                protein_3d_backbone_plot(ws["struct_df"], title="", height=270),
                width="stretch",
                alt="3D protein backbone",
            )
            st.caption("Brighter white residues sit inside the buried protein core; darker ones sit on the surface.")
        else:
            st.info("Upload a `.pdb` file to view the 3D structure.")
        st.page_link("app_pages/mutation_analysis.py", label="Inspect Mutations in 3D", icon=":material/open_in_new:", width="stretch")
