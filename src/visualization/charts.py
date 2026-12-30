"""Interactive Plotly charts and Matplotlib export helpers for Mutagenix AI v1.2.0."""
from __future__ import annotations

import io
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from src.utils.config import COLORS

PLOT_BG = "rgba(14, 29, 56, 0.52)"
PAPER_BG = "rgba(0, 0, 0, 0)"
GRID_COLOR = "rgba(148, 163, 184, 0.12)"
FONT_COLOR = "#E2E8F0"


def _apply_theme(fig: go.Figure, height: int = 380, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color=COLORS["white"], family="Inter, Segoe UI, sans-serif"),
            x=0.01,
            xanchor="left",
        ) if title else None,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color=FONT_COLOR, family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=46, r=18, t=42 if title else 18, b=44),
        legend=dict(
            bgcolor="rgba(6, 14, 31, 0.72)",
            bordercolor=COLORS["slate_border"],
            borderwidth=1,
            font=dict(size=11, color=FONT_COLOR),
        ),
        hoverlabel=dict(
            bgcolor=COLORS["deep_navy"],
            bordercolor=COLORS["cyan"],
            font=dict(color=COLORS["white"], size=12),
        ),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor="rgba(148,163,184,0.28)", linecolor=COLORS["slate_border"])
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor="rgba(148,163,184,0.28)", linecolor=COLORS["slate_border"])
    return fig


def fitness_distribution_plot(
    df: pd.DataFrame,
    highlight_mutation: Optional[str] = None,
    highlight_score: Optional[float] = None,
    score_col: str = "predicted_score",
    title: str = "Predicted Fitness Score Distribution",
    height: int = 350,
) -> go.Figure:
    scores = pd.to_numeric(df[score_col], errors="coerce").dropna().to_numpy(dtype=float)
    fig = go.Figure()
    if len(scores) == 0:
        return _apply_theme(fig, height=height, title="No finite scores available")

    nbins = min(36, max(12, int(np.sqrt(len(scores)))))
    counts, edges = np.histogram(scores, bins=nbins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    fig.add_trace(
        go.Bar(
            x=centers,
            y=counts,
            name="Scored mutations",
            marker=dict(
                color=centers,
                colorscale=[[0.0, COLORS["electric_blue"]], [0.5, COLORS["cyan"]], [1.0, COLORS["violet"]]],
                line=dict(color="rgba(255,255,255,0.12)", width=0.6),
            ),
            hovertemplate="Score: %{x:.3f}<br>Count: %{y}<extra></extra>",
        )
    )

    fig.add_vline(
        x=0.0,
        line_dash="dash",
        line_color=COLORS["white"],
        line_width=1.4,
        annotation_text="WT (0.0)",
        annotation_position="top",
        annotation_font=dict(color=COLORS["white"], size=10),
    )

    if highlight_score is not None and np.isfinite(highlight_score):
        label = highlight_mutation or "Selected"
        fig.add_vline(
            x=float(highlight_score),
            line_dash="solid",
            line_color=COLORS["flamingo_pink"],
            line_width=2.6,
            annotation_text=f"{label}: {highlight_score:+.3f}",
            annotation_position="top left",
            annotation_font=dict(color=COLORS["flamingo_pink"], size=11),
        )

    fig.update_xaxes(title_text="Predicted Score S(m)")
    fig.update_yaxes(title_text="Mutation Count")
    return _apply_theme(fig, height=height, title=title)


def ranking_bar_chart(
    df: pd.DataFrame,
    n: int = 15,
    mode: str = "top",
    title: Optional[str] = None,
    height: int = 380,
) -> go.Figure:
    valid = df[pd.to_numeric(df["predicted_score"], errors="coerce").notna()].copy()
    if valid.empty:
        return _apply_theme(go.Figure(), height=height, title="No scored mutations")

    if mode == "bottom":
        sub = valid.sort_values("predicted_score", ascending=True).head(n)
        default_title = f"Lowest {len(sub)} Predicted-Fitness Mutations"
    else:
        sub = valid.sort_values("predicted_score", ascending=False).head(n)
        default_title = f"Top {len(sub)} Highest-Scoring Mutations"

    sub = sub.iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=sub["predicted_score"],
            y=sub["mutation"],
            orientation="h",
            marker=dict(
                color=sub["predicted_score"],
                colorscale=[[0.0, COLORS["flamingo_pink"]], [0.5, COLORS["electric_blue"]], [1.0, COLORS["cyan"]]],
                line=dict(color="rgba(255,255,255,0.18)", width=0.6),
            ),
            text=[f"{v:+.3f}" for v in sub["predicted_score"]],
            textposition="outside",
            textfont=dict(color=FONT_COLOR, size=10),
            hovertemplate="<b>%{y}</b><br>Score: %{x:+.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Score S(m)")
    fig.update_yaxes(title_text="")
    return _apply_theme(fig, height=height, title=title or default_title)


def exp_vs_pred_scatter(
    paired_df: pd.DataFrame,
    spearman_rho: Optional[float] = None,
    title: str = "Experimental vs. Predicted Fitness",
    height: int = 380,
) -> go.Figure:
    fig = go.Figure()
    if paired_df.empty:
        return _apply_theme(fig, height=height, title="No paired experimental measurements")

    plot_df = paired_df if len(paired_df) <= 8000 else paired_df.sample(8000, random_state=42)
    color_vals = (
        pd.to_numeric(plot_df["mean_burial"], errors="coerce").fillna(0.5)
        if "mean_burial" in plot_df.columns
        else np.full(len(plot_df), 0.5)
    )

    fig.add_trace(
        go.Scattergl(
            x=plot_df["dms_score"],
            y=plot_df["predicted_score"],
            mode="markers",
            name="Mutations",
            marker=dict(
                size=6,
                opacity=0.75,
                color=color_vals,
                colorscale=[[0.0, COLORS["flamingo_pink"]], [0.5, COLORS["electric_blue"]], [1.0, COLORS["cyan"]]],
                cmin=0.0,
                cmax=1.0,
                colorbar=dict(
                    title=dict(text="Burial<br>(1-RSA)", font=dict(size=10, color=FONT_COLOR)),
                    tickfont=dict(size=10, color=FONT_COLOR),
                    thickness=11,
                ),
            ),
            text=plot_df["mutation"],
            customdata=np.column_stack([color_vals]),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Exp. DMS: %{x:.4f}<br>"
                "Predicted: %{y:+.4f}<br>"
                "Burial (1-RSA): %{customdata[0]:.3f}<extra></extra>"
            ),
        )
    )

    x_arr = plot_df["dms_score"].to_numpy(dtype=float)
    y_arr = plot_df["predicted_score"].to_numpy(dtype=float)
    if len(x_arr) >= 3 and np.std(x_arr) > 1e-8:
        m, b = np.polyfit(x_arr, y_arr, 1)
        xs = np.linspace(float(x_arr.min()), float(x_arr.max()), 100)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=m * xs + b,
                mode="lines",
                name="Trend",
                line=dict(color=COLORS["flamingo_pink"], width=2.2),
                hoverinfo="skip",
            )
        )

    subtitle = f"{title}  (ρ = {spearman_rho:.4f})" if spearman_rho is not None else title
    fig.update_xaxes(title_text="Experimental DMS Score")
    fig.update_yaxes(title_text="Predicted AminoGrapes Score")
    return _apply_theme(fig, height=height, title=subtitle)


def comparison_bar_chart(comp_df: pd.DataFrame, height: int = 360) -> go.Figure:
    fig = go.Figure()
    if comp_df.empty:
        return _apply_theme(fig, height=height, title="Select mutations to compare")

    fig.add_trace(
        go.Bar(
            name="AminoGrapes (Structure-Weighted)",
            x=comp_df["mutation"],
            y=comp_df["predicted_score"],
            marker=dict(color=COLORS["cyan"]),
            hovertemplate="<b>%{x}</b><br>AminoGrapes: %{y:+.4f}<extra></extra>",
        )
    )
    if "alignment_only_score" in comp_df.columns:
        fig.add_trace(
            go.Bar(
                name="Alignment-Only (B = 1.0)",
                x=comp_df["mutation"],
                y=comp_df["alignment_only_score"],
                marker=dict(color=COLORS["violet"]),
                hovertemplate="<b>%{x}</b><br>Alignment-Only: %{y:+.4f}<extra></extra>",
            )
        )

    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Mutation")
    fig.update_yaxes(title_text="Score (log-odds units)")
    return _apply_theme(fig, height=height, title="Mutation Score Comparison")


def aa_composition_chart(comp_df: pd.DataFrame, height: int = 330) -> go.Figure:
    class_colors: Dict[str, str] = {
        "Hydrophobic": COLORS["electric_blue"],
        "Aromatic": COLORS["violet"],
        "Polar": COLORS["cyan"],
        "Positive": COLORS["emerald"],
        "Negative": COLORS["flamingo_pink"],
        "Special": COLORS["amber"],
    }
    colors = [class_colors.get(c, COLORS["cyan"]) for c in comp_df["Class"]]
    fig = go.Figure(
        go.Bar(
            x=comp_df["AA"],
            y=comp_df["Count"],
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.15)", width=0.5)),
            customdata=np.column_stack([comp_df["Name"], comp_df["Class"], comp_df["Percentage"]]),
            hovertemplate=(
                "<b>%{x} (%{customdata[0]})</b><br>"
                "Class: %{customdata[1]}<br>"
                "Count: %{y} (%{customdata[2]:.2f}%)<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title_text="Amino Acid")
    fig.update_yaxes(title_text="Residue Count")
    return _apply_theme(fig, height=height, title="Wild-Type Amino-Acid Composition")


def conservation_burial_track(
    positions: np.ndarray,
    conservation: np.ndarray,
    burial_weights: np.ndarray,
    highlight_pos: Optional[int] = None,
    height: int = 300,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=positions,
            y=conservation,
            mode="lines",
            name="Conservation (1 - H/Hmax)",
            line=dict(color=COLORS["cyan"], width=1.7),
            hovertemplate="Pos %{x}<br>Conservation: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=positions,
            y=burial_weights,
            mode="lines",
            name="Burial Weight (1 - RSA)",
            line=dict(color=COLORS["flamingo_pink"], width=1.5),
            hovertemplate="Pos %{x}<br>Burial (1-RSA): %{y:.3f}<extra></extra>",
        )
    )
    if highlight_pos is not None:
        fig.add_vline(
            x=highlight_pos,
            line_color=COLORS["white"],
            line_dash="dash",
            line_width=1.4,
            annotation_text=f"Pos {highlight_pos}",
            annotation_font=dict(color=COLORS["white"], size=10),
        )
    fig.update_xaxes(title_text="Residue Position (1-based)")
    fig.update_yaxes(title_text="Normalized Score [0, 1]", range=[-0.04, 1.06])
    return _apply_theme(fig, height=height, title="Sequence Conservation & Structural Burial Profile")


def protein_3d_backbone_plot(
    struct_df: pd.DataFrame,
    highlight_positions: Optional[List[int]] = None,
    color_by: str = "burial_weight",
    title: str = "3D Cα Structure (Burial-Weighted)",
    height: int = 360,
) -> go.Figure:
    fig = go.Figure()
    if struct_df.empty:
        return _apply_theme(fig, height=height, title="No 3D coordinates available")

    metric = struct_df[color_by] if color_by in struct_df.columns else struct_df["burial_weight"]
    cscale = [[0.0, COLORS["violet"]], [0.5, COLORS["electric_blue"]], [1.0, COLORS["cyan"]]]
    cbar_label = "Burial (1-RSA)" if color_by == "burial_weight" else "pLDDT"
    cmin, cmax = (0.0, 1.0) if color_by == "burial_weight" else (0.0, 100.0)

    fig.add_trace(
        go.Scatter3d(
            x=struct_df["ca_x"],
            y=struct_df["ca_y"],
            z=struct_df["ca_z"],
            mode="lines+markers",
            name="Cα Backbone",
            line=dict(color=metric, colorscale=cscale, cmin=cmin, cmax=cmax, width=5),
            marker=dict(
                size=3.4,
                color=metric,
                colorscale=cscale,
                cmin=cmin,
                cmax=cmax,
                colorbar=dict(
                    title=dict(text=cbar_label, font=dict(size=10, color=FONT_COLOR)),
                    tickfont=dict(size=9, color=FONT_COLOR),
                    thickness=10,
                    len=0.65,
                ),
            ),
            text=[
                f"{aa}{int(p)} | RSA={r:.2f} | B={b:.2f}"
                for aa, p, r, b in zip(
                    struct_df["pdb_aa"],
                    struct_df["position"],
                    struct_df["rsa"].fillna(-1),
                    struct_df["burial_weight"].fillna(-1),
                )
            ],
            hovertemplate="%{text}<extra></extra>",
        )
    )

    if highlight_positions:
        hl = struct_df[struct_df["position"].isin(highlight_positions)]
        if not hl.empty:
            fig.add_trace(
                go.Scatter3d(
                    x=hl["ca_x"],
                    y=hl["ca_y"],
                    z=hl["ca_z"],
                    mode="markers",
                    name="Site Aura",
                    marker=dict(size=18, color=COLORS["flamingo_pink"], opacity=0.28),
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter3d(
                    x=hl["ca_x"],
                    y=hl["ca_y"],
                    z=hl["ca_z"],
                    mode="markers+text",
                    name="Selected Site",
                    marker=dict(size=9.5, color=COLORS["flamingo_pink"], line=dict(color=COLORS["white"], width=2.2)),
                    text=[f"{aa}{int(p)}" for aa, p in zip(hl["pdb_aa"], hl["position"])],
                    textposition="top center",
                    textfont=dict(color=COLORS["white"], size=11),
                    hovertemplate="<b>Selected: %{text}</b><extra></extra>",
                )
            )

    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color=COLORS["white"]), x=0.02),
        paper_bgcolor="rgba(6, 14, 31, 0.85)",
        margin=dict(l=0, r=0, t=34, b=0),
        height=height,
        showlegend=False,
        scene=dict(
            bgcolor="rgba(6, 14, 31, 0.95)",
            xaxis=dict(visible=False, showbackground=False),
            yaxis=dict(visible=False, showbackground=False),
            zaxis=dict(visible=False, showbackground=False),
            aspectmode="data",
        ),
    )
    return fig


def site_saturation_bar_chart(sat_df: pd.DataFrame, position: int, wt_aa: str, height: int = 330) -> go.Figure:
    sorted_df = sat_df.sort_values("predicted_score", ascending=False)
    colors = [
        COLORS["white"] if is_wt else (COLORS["cyan"] if (pd.notna(s) and s >= 0) else COLORS["flamingo_pink"])
        for is_wt, s in zip(sorted_df["is_wt"], sorted_df["predicted_score"])
    ]
    fig = go.Figure(
        go.Bar(
            x=sorted_df["mut_aa"],
            y=sorted_df["predicted_score"].fillna(0.0),
            marker=dict(color=colors),
            customdata=np.column_stack([sorted_df["mutation"], sorted_df["f_mut"].fillna(0.0)]),
            hovertemplate="<b>%{customdata[0]}</b><br>Score: %{y:+.4f}<br>MSA Freq: %{customdata[1]:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text=f"Mutant Amino Acid at Position {position} (WT = {wt_aa})")
    fig.update_yaxes(title_text="AminoGrapes Score S(m)")
    return _apply_theme(fig, height=height, title=f"In-Silico Site Saturation Scan — {wt_aa}{position}")


def benchmark_comparison_chart(
    bench_df: pd.DataFrame, current_rho: Optional[float] = None, assay_label: str = "", height: int = 340
) -> go.Figure:
    df = bench_df.copy().sort_values("Mean_Spearman", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df["Mean_Spearman"],
            y=df["Method"],
            orientation="h",
            name="Published (31 viral assays)",
            marker=dict(
                color=[
                    COLORS["cyan"] if "AminoGrapes Model 01" in m else COLORS["electric_blue"]
                    for m in df["Method"]
                ]
            ),
            text=[f"{v:.4f}" for v in df["Mean_Spearman"]],
            textposition="outside",
            textfont=dict(color=FONT_COLOR, size=10),
            hovertemplate="<b>%{y}</b><br>Published Mean ρ: %{x:.4f}<br>Scope: 31 viral assays<extra></extra>",
        )
    )
    if current_rho is not None and np.isfinite(current_rho):
        fig.add_vline(
            x=float(current_rho),
            line_color=COLORS["flamingo_pink"],
            line_dash="dash",
            line_width=2.2,
            annotation_text=f"This assay ({assay_label}): {current_rho:.3f}",
            annotation_position="top",
            annotation_font=dict(color=COLORS["flamingo_pink"], size=10),
        )
    fig.update_xaxes(title_text="Spearman Rank Correlation (ρ)", range=[0, 0.72])
    fig.update_yaxes(title_text="")
    return _apply_theme(
        fig,
        height=height,
        title="Published Reference Benchmarks (31 Viral Assays) vs. Current Single Assay",
    )


def render_matplotlib_summary_png(
    paired_df: pd.DataFrame,
    spearman_rho: Optional[float],
    dms_id: str,
) -> bytes:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    scores = pd.to_numeric(paired_df["predicted_score"], errors="coerce").dropna()
    axes[0].hist(scores, bins=30, color="#2563EB", alpha=0.8, edgecolor="#060E1F", linewidth=0.5)
    axes[0].axvline(0.0, color="#060E1F", linestyle="--", linewidth=1.2, label="WT (0.0)")
    axes[0].set_title(f"{dms_id} — Score Distribution", fontsize=10, fontweight="bold", color="#060E1F")
    axes[0].set_xlabel("AminoGrapes Score S(m)", fontsize=9)
    axes[0].set_ylabel("Mutation Count", fontsize=9)
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    burial = pd.to_numeric(paired_df["mean_burial"], errors="coerce").fillna(0.5)
    sc = axes[1].scatter(
        paired_df["dms_score"],
        paired_df["predicted_score"],
        c=burial,
        cmap="cool",
        s=10,
        alpha=0.65,
        vmin=0.0,
        vmax=1.0,
    )
    cbar = fig.colorbar(sc, ax=axes[1])
    cbar.set_label("Burial Weight (1 - RSA)", fontsize=8)
    rho_txt = f"{spearman_rho:.4f}" if spearman_rho is not None else "N/A"
    axes[1].set_title(f"Experimental vs. Predicted (ρ = {rho_txt})", fontsize=10, fontweight="bold", color="#060E1F")
    axes[1].set_xlabel("Experimental DMS Score", fontsize=9)
    axes[1].set_ylabel("AminoGrapes Score S(m)", fontsize=9)
    axes[1].grid(alpha=0.25)

    fig.suptitle("Mutagenix AI — AminoGrapes Model 01 Analysis (Owner: Sumra Ahsan)", fontsize=11, fontweight="bold", color="#060E1F")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
