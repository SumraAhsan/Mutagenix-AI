"""Shared Streamlit state, caching, SQLite persistence, CSS injection, and UI helpers."""
from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.aminograpes.evolutionary import (
    EvolutionaryProfile,
    load_evolutionary_profile_from_msa,
    profile_to_dataframe,
)
from src.aminograpes.scoring import AminoGrapesModel
from src.aminograpes.structural import StructuralProfile, compute_structural_profile
from src.analysis.evaluation import evaluate_predictions
from src.analysis.ranking import compute_score_summary, rank_mutations
from src.data.custom_loader import (
    build_custom_workspace,
    make_sample_upload_template_csv,
)
from src.data.loader import AssayBundle, list_available_assays, load_assay_bundle
from src.data.preprocessing import preprocess_dms_dataframe
from src.utils.config import (
    ASSETS_DIR,
    DEFAULT_EPSILON,
    DEFAULT_PROBE_RADIUS,
    DEFAULT_THETA,
    METHOD_DOI,
    PROJECT_NAME,
    PROJECT_OWNER,
    PROJECT_TAGLINE,
    PROJECT_VERSION,
    SAMPLE_DATA_DIR,
    SCIENTIFIC_DISCLAIMER,
)
from src.utils.persistence import (
    load_persisted_custom_manifest,
    load_workspace_state,
    persist_custom_upload_files,
    reset_workspace_state,
    save_workspace_state,
)


def inject_responsive_css() -> None:
    css_path = ASSETS_DIR / "responsive.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.html(f"<style>{css}</style>")


def render_footer() -> None:
    st.html(
        f"""
        <div class="mtx-footer">
          <strong>{PROJECT_NAME} v{PROJECT_VERSION}</strong> &middot; {PROJECT_TAGLINE}
          &middot; Owner &amp; Developer: <strong>{PROJECT_OWNER}</strong>
          &middot; Methodology: AminoGrapes Model 01 (DOI: {METHOD_DOI})<br/>
          <span>{SCIENTIFIC_DISCLAIMER}</span>
        </div>
        """
    )


def get_available_assay_records() -> List[Dict[str, Any]]:
    return list_available_assays(SAMPLE_DATA_DIR)


@st.cache_resource(show_spinner="Computing AminoGrapes evolutionary & structural profiles...")
def build_assay_workspace(
    assay_dir_str: str,
    theta: float = DEFAULT_THETA,
    epsilon: float = DEFAULT_EPSILON,
    probe_radius: float = DEFAULT_PROBE_RADIUS,
    max_msa_seqs: int = 4000,
    missing_burial_strategy: str = "nan",
) -> Dict[str, Any]:
    bundle: AssayBundle = load_assay_bundle(assay_dir_str)
    dms_clean = preprocess_dms_dataframe(bundle.dms_df, deduplicate=True)

    evo: EvolutionaryProfile = load_evolutionary_profile_from_msa(
        msa_path=bundle.msa_path,
        wt_sequence=bundle.wt_sequence,
        theta=theta,
        epsilon=epsilon,
        max_sequences=max_msa_seqs,
    )
    struct: StructuralProfile = compute_structural_profile(
        structure_path=bundle.structure_path,
        wt_sequence=bundle.wt_sequence,
        probe_radius=probe_radius,
    )
    model = AminoGrapesModel(
        evolutionary_profile=evo,
        structural_profile=struct,
        missing_burial_strategy=missing_burial_strategy,
    )

    scored_df = model.score_dataframe(dms_clean)
    ranked_df = rank_mutations(scored_df, ascending=False)
    summary_stats = compute_score_summary(ranked_df)
    eval_metrics = evaluate_predictions(ranked_df)
    evo_df = profile_to_dataframe(evo)
    struct_df = struct.to_dataframe()
    combined_meta = {**bundle.metadata, **model.get_metadata()}

    return {
        "bundle": bundle,
        "dms_raw": bundle.dms_df,
        "dms_clean": dms_clean,
        "evo": evo,
        "evo_df": evo_df,
        "struct": struct,
        "struct_df": struct_df,
        "model": model,
        "scored_df": scored_df,
        "ranked_df": ranked_df,
        "summary_stats": summary_stats,
        "eval_metrics": eval_metrics,
        "metadata": combined_meta,
        "data_mode": "full",
        "has_msa": True,
        "has_structure": True,
        "has_model": True,
        "has_external_weights": False,
        "primary_score_col": "predicted_score",
    }


@st.cache_resource(show_spinner="Processing uploaded dataset with AminoGrapes...")
def build_custom_workspace_cached(
    cache_key: str,
    custom_dir_str: str,
    theta: float,
    epsilon: float,
    missing_burial_strategy: str,
) -> tuple[Optional[Dict[str, Any]], List[str]]:
    manifest = load_persisted_custom_manifest(custom_dir_str)
    if manifest is None:
        return None, ["Saved custom dataset files could not be found on disk."]
    dms_df = pd.read_csv(io.BytesIO(manifest["dms_bytes"]))
    return build_custom_workspace(
        dataset_name=manifest["dataset_name"],
        dms_df=dms_df,
        wt_sequence_input=manifest["wt_sequence_input"],
        msa_bytes=manifest["msa_bytes"],
        msa_filename=manifest["msa_filename"],
        weights_bytes=manifest["weights_bytes"],
        weights_filename=manifest["weights_filename"],
        pdb_bytes=manifest["pdb_bytes"],
        pdb_filename=manifest["pdb_filename"],
        theta=theta,
        epsilon=epsilon,
        missing_burial_strategy=missing_burial_strategy,
    )


def hydrate_session_from_disk() -> Dict[str, Any]:
    """Load persisted SQLite workspace state once per session without setting widget keys."""
    if "_persisted_loaded" not in st.session_state:
        state = load_workspace_state()
        st.session_state["_persisted_state"] = state
        st.session_state["_persisted_loaded"] = True
        if state.get("last_mutation"):
            st.session_state.setdefault("ma_custom_input", str(state["last_mutation"]))
        if state.get("ranking_search"):
            st.session_state.setdefault("rk_search", str(state["ranking_search"]))
    return st.session_state["_persisted_state"]


def persist_ui_updates(**kwargs: Any) -> None:
    updated = save_workspace_state(kwargs)
    st.session_state["_persisted_state"] = updated


def activate_sample_assay(assay_dir: str) -> None:
    theta = float(st.session_state.get("param_theta", DEFAULT_THETA))
    epsilon = float(st.session_state.get("param_epsilon", DEFAULT_EPSILON))
    missing = str(st.session_state.get("param_missing_burial", "nan"))
    for k in ("ma_pos", "ma_custom_input", "_ma_last_built", "mc_selected"):
        st.session_state.pop(k, None)
    persist_ui_updates(
        mode="sample",
        sample_assay_dir=assay_dir,
        custom_dir="",
        theta=theta,
        epsilon=epsilon,
        missing_burial=missing,
        last_mutation="",
        last_pos=1,
        comparison_mutations=[],
    )


def clear_workspace_to_empty() -> None:
    fresh = reset_workspace_state()
    st.session_state["_persisted_state"] = fresh
    for k in ("ma_pos", "ma_custom_input", "_ma_last_built", "mc_selected", "rk_search"):
        st.session_state.pop(k, None)


def render_sidebar_controls() -> Optional[Dict[str, Any]]:
    state = hydrate_session_from_disk()
    records = get_available_assay_records()
    current_mode = state.get("mode", "none")

    with st.sidebar:
        logo_path = ASSETS_DIR / "mutagenix_logo.svg"
        c_logo, c_txt = st.columns([1, 3.2], vertical_alignment="center")
        if logo_path.exists():
            c_logo.image(str(logo_path), width=46)
        c_txt.markdown(f"**{PROJECT_NAME}**  \n:gray[v{PROJECT_VERSION} · Viral Fitness AI]")

        default_source = "Load Dataset" if current_mode == "custom" else "Sample Data"
        source_choice = st.segmented_control(
            "Data source",
            ["Sample Data", "Load Dataset"],
            default=default_source,
            required=True,
            key="sidebar_data_source",
            help="Use bundled ProteinGym v1.3 viral assays or upload your own dataset files.",
        )

        if source_choice == "Sample Data":
            if not records:
                st.error("No sample assays found in `data/sample/`.", title="Samples missing")
            else:
                labels = [f"{r['dms_id']} ({r.get('virus_short', 'Viral')})" for r in records]
                dir_map = {lbl: r["_dir"] for lbl, r in zip(labels, records)}
                saved_dir = state.get("sample_assay_dir", "")
                default_idx = 0
                for idx, lbl in enumerate(labels):
                    if dir_map[lbl] == saved_dir:
                        default_idx = idx
                        break

                selected_label = st.selectbox(
                    "Sample viral assay",
                    labels,
                    index=default_idx,
                    key="global_assay_select",
                )
                selected_dir = dir_map[selected_label]
                is_same = current_mode == "sample" and selected_dir == saved_dir
                btn_label = (
                    "Load sample dataset"
                    if current_mode != "sample"
                    else ("Switch sample dataset" if selected_dir != saved_dir else "Sample loaded")
                )
                if st.button(
                    btn_label,
                    type="primary" if not is_same else "secondary",
                    icon=":material/play_arrow:",
                    width="stretch",
                    disabled=is_same,
                    key="btn_load_sample",
                ):
                    activate_sample_assay(selected_dir)
                    st.rerun()
        else:
            st.download_button(
                "Download CSV template",
                data=make_sample_upload_template_csv(),
                file_name="mutagenix_upload_template.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
            with st.form("custom_upload_form", clear_on_submit=False):
                ds_name = st.text_input(
                    "Dataset name",
                    value=state.get("custom_name") or "My Viral Protein Dataset",
                    key="up_ds_name",
                )
                dms_file = st.file_uploader("Mutation CSV (required)", type=["csv"], key="up_dms_csv")
                wt_seq_text = st.text_area(
                    "Wild-type FASTA (optional if CSV has mutated_sequence)",
                    height=70,
                    placeholder=">WT\nMKTLL...",
                    key="up_wt_seq",
                )
                msa_file = st.file_uploader(
                    "MSA alignment (optional: .a2m / .a2m.gz / .fasta)",
                    type=["a2m", "fasta", "fa", "aln", "gz"],
                    key="up_msa_file",
                )
                weights_file = st.file_uploader(
                    "MSA weights (optional: .npy)",
                    type=["npy"],
                    key="up_weights_file",
                )
                pdb_file = st.file_uploader(
                    "3D Structure (optional: .pdb / .cif)",
                    type=["pdb", "cif", "mmcif"],
                    key="up_pdb_file",
                )
                submit_custom = st.form_submit_button(
                    "Load & analyze dataset",
                    type="primary",
                    icon=":material/upload_file:",
                    width="stretch",
                )

            if submit_custom:
                if dms_file is None:
                    st.error("Please upload a mutation CSV file first.", title="CSV required")
                else:
                    try:
                        dms_bytes = dms_file.getvalue()
                        pd.read_csv(io.BytesIO(dms_bytes))
                        saved_dir = persist_custom_upload_files(
                            dataset_name=ds_name,
                            dms_bytes=dms_bytes,
                            dms_filename=dms_file.name,
                            wt_sequence_input=wt_seq_text,
                            msa_bytes=msa_file.getvalue() if msa_file else None,
                            msa_filename=msa_file.name if msa_file else "",
                            weights_bytes=weights_file.getvalue() if weights_file else None,
                            weights_filename=weights_file.name if weights_file else "",
                            pdb_bytes=pdb_file.getvalue() if pdb_file else None,
                            pdb_filename=pdb_file.name if pdb_file else "",
                        )
                        for k in ("ma_pos", "ma_custom_input", "_ma_last_built", "mc_selected"):
                            st.session_state.pop(k, None)
                        persist_ui_updates(
                            mode="custom",
                            custom_dir=str(saved_dir),
                            custom_name=ds_name,
                            sample_assay_dir="",
                            last_mutation="",
                            last_pos=1,
                            comparison_mutations=[],
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not load uploaded files: {exc}", title="Upload error")

        with st.expander("Model parameters", expanded=False):
            theta = st.slider(
                "Sequence weight cutoff (θ)",
                min_value=0.05,
                max_value=0.50,
                value=float(state.get("theta", DEFAULT_THETA)),
                step=0.05,
                key="param_theta",
            )
            epsilon = st.select_slider(
                "Pseudocount (ε)",
                options=[0.001, 0.005, 0.01, 0.02, 0.05],
                value=float(state.get("epsilon", DEFAULT_EPSILON)),
                key="param_epsilon",
            )
            missing_strategy = st.selectbox(
                "Missing PDB residue handling",
                options=["nan", "unit"],
                format_func=lambda x: "Strict (leave unscored)" if x == "nan" else "Fallback (B_i = 1.0)",
                index=0 if state.get("missing_burial", "nan") == "nan" else 1,
                key="param_missing_burial",
            )
            if (
                theta != state.get("theta")
                or epsilon != state.get("epsilon")
                or missing_strategy != state.get("missing_burial")
            ):
                persist_ui_updates(theta=theta, epsilon=epsilon, missing_burial=missing_strategy)

        workspace: Optional[Dict[str, Any]] = None
        if current_mode == "sample" and state.get("sample_assay_dir"):
            sample_path = Path(state["sample_assay_dir"])
            if sample_path.exists():
                workspace = build_assay_workspace(
                    assay_dir_str=str(sample_path),
                    theta=theta,
                    epsilon=epsilon,
                    missing_burial_strategy=missing_strategy,
                )
            else:
                clear_workspace_to_empty()
        elif current_mode == "custom" and state.get("custom_dir"):
            cdir = Path(state["custom_dir"])
            if cdir.exists():
                key_seed = f"{cdir}|{theta}|{epsilon}|{missing_strategy}|{state.get('updated_at','')}"
                ckey = hashlib.md5(key_seed.encode("utf-8")).hexdigest()
                workspace, errs = build_custom_workspace_cached(
                    cache_key=ckey,
                    custom_dir_str=str(cdir),
                    theta=theta,
                    epsilon=epsilon,
                    missing_burial_strategy=missing_strategy,
                )
                if errs:
                    for err in errs:
                        st.error(err, title="Custom dataset error")
            else:
                clear_workspace_to_empty()

        st.divider()
        if workspace is not None:
            meta = workspace["metadata"]
            st.caption(
                f":green[:material/check_circle:] Active: **{meta.get('dms_id', '')}**  \n"
                f"Mode: **{workspace['data_mode']}** · **{meta['sequence_length']} aa**  \n"
                f"MSA seqs: **{meta['msa_num_seqs_used']:,}** (Nₑff={meta['msa_neff']:.1f})  \n"
                f"Structure cov: **{meta['structural_coverage_pct']:.1f}%**"
            )
            if st.button(
                "Clear / reset workspace",
                icon=":material/restart_alt:",
                width="stretch",
                key="btn_clear_workspace",
            ):
                clear_workspace_to_empty()
                st.rerun()
        else:
            st.caption(
                ":gray[:material/hourglass_empty:] **No dataset loaded**  \n"
                "Choose **Sample Data** or **Load Dataset** above."
            )

        st.html(
            f"""
            <div class="mtx-powered-box">
              <strong>Powered by AminoGrapes</strong><br/>
              <span style="color:#94A3B8;">Model 01 &middot; Zero-Shot Viral Fitness</span><br/>
              <span style="color:#CBD5E1;">Developed by <strong>{PROJECT_OWNER}</strong></span>
            </div>
            """
        )
        return workspace


def render_no_data_onboarding(page_purpose: str = "analysis") -> None:
    records = get_available_assay_records()
    st.info(
        f"No dataset is currently loaded for **{page_purpose}**. "
        "Select a bundled ProteinGym v1.3 sample assay below, or switch to **Load Dataset** in the sidebar to upload your own CSV, MSA, `.npy` weights, and PDB files.",
        title="No dataset loaded",
        icon=":material/database:",
    )
    if records:
        with st.card("Quick start — Load authentic ProteinGym v1.3 sample data", icon=":material/play_circle:"):
            with st.grid(min(3, len(records)), min_column_width=210, gap="small"):
                for rec in records:
                    with st.container(border=True):
                        st.markdown(f"**{rec.get('virus_short', rec['dms_id'])}**")
                        st.caption(
                            f"`{rec['dms_id']}`  \n"
                            f"{rec.get('reported_seq_len', '?')} aa · "
                            f"{rec.get('reported_num_mutants', '?'):,} mutations"
                        )
                        if st.button(
                            "Load sample",
                            key=f"onboard_load_{rec['dms_id']}",
                            type="primary",
                            icon=":material/play_arrow:",
                            width="stretch",
                        ):
                            activate_sample_assay(rec["_dir"])
                            st.rerun()


def require_workspace(page_purpose: str = "this module") -> Dict[str, Any]:
    ws = st.session_state.get("_workspace")
    if ws is None:
        render_no_data_onboarding(page_purpose)
        st.stop()
    return ws


def tag_html(text: str, variant: str = "cyan") -> str:
    cls = {
        "cyan": "mtx-tag",
        "pink": "mtx-tag mtx-tag-pink",
        "blue": "mtx-tag mtx-tag-blue",
    }.get(variant, "mtx-tag")
    return f'<span class="{cls}">{text}</span>'
