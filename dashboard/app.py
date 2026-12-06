"""Compact Gradio dashboard application."""

import argparse
from datetime import datetime
import inspect
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import gradio as gr

from director_dashboard import (
    DEFAULT_METRICS,
    DEMOGRAPHIC_OPTIONS,
    METRICS,
    bulk_chart,
    demographics_chart,
    early_readmission_chart,
    planning_rows,
    planning_table_html,
    summary_html,
)
from history_data import replace_history
from prediction_workflow import (
    follow_up_list,
    predict_unassessed,
    toggle_actual,
)
from src.follow_up import FOLLOW_UP_CAPACITY
from clinician_dashboard import (
    FORM_FIELDS,
    MEDICATION_FIELDS,
    autofill_form,
    build_clinician_form,
    generate_batch,
    new_draft,
    register_encounter,
    review_form,
)

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_HISTORY = PROJECT_ROOT / "data" / "processed" / "test_sample.csv"
CSS = """
.gradio-container {max-width: 1240px !important; margin: auto;}
#app-heading {margin-bottom: 0;}
#app-heading h1 {font-size: 1.45rem; margin: 0;}
.source-summary {font-size: .9rem; padding: 5px 0;}
.chart-note {font-size: .86rem; min-height: 32px;}
.compact-note p {margin: 2px 0; font-size: .88rem;}
#scenario-note {border-left: 3px solid #c88c15; padding-left: 10px;}
.administrative {border-left: 3px solid #2a78d6 !important;}
.planning-table {overflow-x: auto;}
.planning-table table {width: 100%; border-collapse: collapse; font-size: .88rem;}
.planning-table td, .planning-table th {text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border-color-primary);}
"""
APPEARANCE = {
    "css": CSS,
    "theme": gr.themes.Soft(
        primary_hue="teal", font=["Segoe UI", "Arial", "sans-serif"]
    ),
}


def render_dashboard(
    history, metrics, reference, demographic, message="", clear_follow_up=True
):
    """Render saved state; rendering never calls the prediction model."""
    chart, chart_status = bulk_chart(history, metrics)
    early_chart, early_status = early_readmission_chart(history)
    demographic_plot, demographic_status = demographics_chart(history, demographic)
    return (
        history,
        summary_html(history),
        message,
        chart,
        chart_status,
        early_chart,
        early_status,
        planning_table_html(history, reference),
        demographic_plot,
        demographic_status,
        (
            f"Cohort size: {len(history.rows) if history is not None else 0:,}. "
            "Follow-up list cleared. Generate it again for the current cohort."
            if clear_follow_up
            else gr.skip()
        ),
        [] if clear_follow_up else gr.skip(),
    )


def failed_operation(current, message):
    # Preserve every valid view and its state if loading, prediction or rendering fails.
    return (current, gr.skip(), message, *[gr.skip() for _ in range(9)])


def generate_follow_up_list(current):
    """Present the saved-score ranking without modifying the shared population."""
    total = len(current.rows) if current is not None else 0
    try:
        selected = follow_up_list(current)
        table = [
            [
                int(row.risk_rank),
                str(row.encounter_id),
                f"{row.readmission_probability:.2%}",
            ]
            for row in selected.itertuples()
        ]
        return (
            f"Cohort size: {total:,}. Selected for follow-up: {len(selected):,} "
            f"(ceiling of {FOLLOW_UP_CAPACITY:.0%} capacity). "
            "Ranked by estimated risk descending, then numeric encounter ID ascending.",
            table,
        )
    except ValueError as error:
        return f"Cohort size: {total:,}. Follow-up list unavailable: {error}", []


def refresh_history(
    path, current, metrics, reference, demographic=DEMOGRAPHIC_OPTIONS[0]
):
    try:
        planning_rows(current, reference)
        history, message = replace_history(path, current)
        return render_dashboard(
            history,
            metrics,
            reference,
            demographic,
            message,
            clear_follow_up=history is not current,
        )
    except Exception as error:
        return failed_operation(
            current, f"Import failed: {error}. Previous session retained."
        )


def predict_current(current, metrics, reference, demographic, predictor=None):
    try:
        updated = predict_unassessed(current, predictor)
        return render_dashboard(
            updated,
            metrics,
            reference,
            demographic,
            "Saved model probabilities calculated. Existing predictions retained.",
        )
    except Exception as error:
        return failed_operation(
            current, f"Prediction failed: {error}. Previous session retained."
        )


def toggle_actual_current(current, metrics, reference, demographic):
    try:
        updated = toggle_actual(current)
        message = (
            "Actual outcome display enabled."
            if updated.show_actual
            else "Actual outcomes hidden."
        )
        return render_dashboard(
            updated, metrics, reference, demographic, message, clear_follow_up=False
        )
    except Exception as error:
        return failed_operation(current, f"Display unchanged: {error}")


def generate_incoming(
    size,
    current,
    metrics,
    reference,
    demographic,
    predictor=None,
    rng=None,
):
    try:
        updated = generate_batch(current, size, rng=rng, predictor=predictor)
        return render_dashboard(
            updated,
            metrics,
            reference,
            demographic,
            f"Added {int(size):,} synthetic field-combination encounters to the Director "
            "with saved-model probabilities. Actual outcomes remain unknown.",
        )
    except Exception as error:
        return failed_operation(
            current, f"Batch generation failed: {error}. Previous session retained."
        )


def generate_clinician_batch(size, current, metrics, reference, demographic):
    rendered = generate_incoming(size, current, metrics, reference, demographic)
    return (*rendered, rendered[2])


def clear_dashboard():
    # Clear even if the reference-date field currently contains invalid text.
    return (
        None,
        summary_html(None),
        "",
        None,
        "",
        None,
        "",
        "",
        None,
        "",
        "Cohort size: 0. Load or add encounters before generating a follow-up list.",
        [],
        None,
        "",
    )


def change_reference(history, reference):
    try:
        return planning_table_html(history, reference), ""
    except (ValueError, TypeError):
        return gr.skip(), "Enter a valid demo reference date in YYYY-MM-DD format."


def fill_clinician_form():
    try:
        draft, values = autofill_form()
        return (
            draft,
            *[values[column] for column in FORM_FIELDS],
            "Synthetic field-combination encounter generated. Review/edit the fields, then Submit. Nothing has been submitted or predicted.",
            gr.update(interactive=True),
        )
    except Exception as error:
        return (
            *[gr.skip() for _ in range(1 + len(FORM_FIELDS))],
            f"Auto-fill failed: {error}. Existing form and population retained.",
            gr.skip(),
        )


def clear_clinician_form():
    return (new_draft(), *[None for _ in FORM_FIELDS], "", gr.update(interactive=True))


def submit_clinician_form(
    current, draft, metrics, reference, demographic, *values, predictor=None
):
    try:
        updated, submitted = register_encounter(
            current, draft, dict(zip(FORM_FIELDS, values)), predictor
        )
        probability = float(updated.probabilities.iloc[-1])
        message = (
            f"Encounter registered. Estimated <30-day readmission probability: "
            f"**{probability:.2%}**. Actual outcome "
            "remains unknown. Use Clear Form or Auto-fill for another encounter."
        )
        rendered = render_dashboard(
            updated, metrics, reference, demographic, "Clinician demo encounter added."
        )
        return (*rendered, submitted, message, gr.update(interactive=False))
    except Exception as error:
        return (
            *failed_operation(current, gr.skip()),
            gr.skip(),
            f"Encounter not submitted: {error}",
            gr.skip(),
        )


def create_app(default_history=DEFAULT_HISTORY):
    reference_date = datetime.now(ZoneInfo("Europe/Lisbon")).date().isoformat()
    with gr.Blocks(
        title="Diabetes readmission · Director",
        analytics_enabled=False,
        fill_width=True,
        **(APPEARANCE if "theme" in inspect.signature(gr.Blocks).parameters else {}),
    ) as demo:
        gr.Markdown("# Diabetes hospital readmission", elem_id="app-heading")
        gr.Markdown(
            "**Academic retrospective demo · saved HGB_sigmoid model.** "
            "Not a medical device or clinical decision-support recommendation. "
            "Historical probabilities do not guarantee an individual's outcome.",
            elem_classes="compact-note",
        )
        history = gr.State(None)
        with gr.Tabs():
            with gr.Tab("Director dashboard"):
                gr.Markdown(
                    "**DEMO TIME ASSUMPTION:** the entire loaded batch represents the previous 30 days. The CSV has no event dates.",
                    elem_id="scenario-note",
                    elem_classes="compact-note",
                )
                summary = gr.HTML(summary_html(None))
                with gr.Accordion("Load CSV / scenario date", open=False):
                    with gr.Row():
                        upload = gr.File(
                            label="Replacement CSV · raw or processed format",
                            file_types=[".csv"],
                            type="filepath",
                            height=80,
                        )
                        with gr.Column(min_width=210, scale=0):
                            reference = gr.Textbox(
                                value=reference_date,
                                label="Demo reference date A · YYYY-MM-DD",
                            )
                            reload = gr.Button("Load test_sample.csv", size="sm")
                    reference_status = gr.Markdown("", elem_classes="compact-note")
                    gr.Markdown(
                        "Imports replace this session's batch. The source file is read only; "
                        "the demo date changes window labels only. The processed test sample "
                        "keeps its readmitted_30d outcomes hidden until explicitly requested.",
                        elem_classes="compact-note",
                    )
                metrics = gr.CheckboxGroup(
                    list(METRICS), value=DEFAULT_METRICS, label="Batch measures"
                )
                with gr.Row():
                    estimate = gr.Button(
                        "Predict Readmission in Less Than 30 Days", variant="primary"
                    )
                    actual = gr.Button("Actual Readmissions")
                    clear = gr.Button("Clear Dashboard")
                gr.Markdown(
                    "**Cohort estimate:** expected <30-day readmissions = sum of model "
                    "probabilities; expected percentage = 100 × their mean. Expected "
                    "values may be fractional. These encounter estimates are not "
                    "calendar forecasts. Historical actual outcomes remain separate.",
                    elem_classes="compact-note",
                )
                import_status = gr.Markdown("", elem_classes="compact-note")
                with gr.Row():
                    with gr.Column(scale=1, min_width=400):
                        gr.Markdown("### Loaded batch · assumed previous 30 days")
                        activity = gr.Plot()
                        activity_status = gr.Markdown(
                            "Awaiting CSV.", elem_classes="chart-note"
                        )
                    with gr.Column(scale=1, min_width=320):
                        gr.Markdown("### Early readmission comparison")
                        early_plot = gr.Plot()
                        early_status = gr.Markdown(
                            "Awaiting CSV.", elem_classes="chart-note"
                        )
                gr.Markdown("### Population and early-readmission demographics")
                demographic = gr.Dropdown(
                    choices=DEMOGRAPHIC_OPTIONS,
                    value=DEMOGRAPHIC_OPTIONS[0],
                    label="Break down by",
                )
                demographic_plot = gr.Plot()
                demographic_status = gr.Markdown(
                    "Load a CSV or generate incoming encounters to view demographics.",
                    elem_classes="chart-note",
                )
                planning = gr.HTML(planning_table_html(None, reference_date))
                with gr.Accordion("Simulate Incoming Patients", open=False):
                    gr.Markdown(
                        "Synthetic encounters combine independently sampled field values "
                        "from the eligible raw dataset. Derived fields are recomputed. "
                        "These combinations are not observed patients or clinically validated. "
                        "Each new encounter is predicted and added to this session; actual "
                        "outcomes remain unknown. The saved model is never refitted.",
                        elem_classes="compact-note",
                    )
                    with gr.Row():
                        batch_size = gr.Number(
                            value=20,
                            precision=0,
                            minimum=1,
                            maximum=1000,
                            label="Batch size (encounters)",
                            scale=0,
                        )
                        generate = gr.Button("Generate New Patient Batch")
                with gr.Accordion("Definitions", open=False):
                    gr.Markdown(
                        "**Early** means a recorded return **<30 days** from discharge. "
                        "The raw '<30', '>30' and 'NO' labels are preserved. "
                        "Exact elapsed days, first-ever intake and calendar trends cannot be recovered from this CSV. "
                        "The same-cohort outlook will need one reconciled discharge anchor per patient and a supported timing method. "
                        "No future patient inflow, beds, staff-hours or treatment effect is inferred here. "
                        "The Director sums saved-model probabilities without an individual cutoff. "
                        "TP + FP counts predicted positives; TP + FN counts actual positives. "
                        "Expected values cannot force a prediction to equal the unknown actual count. "
                        "The processed test data was previously exposed in project development; "
                        "this display is not an untouched final evaluation."
                    )
            with gr.Tab("Clinician dashboard"):
                gr.Markdown(
                    "## Cohort follow-up list\n"
                    f"Select the highest-risk {FOLLOW_UP_CAPACITY:.0%} of the full shared "
                    "dashboard cohort, rounded up. Score every encounter using the "
                    "Director's Predict button first. This is a demo capacity policy; "
                    "follow-up benefit has not been established.",
                    elem_classes="compact-note",
                )
                follow_up_button = gr.Button(
                    "Generate follow-up list", variant="primary"
                )
                follow_up_status = gr.Markdown(
                    "Cohort size: 0. Load or add encounters before generating a follow-up list."
                )
                follow_up_table = gr.Dataframe(
                    headers=["Rank", "Encounter ID", "Estimated risk"],
                    datatype=["number", "str", "str"],
                    value=[],
                    interactive=False,
                    label="Selected encounters · estimated <30-day readmission risk",
                )
                clinician = build_clinician_form()
                if clinician is not None:
                    with gr.Accordion(
                        "Generate Synthetic Batch for Director", open=False
                    ):
                        gr.Markdown(
                            "Generate new combinations of observed field values, predict "
                            "the batch, and add it to the shared Director population. "
                            "This does not submit or change the single-patient form. "
                            "Combinations are synthetic and not clinically validated.",
                            elem_classes="compact-note",
                        )
                        with gr.Row():
                            clinician_batch_size = gr.Number(
                                value=20,
                                precision=0,
                                minimum=1,
                                maximum=1000,
                                label="Batch size (encounters)",
                            )
                            clinician_generate = gr.Button(
                                "Generate Batch for Director"
                            )
                        clinician_batch_status = gr.Markdown("")
        outputs = [
            history,
            summary,
            import_status,
            activity,
            activity_status,
            early_plot,
            early_status,
            planning,
            demographic_plot,
            demographic_status,
            follow_up_status,
            follow_up_table,
        ]
        follow_up_button.click(
            generate_follow_up_list,
            inputs=history,
            outputs=[follow_up_status, follow_up_table],
            api_name=False,
            concurrency_id="director_state",
            concurrency_limit=1,
        )
        if clinician is not None:
            clinician_generate.click(
                generate_clinician_batch,
                inputs=[clinician_batch_size, history, metrics, reference, demographic],
                outputs=[*outputs, clinician_batch_status],
                api_name=False,
                concurrency_id="director_state",
                concurrency_limit=1,
            )
            form_inputs = [clinician["fields"][column] for column in FORM_FIELDS]
            form_outputs = [
                clinician["draft"],
                *form_inputs,
                clinician["status"],
                clinician["submit"],
            ]
            clinician["autofill"].click(
                fill_clinician_form,
                outputs=form_outputs,
                api_name=False,
                concurrency_id="director_state",
                concurrency_limit=1,
            )
            clinician["clear"].click(
                clear_clinician_form,
                outputs=form_outputs,
                api_name=False,
                concurrency_id="director_state",
                concurrency_limit=1,
            )
            clinician["none"].click(
                lambda: ["No"] * len(MEDICATION_FIELDS),
                outputs=[clinician["fields"][column] for column in MEDICATION_FIELDS],
                api_name=False,
                concurrency_id="director_state",
                concurrency_limit=1,
            )
            clinician["review"].click(
                review_form,
                inputs=[clinician["draft"], *form_inputs],
                outputs=clinician["status"],
                api_name=False,
                concurrency_id="director_state",
                concurrency_limit=1,
            )
            clinician["submit"].click(
                submit_clinician_form,
                inputs=[
                    history,
                    clinician["draft"],
                    metrics,
                    reference,
                    demographic,
                    *form_inputs,
                ],
                outputs=[
                    *outputs,
                    clinician["draft"],
                    clinician["status"],
                    clinician["submit"],
                ],
                api_name=False,
                concurrency_id="director_state",
                concurrency_limit=1,
            )
        metrics.change(
            bulk_chart,
            inputs=[history, metrics],
            outputs=[activity, activity_status],
            api_name=False,
            concurrency_id="director_state",
            concurrency_limit=1,
        )
        reference.change(
            change_reference,
            inputs=[history, reference],
            outputs=[planning, reference_status],
            api_name=False,
            concurrency_id="director_state",
            concurrency_limit=1,
        )
        demographic.change(
            demographics_chart,
            inputs=[history, demographic],
            outputs=[demographic_plot, demographic_status],
            api_name=False,
            concurrency_id="director_state",
            concurrency_limit=1,
        )
        estimate.click(
            predict_current,
            inputs=[history, metrics, reference, demographic],
            outputs=outputs,
            api_name=False,
            concurrency_id="director_state",
            concurrency_limit=1,
        )
        actual.click(
            toggle_actual_current,
            inputs=[history, metrics, reference, demographic],
            outputs=outputs,
            api_name=False,
            concurrency_id="director_state",
            concurrency_limit=1,
        )
        generate.click(
            generate_incoming,
            inputs=[batch_size, history, metrics, reference, demographic],
            outputs=outputs,
            api_name=False,
            concurrency_id="director_state",
            concurrency_limit=1,
        )
        clear.click(
            clear_dashboard,
            outputs=[*outputs, upload, reference_status],
            api_name=False,
            concurrency_id="director_state",
            concurrency_limit=1,
        )
        upload.upload(
            refresh_history,
            inputs=[upload, history, metrics, reference, demographic],
            outputs=outputs,
            api_name=False,
            concurrency_id="director_state",
            concurrency_limit=1,
        )
        reload.click(
            lambda current, selected, ref, dimension: refresh_history(
                default_history, current, selected, ref, dimension
            ),
            inputs=[history, metrics, reference, demographic],
            outputs=outputs,
            api_name=False,
            concurrency_id="director_state",
            concurrency_limit=1,
        )
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    args = parser.parse_args()
    app = create_app()
    api_options = (
        {"show_api": False}
        if "show_api" in inspect.signature(app.launch).parameters
        else {}
    )
    appearance = (
        APPEARANCE if "theme" in inspect.signature(app.launch).parameters else {}
    )
    app.launch(
        server_name="0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1",
        server_port=args.port,
        share=False,
        inbrowser=False,
        ssr_mode=False,
        max_file_size="64mb",
        **api_options,
        **appearance,
    )


if __name__ == "__main__":
    main()
