from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
METRICS_PATH = OUTPUTS_ROOT / "metrics" / "development_metrics.csv"
SUMMARY_PATH = OUTPUTS_ROOT / "metrics" / "dataset_summary.csv"
REPORT_PATH = PROJECT_ROOT / "Midterm_Report.docx"


def _metric_col(metrics: pd.DataFrame, preferred: str, fallback: str | None = None) -> str:
    if preferred in metrics.columns:
        return preferred
    if fallback and fallback in metrics.columns:
        return fallback
    raise KeyError(f"Missing metric column: {preferred}")


def _set_normal_style(document: Document) -> None:
    normal = document.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(10.5)
    for style_name in ("Heading 1", "Heading 2"):
        style = document.styles[style_name]
        style.font.name = "Arial"
        style.font.color.rgb = RGBColor(31, 78, 121)


def _add_metric_table(document: Document, metrics: pd.DataFrame) -> None:
    auc_col = _metric_col(metrics, "norm_auc", "raw_auc")
    pauc_col = _metric_col(metrics, "norm_pauc_0_1", "raw_pauc_0_1")
    omega_col = "norm_omega_style" if "norm_omega_style" in metrics.columns else None
    source_col = "norm_auc_source" if "norm_auc_source" in metrics.columns else None
    target_col = "norm_auc_target" if "norm_auc_target" in metrics.columns else None

    cols = ["Machine", "Train", "Target train", "Epochs", "AUC", "pAUC@0.1"]
    if source_col and target_col:
        cols.extend(["AUC source", "AUC target"])
    if omega_col:
        cols.append("Omega-style")

    table = document.add_table(rows=1, cols=len(cols))
    table.style = "Table Grid"
    for cell, text in zip(table.rows[0].cells, cols):
        cell.text = text

    for _, row in metrics.iterrows():
        cells = table.add_row().cells
        values: list[str] = [
            str(row["machine_type"]),
            str(int(row["train_files"])),
            str(int(row.get("target_train_files", 0))) if "target_train_files" in metrics.columns else "-",
            str(int(row.get("epochs_ran", 0))) if "epochs_ran" in metrics.columns else "-",
            f"{row[auc_col]:.4f}",
            f"{row[pauc_col]:.4f}",
        ]
        if source_col and target_col:
            values.extend([f"{row[source_col]:.4f}", f"{row[target_col]:.4f}"])
        if omega_col:
            values.append(f"{row[omega_col]:.4f}")
        for cell, value in zip(cells, values):
            cell.text = value


def _add_bullets(document: Document, items: list[str]) -> None:
    for item in items:
        document.add_paragraph(item, style="List Bullet")


def _add_picture_if_exists(document: Document, path: Path, caption: str) -> None:
    if path.exists():
        document.add_picture(str(path), width=Inches(5.8))
        document.add_paragraph(caption)


def build_report() -> None:
    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"Metrics file not found: {METRICS_PATH}")
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Dataset summary file not found: {SUMMARY_PATH}. Run validate first.")

    metrics = pd.read_csv(METRICS_PATH)
    dataset_summary = pd.read_csv(SUMMARY_PATH)
    auc_col = _metric_col(metrics, "norm_auc", "raw_auc")
    pauc_col = _metric_col(metrics, "norm_pauc_0_1", "raw_pauc_0_1")
    omega_col = "norm_omega_style" if "norm_omega_style" in metrics.columns else None

    mean_auc = metrics[auc_col].mean()
    mean_pauc = metrics[pauc_col].mean()
    mean_omega = metrics[omega_col].mean() if omega_col else None

    document = Document()
    _set_normal_style(document)
    section = document.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Midterm Progress Report")
    run.bold = True
    run.font.size = Pt(22)
    run.font.name = "Arial"

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("Unsupervised Anomalous Sound Detection for Machine Condition Monitoring")
    run.font.size = Pt(12)
    run.font.name = "Arial"

    document.add_paragraph("DAT301m - FPT University")
    document.add_paragraph("Team: Trinh Vy Kiet, Nguyen Thanh Phat, Pham Hoang Phuc")

    document.add_heading("1. Executive Summary", level=1)
    document.add_paragraph(
        "The optimized code keeps the project direction unchanged: an unsupervised ASD pipeline "
        "with Log-Mel and MFCC fusion, a convolutional autoencoder, reconstruction-error scoring, "
        "and score normalization. The implementation now prioritizes full normal training data, "
        "domain-aware validation, and DCASE-style reporting."
    )
    summary_items = [
        "The dataset parser, feature extraction, model training, scoring, plotting, and report generation remain reproducible from the command line.",
        f"The current metrics file reports mean AUC {mean_auc:.4f} and mean pAUC@0.1 {mean_pauc:.4f}.",
        "The optimized trainer preserves scarce target-domain normal clips instead of letting them disappear from the fit set.",
        "Evaluation dataset labels are hidden, so official evaluation metrics are not claimed at midterm.",
    ]
    if mean_omega is not None:
        summary_items.insert(2, f"The domain-aware omega-style harmonic mean is {mean_omega:.4f}.")
    _add_bullets(document, summary_items)

    document.add_heading("2. Dataset Readiness", level=1)
    dataset_counts = dataset_summary.groupby(["dataset", "split"])["count"].sum().reset_index()
    table = document.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    for cell, text in zip(table.rows[0].cells, ["Dataset", "Split", "Files"]):
        cell.text = text
    for _, row in dataset_counts.iterrows():
        cells = table.add_row().cells
        cells[0].text = str(row["dataset"])
        cells[1].text = str(row["split"])
        cells[2].text = str(int(row["count"]))

    document.add_heading("3. Optimized Pipeline", level=1)
    _add_bullets(
        document,
        [
            "Feature extraction keeps the original fixed tensor interface while adding configurable Log-Mel, MFCC, and fusion ablations.",
            "Default preprocessing avoids per-clip max dB normalization and uses edge padding to reduce artificial spectrogram frames.",
            "Feature normalization is now per frequency bin and channel, fitted only on the training-fit partition.",
            "The optimized autoencoder adds BatchNorm, GaussianNoise, L2/AdamW regularization, a tighter bottleneck, EarlyStopping, and ReduceLROnPlateau.",
            "Metrics now include overall AUC/pAUC plus source-domain AUC, target-domain AUC, and omega-style harmonic mean when labels are available.",
        ],
    )

    document.add_heading("4. Development Results", level=1)
    _add_metric_table(document, metrics)
    document.add_paragraph(
        "Raw MSE and normalized MSE have identical per-machine AUC because z-score normalization is a monotonic affine transform within one machine. "
        "Normalization remains useful for calibration and cross-machine reporting."
    )

    fig_dir = OUTPUTS_ROOT / "figures"
    for image_name, caption in [
        ("fan_loss_curve.png", "Figure 1. Fan autoencoder loss curve."),
        ("fan_score_distribution_normalized.png", "Figure 2. Fan normalized score distribution."),
        ("fan_score_distribution_domain_raw.png", "Figure 3. Fan domain-aware raw score distribution."),
        ("fan_roc.png", "Figure 4. Fan ROC curve."),
    ]:
        _add_picture_if_exists(document, fig_dir / image_name, caption)

    document.add_heading("5. Interpretation and Next Steps", level=1)
    _add_bullets(
        document,
        [
            "Rerun all seven development machines with the optimized defaults and full train set before updating final claims.",
            "Run controlled ablations for feature_mode=logmel, feature_mode=mfcc, and feature_mode=fusion.",
            "Compare score_mode=mean with score_mode=topk_time, but avoid choosing per-machine settings using hidden evaluation labels.",
            "Use the additional training dataset only after the development pipeline is stable.",
        ],
    )

    document.add_section(WD_SECTION.NEW_PAGE)
    document.add_heading("Appendix: Reproduction Commands", level=1)
    document.add_paragraph(r'& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\train_evaluate.py" validate')
    document.add_paragraph(r'& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\train_evaluate.py" smoke-feature --machine fan')
    document.add_paragraph(
        r'& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\train_evaluate.py" run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --epochs 60 --batch-size 32 --overwrite-metrics'
    )

    document.save(REPORT_PATH)
    print(REPORT_PATH)


if __name__ == "__main__":
    build_report()
