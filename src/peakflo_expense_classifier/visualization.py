"""Plotly charts for EDA and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix

from .evaluation import SplitEvaluationResult, confidence_coverage_table, per_class_metrics


def plot_class_distribution(df: pd.DataFrame, target_col: str) -> go.Figure:
    """Long-tail view of class frequencies."""

    counts = df[target_col].value_counts().reset_index()
    counts.columns = ["label", "count"]
    counts["pct"] = counts["count"] / counts["count"].sum()
    counts["cumulative_pct"] = counts["pct"].cumsum()
    counts["short_label"] = counts["label"].apply(lambda value: value[:42] + "..." if len(value) > 42 else value)

    figure = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Top 20 Categories", "Cumulative Coverage"),
        horizontal_spacing=0.12,
    )

    top20 = counts.head(20).sort_values("count", ascending=True)
    figure.add_trace(
        go.Bar(
            x=top20["count"],
            y=top20["short_label"],
            orientation="h",
            marker_color="#177E89",
            text=top20["count"],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    figure.add_trace(
        go.Scatter(
            x=np.arange(1, len(counts) + 1),
            y=counts["cumulative_pct"] * 100,
            mode="lines+markers",
            marker=dict(size=5, color="#DB3A34"),
            line=dict(width=2, color="#DB3A34"),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    figure.add_hline(y=80, line_dash="dash", line_color="gray", row=1, col=2)
    figure.update_xaxes(title_text="Record count", row=1, col=1)
    figure.update_yaxes(title_text="Category", row=1, col=1)
    figure.update_xaxes(title_text="Number of categories included", row=1, col=2)
    figure.update_yaxes(title_text="Cumulative coverage (%)", row=1, col=2)
    figure.update_layout(height=500, margin=dict(l=20, r=20, t=60, b=20))
    return figure


def plot_vendor_purity(df: pd.DataFrame, target_col: str) -> go.Figure:
    """Show how concentrated vendors are by account category."""

    vendor_stats = (
        df.groupby("vendorId")
        .agg(records=("vendorId", "size"), unique_accounts=(target_col, "nunique"))
        .reset_index()
    )

    figure = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Accounts per Vendor", "Vendor Volume vs Breadth"),
        horizontal_spacing=0.12,
    )

    histogram_data = vendor_stats["unique_accounts"].value_counts().sort_index().reset_index()
    histogram_data.columns = ["unique_accounts", "vendor_count"]

    figure.add_trace(
        go.Bar(
            x=histogram_data["unique_accounts"],
            y=histogram_data["vendor_count"],
            marker_color="#177E89",
            text=histogram_data["vendor_count"],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=vendor_stats["records"],
            y=vendor_stats["unique_accounts"],
            mode="markers",
            marker=dict(size=8, color="#FFC857", opacity=0.7),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    figure.update_xaxes(title_text="Unique accounts", row=1, col=1)
    figure.update_yaxes(title_text="Vendors", row=1, col=1)
    figure.update_xaxes(title_text="Records per vendor", type="log", row=1, col=2)
    figure.update_yaxes(title_text="Unique accounts", row=1, col=2)
    figure.update_layout(height=420, margin=dict(l=20, r=20, t=60, b=20))
    return figure


def plot_amount_distribution(df: pd.DataFrame, target_col: str) -> go.Figure:
    """Visualize the heavy-tailed amount feature."""

    figure = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Transaction Amounts", "Top Categories by Amount"),
        horizontal_spacing=0.12,
    )

    positive_amounts = df.loc[df["itemTotalAmount"] > 0, "itemTotalAmount"]
    figure.add_trace(
        go.Histogram(
            x=np.log10(positive_amounts + 1),
            nbinsx=50,
            marker_color="#084C61",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    top_labels = df[target_col].value_counts().head(8).index
    df_plot = df.loc[df[target_col].isin(top_labels)].copy()
    df_plot["log_amount"] = np.sign(df_plot["itemTotalAmount"]) * np.log10(np.abs(df_plot["itemTotalAmount"]) + 1)
    for label in top_labels:
        subset = df_plot.loc[df_plot[target_col] == label]
        figure.add_trace(
            go.Box(
                y=subset["log_amount"],
                name=label[:24] + ("..." if len(label) > 24 else ""),
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    figure.update_xaxes(title_text="log10(amount + 1)", row=1, col=1)
    figure.update_yaxes(title_text="Count", row=1, col=1)
    figure.update_yaxes(title_text="Signed log10 amount", row=1, col=2)
    figure.update_layout(height=440, margin=dict(l=20, r=20, t=60, b=80))
    return figure


def plot_confidence_curve(result: SplitEvaluationResult) -> go.Figure:
    """Coverage vs accuracy at different review thresholds."""

    curve = confidence_coverage_table(result)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=curve["coverage"] * 100,
            y=curve["accuracy"] * 100,
            mode="lines+markers",
            marker=dict(size=8, color="#177E89"),
            line=dict(width=2, color="#177E89"),
            text=[f"threshold={threshold:.2f}" for threshold in curve["threshold"]],
            hovertemplate="%{text}<br>coverage=%{x:.1f}%<br>accuracy=%{y:.1f}%<extra></extra>",
        )
    )
    figure.update_layout(
        title="Confidence vs Coverage",
        xaxis_title="Coverage (%)",
        yaxis_title="Accuracy (%)",
        height=380,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return figure


def plot_per_class_bars(result: SplitEvaluationResult) -> go.Figure:
    """Show best and worst performing classes with enough support."""

    metrics = per_class_metrics(result)
    supported = metrics.loc[metrics["support"] >= 3].copy()
    best = supported.nlargest(12, "f1_score").sort_values("f1_score")
    worst = supported.nsmallest(12, "f1_score").sort_values("f1_score")

    figure = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=("Best Classes by F1", "Worst Classes by F1"),
        vertical_spacing=0.18,
    )

    figure.add_trace(
        go.Bar(
            x=best["f1_score"],
            y=best["label"],
            orientation="h",
            marker_color="#177E89",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=worst["f1_score"],
            y=worst["label"],
            orientation="h",
            marker_color="#DB3A34",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    figure.update_xaxes(range=[0, 1.05], title_text="F1 score", row=1, col=1)
    figure.update_xaxes(range=[0, 1.05], title_text="F1 score", row=2, col=1)
    figure.update_yaxes(automargin=True, row=1, col=1)
    figure.update_yaxes(automargin=True, row=2, col=1)
    figure.update_layout(
        height=820,
        margin=dict(l=60, r=30, t=60, b=40),
    )
    return figure


def plot_confusion_heatmap(result: SplitEvaluationResult, top_n: int = 15) -> go.Figure:
    """Confusion matrix for the most common classes in the evaluated split."""

    top_labels = result.predictions["truth"].value_counts().head(top_n).index.tolist()
    mask = result.predictions["truth"].isin(top_labels) & result.predictions["prediction"].isin(top_labels)
    subset = result.predictions.loc[mask]
    cm = confusion_matrix(subset["truth"], subset["prediction"], labels=top_labels)
    normalized = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    normalized = np.nan_to_num(normalized)
    short_labels = [label[:28] + "..." if len(label) > 28 else label for label in top_labels]

    figure = go.Figure(
        data=go.Heatmap(
            z=normalized,
            x=short_labels,
            y=short_labels,
            text=cm,
            texttemplate="%{text}",
            colorscale="Blues",
            zmin=0,
            zmax=1,
            hovertemplate="True=%{y}<br>Pred=%{x}<br>count=%{text}<br>rate=%{z:.2f}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Confusion Matrix (Top Classes)",
        xaxis_title="Predicted",
        yaxis_title="True",
        yaxis=dict(autorange="reversed"),
        height=650,
        margin=dict(l=20, r=20, t=60, b=120),
    )
    return figure
