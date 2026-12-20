"""Build Plotly figures from the current analysis only."""

import plotly.express as px


def figures(data, metric, group, operation):
    numeric = list(data.select_dtypes(include="number"))
    if group:
        counts = data[group].value_counts().head(12)
        yield px.pie(
            names=counts.index,
            values=counts.values,
            hole=0.45,
            title=f"Most frequent {group} values",
        )
        summary = data.groupby(group, observed=True)[metric].agg(operation).nlargest(12)
        yield px.bar(
            x=summary.values,
            y=summary.index.astype(str),
            orientation="h",
            title=f"{operation.title()} of {metric} by {group}",
        )
    others = [column for column in numeric if column != metric]
    if others:
        yield px.scatter(data, x=others[0], y=metric, title=f"{metric} vs {others[0]}")
        columns = [metric] + others[:11]
        yield px.imshow(
            data[columns].corr(),
            zmin=-1,
            zmax=1,
            title="Numeric correlations",
            color_continuous_scale="RdBu",
        )
    yield px.line(y=data[metric].to_numpy(), title=f"{metric} in file order")
    yield px.box(data, y=metric, title=f"{metric} spread")
    yield px.histogram(data, x=metric, title=f"{metric} distribution")


def render_charts(data, metric, group, operation):
    if metric is None:
        counts = data[group].value_counts().head(15)
        plots = [
            px.bar(x=counts.index.astype(str), y=counts.values, title=f"{group} counts")
        ]
    else:
        plots = figures(data, metric, group, operation)
    charts = []
    for plot in plots:
        plot.update_layout(
            template="plotly_dark", paper_bgcolor="#1e1e2f", plot_bgcolor="#1e1e2f"
        )
        charts.append(plot.to_html(include_plotlyjs="cdn"))
    return charts


def result_charts(table, plan):
    if table.empty:
        return []
    if plan.mode == "correlation":
        plots = [
            px.imshow(
                table,
                zmin=-1,
                zmax=1,
                color_continuous_scale="RdBu",
                title="Pearson correlation",
            )
        ]
    elif plan.mode == "outliers":
        plots = [
            px.scatter(
                table,
                x="Record",
                y="Value",
                color="Metric",
                hover_data=["Lower", "Upper"],
                title="Outliers beyond 1.5 × IQR",
            )
        ]
    else:
        plots = []
        columns = [
            col
            for col in table.select_dtypes(include="number")
            if col not in (plan.group, "Record") and not col.endswith(" baseline")
        ]
        for column in columns[:7]:
            if plan.date and not plan.rank and table.Period.nunique() > 1:
                plots.append(
                    px.line(
                        table.sort_values("Period"),
                        x="Period",
                        y=column,
                        color=plan.group,
                        markers=True,
                        title=column,
                    )
                )
            else:
                labels = [
                    key
                    for key in (
                        plan.group,
                        "Period" if plan.date else None,
                        "Record" if plan.mode == "rows" else None,
                    )
                    if key
                ]
                axis = (
                    table[labels].astype(str).agg(" · ".join, axis=1)
                    if labels
                    else ["Overall"]
                )
                plots.append(
                    px.bar(
                        x=axis,
                        y=table[column],
                        title=column,
                        labels={"x": " / ".join(labels), "y": column},
                    )
                )
    return [
        plot.update_layout(template="plotly_dark").to_html(include_plotlyjs="cdn")
        for plot in plots
    ]
