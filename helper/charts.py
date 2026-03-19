import os
import requests
import itertools
import pandas as pd
from copy import deepcopy
from collections import Counter
from datetime import datetime
from collections import defaultdict
import json
from sqlalchemy import (
    func, text, cast, DATE, VARCHAR, INTEGER, or_, FLOAT, case
)
from sqlalchemy.dialects.postgresql import INTERVAL, JSONB
from sqlalchemy.sql.functions import concat
from projectname.db import db, airflow_db
from projectname.models.tasks import Tasks
from projectname.models.completions import Completions
from projectname.models.charts import ChartsData
from projectname.models.user_projects import ProjectView, UserProjects
from sqlalchemy.orm import load_only
from projectname.utils.labeling_config import parse_config
from projectname.utils.misc import logger
from projectname.helpers.global_entities import AIRFLOW_URL
from projectname.helpers.custom_filters import convert_datetime_to_ago
from functools import reduce

AVAILABLE_CHARTS = {
    "tasks": [
        "task_summary",
        "task_created_by",
        "annotator_summary",
        'label_frequency',
        'label_avg_frequency',
        'label_frequency_by_annotator',
        'label_variability_by_distinct_value',
        'length_of_extractions_by_tokens',
        'numeric_value_in_label',
        # 'confusion_with_other_entities'
    ],
    "team_productivity": [
        'completion_summary',
        'completions_per_annotator',
        'completions_by_annotator_over_time',
        'average_time_per_submitted_completions',
        'new_completions_over_time',
    ],
    "iaa": [
        'high_level_IAA_between_all_common_tasks',
        'high_level_IAA_between_all_common_tasks_assertion',
        'IAA_between_and_on_all_common_task',
        'IAA_between_and_on_all_common_task_assertion',
        'IAA_between_all_common_tasks',
        'IAA_between_all_common_tasks_assertion',
        'prediction_vs_ground_truth',
        'all_extracted_chunks',
        'chunk_extracted_by_annotator',
        'chunk_extracted_by_label',
    ]
}


no_data_found = {
    "layout": {
        "xaxis": {"visible": False},
        "yaxis": {"visible": False},
        "annotations": [
            {
                "text": "No matching data found",
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"size": 28},
            }
        ],
    }
}
no_annotator_found = {
    "layout": {
        "xaxis": {"visible": False},
        "yaxis": {"visible": False},
        "annotations": [
            {
                "text": "No annotators found",
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"size": 28},
            }
        ],
    }
}
# Task tab


def get_ner_label_config(label_config, tag_type: list = ["Labels"]):
    return next((
        meta for meta in parse_config(label_config).values()
        if meta.get("type") in tag_type
    ), {})


def get_common_tasks(project_id, selected_annotators):
    task_ids = set()
    for task in Tasks.get_tasks(
        project_id, fields=["status", "assigned_to", "task_id"]
    ):
        if not set(selected_annotators).issubset(task.status.keys()):
            continue
        if not all(
            task.status[ann] in ["submitted", "reviewed"]
            for ann in selected_annotators
        ):
            continue
        task_ids.add(task.task_id)
    return task_ids


def task_summary(project_id: int, **kwargs):
    context = {}
    user_project = ProjectView.get_project_by_project_id(project_id)

    context["total_tasks"] = {
        "data": [
            {
                "type": "indicator",
                "mode": "number",
                "title": {"text": "Total tasks"},
                "value": 0,
                "domain": {"x": [0, 1], "y": [0, 1]},
            }
        ],
        "layout": {"height": 200, "margin": {"t": 0, "b": 0, "l": 0, "r": 0}},
    }

    context["total_tasks_in_last_30_days"] = {
        "data": [
            {
                "type": "indicator",
                "mode": "number",
                "title": {"text": "Total tasks in last 30 days"},
                "value": 0,
                "domain": {"x": [0, 1], "y": [0, 1]},
            }
        ],
        "layout": {"height": 200, "margin": {"t": 0, "b": 0, "l": 0, "r": 0}},
    }

    title = "Tasks by status"
    if not user_project.total_tasks:
        no_data_found["layout"]["title"] = title
        context["number_of_task_completed_pending"] = no_data_found
        return context

    context["total_tasks"]["data"][0]["value"] = user_project.total_tasks

    task_counts = {
        "incomplete": 0,
        "inprogress": 0,
        "submitted": 0,
        "reviewed": 0,
    }
    for count in Tasks.get_tasks_status_with_counts(project_id=project_id):
        task_counts[count.status] = count.count
    context["number_of_task_completed_pending"] = {
        "data": [
            {
                "type": "pie",
                "labels": ["Incomplete", "In Progress", "Submitted", "Reviewed"],
                "values": [task_counts[status] for status in task_counts.keys()],
                "marker": {"colors": ["#dc3545", "#ffc107", "#17a2b8", "#28a745"]},
                "texttemplate": "%{percent:.2%}",
                "hovertemplate": "Status: %{label}<br>Percentage: %{percent:.2%}<br>Count: %{value}<extra></extra>",
            }
        ],
        "layout": {
            "title": title,
            "height": 400,
        },
    }

    context["total_tasks_in_last_30_days"]["data"][0]["value"] = (
        Tasks.query.with_entities(
            func.count().label("count"),
        )
        .filter(
            cast(Tasks.created_at, DATE).between(
                cast(func.now() + func.cast(concat(-30, " DAY"), INTERVAL), DATE),
                cast(func.now() + func.cast(concat(0, " DAY"), INTERVAL), DATE),
            ),
            Tasks.project_id == project_id,
        )
        .first()[0]
        or 0
    )

    return context


def task_created_by(project_id: int, **kwargs):
    context = {}
    task_created_by = (
        Tasks.query.with_entities(Tasks.created_by, func.count().label("count"))
        .filter(Tasks.project_id == project_id)
        .group_by(text("created_by"))
        .all()
    )

    title = "Tasks Created By"
    if not len(task_created_by):
        no_data_found["layout"]["title"] = title
        return no_data_found

    task_created_by = pd.DataFrame(task_created_by)
    task_created_by.columns = ["created_by", "count"]
    context["data"] = [
        {
            "values": task_created_by["count"].astype("str").tolist(),
            "labels": task_created_by["created_by"].tolist(),
            "type": "pie",
        }
    ]

    context["layout"] = {"title": title, "height": 400}
    return context


# Frequency
def label_frequency(project_id: int, **kwargs):
    context = {}
    project = (
        UserProjects.query.filter_by(project_id=project_id)
        .options(load_only("label_config"))
        .first()
    )

    ner_lables = get_ner_label_config(project.label_config)
    labels = ner_lables.get("labels", [])
    label_frequency_sub = (
        Completions.query.with_entities(
            func.jsonb_array_elements(
                func.jsonb_array_elements(
                    func.jsonb_array_elements(cast(Completions.completions, JSONB)).op(
                        "->"
                    )("result")
                )
                .op("->")("value")
                .op("->")(
                    func.jsonb_array_elements(
                        func.jsonb_array_elements(
                            cast(Completions.completions, JSONB)
                        ).op("->")("result")
                    ).op("->>")("type")
                )
            ).label("label"),
            func.count().label("frequency"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("deleted_at")
            .label("deleted_at"),
        )
        .filter(Completions.project_id == project_id)
        .group_by(text("label"), text("deleted_at"))
        .order_by(text("label"))
        .subquery()
    )

    label_frequency = (
        db.session.query(label_frequency_sub)
        .with_entities(
            label_frequency_sub.c.label,
            label_frequency_sub.c.frequency,
        )
        .filter(label_frequency_sub.c.deleted_at == None)
        .group_by(text("label"), text("deleted_at"), text("frequency"))
        .order_by(text("label"))
        .all()
    )
    ner_label_frequency = []
    for label in label_frequency:
        if label[0] in labels:
            ner_label_frequency.append(label)
    title = "Total Label Frequency Across Completions"
    if not len(ner_label_frequency):
        no_data_found["layout"]["title"] = title
        return no_data_found

    label_frequency = pd.DataFrame(ner_label_frequency)
    label_frequency.columns = ["label", "frequency"]

    min_label = label_frequency.iloc[label_frequency[["frequency"]].idxmin()]
    max_label = label_frequency.iloc[label_frequency[["frequency"]].idxmax()]

    context["data"] = [
        {
            "x": label_frequency["label"].tolist(),
            "y": label_frequency["frequency"].tolist(),
            "type": "bar",
            "name": "Count",
        },
        {
            "x": min_label["label"].tolist(),
            "y": min_label["frequency"].tolist(),
            "mode": "markers",
            "type": "scatter",
            "name": "Minimum",
            "marker": {"size": 12},
        },
        {
            "x": max_label["label"].tolist(),
            "y": max_label["frequency"].tolist(),
            "mode": "markers",
            "type": "scatter",
            "name": "Maximum",
            "marker": {"size": 12},
        },
    ]

    context["layout"] = {
        "margin": dict(b=250),
        "height": 600,
        "title": title,
        "xaxis": {"title": "Label"},
        "yaxis": {"title": "Total number of occurrences"},
    }
    return context


def label_avg_frequency(project_id: int, **kwargs):
    context = {}
    project = (
        UserProjects.query.filter_by(project_id=project_id)
        .options(load_only("label_config"))
        .first()
    )

    ner_lables = get_ner_label_config(project.label_config)
    labels = ner_lables.get("labels", [])
    label_frequency_subquery = (
        Completions.query.with_entities(
            func.jsonb_array_elements(
                func.jsonb_array_elements(
                    func.jsonb_array_elements(cast(Completions.completions, JSONB)).op(
                        "->"
                    )("result")
                )
                .op("->")("value")
                .op("->")(
                    func.jsonb_array_elements(
                        func.jsonb_array_elements(
                            cast(Completions.completions, JSONB)
                        ).op("->")("result")
                    ).op("->>")("type")
                )
            ).label("label"),
            func.count().label("frequency"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("deleted_at")
            .label("deleted_at"),
        )
        .filter(Completions.project_id == project_id)
        .group_by(text("label"), text("deleted_at"))
        .subquery()
    )

    total_completions_sub = (
        Completions.query.with_entities(
            func.count(func.json_array_length(
                Completions.completions)).label("total"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("deleted_at")
            .label("deleted_at"),
        )
        .filter(Completions.project_id == project_id)
        .group_by(text("deleted_at"))
        .subquery()
    )

    total_completions = (
        db.session.query(total_completions_sub)
        .with_entities(
            total_completions_sub.c.total,
        )
        .filter(total_completions_sub.c.deleted_at == None)
        .first()
        or 0
    )
    total_completions = (
        total_completions if type(
            total_completions) == int else total_completions[0]
    )

    label_frequency_by_avg = (
        db.session.query(label_frequency_subquery)
        .with_entities(
            label_frequency_subquery.c.label,
            label_frequency_subquery.c.frequency,
            cast(
                cast((label_frequency_subquery.c.frequency),
                     FLOAT) / total_completions,
                VARCHAR,
            ).label("average"),
        )
        .filter(label_frequency_subquery.c.deleted_at == None)
        .order_by(
            text("label"),
        )
        .all()
    )
    ner_label_frequency = []
    for label in label_frequency_by_avg:
        if label[0] in labels:
            ner_label_frequency.append(label)
    label_frequency_by_avg = ner_label_frequency
    title = "Average Label Frequency Per Completion"
    if not len(label_frequency_by_avg):
        no_data_found["layout"]["title"] = title
        return no_data_found

    label_frequency_by_avg = pd.DataFrame(label_frequency_by_avg)
    label_frequency_by_avg.columns = ["label", "frequency", "average"]
    min_label = label_frequency_by_avg.iloc[
        label_frequency_by_avg[["frequency"]].idxmin()
    ]
    max_label = label_frequency_by_avg.iloc[
        label_frequency_by_avg[["frequency"]].idxmax()
    ]

    context["data"] = [
        {
            "x": label_frequency_by_avg["label"].tolist(),
            "y": label_frequency_by_avg["average"].tolist(),
            "type": "bar",
            "name": "Average",
            "hovertemplate": "%{y:.3f}",
        },
        {
            "x": min_label["label"].tolist(),
            "y": min_label["average"].tolist(),
            "mode": "markers",
            "type": "scatter",
            "name": "Minimum",
            "marker": {"size": 12},
            "hovertemplate": "%{y:.3f}",
        },
        {
            "x": max_label["label"].tolist(),
            "y": max_label["average"].tolist(),
            "mode": "markers",
            "type": "scatter",
            "name": "Maximum",
            "marker": {"size": 12},
            "hovertemplate": "%{y:.3f}",
        },
    ]

    context["layout"] = {
        "margin": dict(b=250),
        "height": 600,
        "title": title,
        "xaxis": {"title": "Label"},
        "yaxis": {"title": "Average number of occurrences"},
    }
    return context


def label_frequency_by_annotator(project_id: int, **kwargs):
    context = {}
    project = (
        UserProjects.query.filter_by(project_id=project_id)
        .options(load_only("label_config"))
        .first()
    )

    ner_lables = get_ner_label_config(project.label_config)
    labels = ner_lables.get("labels", [])
    subquery = (
        Completions.query.with_entities(
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("created_username")
            .label("created_username"),
            func.jsonb_array_elements(
                func.jsonb_array_elements(
                    func.jsonb_array_elements(cast(Completions.completions, JSONB)).op(
                        "->"
                    )("result")
                )
                .op("->")("value")
                .op("->")(
                    func.jsonb_array_elements(
                        func.jsonb_array_elements(
                            cast(Completions.completions, JSONB)
                        ).op("->")("result")
                    ).op("->>")("type")
                )
            ).label("label"),
            func.count().label("frequency"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("deleted_at")
            .label("deleted_at"),
        )
        .filter(Completions.project_id == project_id)
        .group_by(text("created_username"), text("label"), text("deleted_at"))
        .order_by(text("created_username"), text("label"))
        .subquery()
    )

    label_frequency_by_annotator = (
        db.session.query(subquery)
        .with_entities(
            subquery.c.created_username,
            subquery.c.label,
            subquery.c.frequency,
        )
        .filter(subquery.c.deleted_at == None)
        .group_by(
            text("created_username"),
            text("label"),
            text("frequency"),
            text("deleted_at"),
        )
        .order_by(text("created_username"), text("label"))
        .all()
    )

    label_frequency_by_annotator = list(
        filter(lambda label: label[1] in labels, label_frequency_by_annotator)
    )
    title = "Label Frequency By Annotator"
    if not len(label_frequency_by_annotator):
        no_data_found["layout"]["title"] = title
        return no_data_found

    label_frequency_by_annotator = pd.DataFrame(label_frequency_by_annotator)
    label_frequency_by_annotator.columns = [
        "created_username", "label", "frequency"]
    label_grouped = label_frequency_by_annotator.groupby(
        label_frequency_by_annotator.label
    )

    context["data"] = []
    for label, group in label_grouped:
        context["data"].append(
            {
                "x": group["created_username"].tolist(),
                "y": group["frequency"].tolist(),
                "name": label,
                "type": "bar",
                "text": group["frequency"].tolist(),
                "textposition": "auto",
                "hoverinfo": "none",
            }
        )

    context["layout"] = {
        "title": title,
        "xaxis": {"title": "Annotator", "type": "category"},
        "yaxis": {"title": "Total Number of Occurrences"},
    }
    return context


def annotator_summary(project_id: int, **kwargs):
    context = {"data": []}
    annotator_status = defaultdict(lambda: defaultdict(int))
    annotators = kwargs.get("annotators", [])
    if kwargs.get("annotators"):
        annotators = json.loads(kwargs["annotators"])
    filters = [Tasks.status.op("->")(ann) != None for ann in annotators]
    tasks = (
        Tasks.query.filter(Tasks.project_id == project_id, or_(*filters))
        .with_entities(Tasks.status)
        .all()
    )
    for task in tasks:
        for annotator, status in task[0].items():
            if annotator not in annotators:
                continue
            annotator_status[annotator][status] += 1

    status_colors = {
        "incomplete": ["Incomplete", "#dc3545"],
        "inprogress": ["Inprogress", "#ffc107"],
        "submitted": ["Submitted", "#17a2b8"],
        "reviewed": ["Reviewed", "#28a745"],
        "rejected": ["To Correct", "#FB4C00"],
    }

    title = "Annotator Summary"
    if not annotator_status:
        no_data_found["layout"]["title"] = title
        return no_data_found

    for status in status_colors.keys():
        context["data"].append({
            "x": annotators,
            "y": [annotator_status[ann][status] for ann in annotators],
            "name": status_colors[status][0],
            "type": "bar",
            "marker": {
                "color": status_colors[status][1]
            }
        })

    context["layout"] = {
        "margin": dict(b=250),
        "height": 600,
        "title": title,
        "xaxis": {"title": "Annotator", "type": "category"},
        "yaxis": {"title": "Number of tasks according to status"},
        "barmode": "group",
    }
    return context


# Variability
def label_variability_by_distinct_value(project_id: int, **kwargs):
    context = {}
    subquery = (
        Completions.query.with_entities(
            func.jsonb_array_elements(
                func.jsonb_array_elements(
                    func.jsonb_array_elements(cast(Completions.completions, JSONB)).op(
                        "->"
                    )("result")
                )
                .op("->")("value")
                .op("->")(
                    func.jsonb_array_elements(
                        func.jsonb_array_elements(
                            cast(Completions.completions, JSONB)
                        ).op("->")("result")
                    ).op("->>")("type")
                )
            ).label("label"),
            func.jsonb_array_elements(
                func.jsonb_array_elements(cast(Completions.completions, JSONB)).op(
                    "->"
                )("result")
            )
            .op("->")("value")
            .op("->>")("text")
            .label("text"),
            func.count().label("frequency"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("deleted_at")
            .label("deleted_at"),
        )
        .filter(Completions.project_id == project_id)
        .group_by(text("label"), text("text"), text("deleted_at"))
        .subquery()
    )

    label_variability_distinct = (
        db.session.query(subquery)
        .with_entities(
            subquery.c.label,
            func.count("*").label("distinct_value"),
            func.round(
                func.count("*")
                * 100
                / func.sum(subquery.c.frequency),
                4,
            ).label("percentage_distinct_value"),
            cast(func.sum(subquery.c.frequency), INTEGER).label(
                "total"
            ),
        )
        .filter(
            subquery.c.deleted_at == None,
            subquery.c.text != None,
        )
        .group_by(text("label"), text("deleted_at"))
        .order_by(text("label"))
        .all()
    )

    title = "Total vs Distinct Values by Label Across Completions"
    if not len(label_variability_distinct):
        no_data_found["layout"]["title"] = title
        return no_data_found

    label_variability_distinct = pd.DataFrame(label_variability_distinct)

    label_variability_distinct.columns = [
        "label",
        "distinct_value",
        "percentage_distinct_value",
        "total",
    ]
    context["data"] = [
        {
            "x": label_variability_distinct["label"].tolist(),
            "y": label_variability_distinct["distinct_value"].tolist(),
            "name": "Distinct Value",
            "type": "bar",
            "hovertemplate": "Count: %{y}<br>Percentage: %{text:.2f}%",
            "text": label_variability_distinct["percentage_distinct_value"]
            .astype("str")
            .tolist(),
        },
        {
            "x": label_variability_distinct["label"].tolist(),
            "y": label_variability_distinct["total"].tolist(),
            "name": "Total",
            "type": "bar",
        },
    ]

    context["layout"] = {
        "margin": dict(b=250),
        "height": 600,
        "title": title,
        "xaxis": {"title": "Label", "type": "category"},
        "yaxis": {"title": "Number of total and distinct labels"},
        "barmode": "group",
    }
    return context


# Length of extractions
def length_of_extractions_by_tokens(project_id: int, **kwargs):
    context = {}
    subquery = (
        Completions.query.with_entities(
            func.jsonb_array_elements(
                func.jsonb_array_elements(
                    func.jsonb_array_elements(cast(Completions.completions, JSONB)).op(
                        "->"
                    )("result")
                )
                .op("->")("value")
                .op("->")(
                    func.jsonb_array_elements(
                        func.jsonb_array_elements(
                            cast(Completions.completions, JSONB)
                        ).op("->")("result")
                    ).op("->>")("type")
                )
            ).label("label"),
            func.jsonb_array_elements(
                func.jsonb_array_elements(cast(Completions.completions, JSONB)).op(
                    "->"
                )("result")
            )
            .op("->")("value")
            .op("->>")("text")
            .label("text"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("deleted_at")
            .label("deleted_at"),
        )
        .filter(Completions.project_id == project_id)
        .group_by(text("label"), text("text"), text("deleted_at"))
        .subquery()
    )
    label_variability = (
        db.session.query(subquery)
        .with_entities(
            subquery.c.label,
            subquery.c.text,
        )
        .filter(
            subquery.c.deleted_at == None,
            subquery.c.text != None,
        )
        .group_by(text("label"), text("deleted_at"), text("text"))
        .all()
    )

    token_by_label = {}
    label_count = {}
    for label, tokens in label_variability:
        label_count[label] = label_count.get(label, 0) + 1
        if label in token_by_label:
            token_by_label[label] += len(tokens.split())
        else:
            token_by_label[label] = len(tokens.split())

    length_of_extractions_by_tokens = {
        key: token_by_label[key] / label_count[key] for key in token_by_label.keys()
    }
    title = "Average Number of Tokens by Label"
    if not len(length_of_extractions_by_tokens):
        no_data_found["layout"]["title"] = title
        return no_data_found
    min_label = min(
        length_of_extractions_by_tokens,
        key=lambda x: length_of_extractions_by_tokens[x],
    )
    max_label = max(
        length_of_extractions_by_tokens,
        key=lambda x: length_of_extractions_by_tokens[x],
    )

    context["data"] = [
        {
            "x": list(length_of_extractions_by_tokens.keys()),
            "y": list(length_of_extractions_by_tokens.values()),
            "type": "bar",
            "name": "Average",
            "hovertemplate": "%{y:.2f}",
        },
        {
            "x": [min_label],
            "y": [length_of_extractions_by_tokens[min_label]],
            "mode": "markers",
            "type": "scatter",
            "name": "Minimum",
            "hovertemplate": "%{y:.2f}",
            "marker": {"size": 12},
        },
        {
            "x": [max_label],
            "y": [length_of_extractions_by_tokens[max_label]],
            "mode": "markers",
            "type": "scatter",
            "name": "Maximum",
            "hovertemplate": "%{y:.2f}",
            "marker": {"size": 12},
        },
    ]

    context["layout"] = {
        "margin": dict(b=250),
        "height": 600,
        "title": title,
        "xaxis": {"title": "Label", "type": "category"},
        "yaxis": {"title": "Average number of tokens"},
    }
    return context


# Numeric Values
def numeric_value_in_label(project_id: int, **kwargs):
    context = {}
    project = (
        UserProjects.query.filter_by(project_id=project_id)
        .options(load_only("label_config"))
        .first()
    )

    ner_lables = get_ner_label_config(project.label_config)
    labels = ner_lables.get("labels", [])
    is_num_subquery = (
        Completions.query.with_entities(
            func.jsonb_array_elements(
                func.jsonb_array_elements(
                    func.jsonb_array_elements(cast(Completions.completions, JSONB)).op(
                        "->"
                    )("result")
                )
                .op("->")("value")
                .op("->")(
                    func.jsonb_array_elements(
                        func.jsonb_array_elements(
                            cast(Completions.completions, JSONB)
                        ).op("->")("result")
                    ).op("->>")("type")
                )
            ).label("label"),
            cast(
                (
                    func.jsonb_array_elements(
                        func.jsonb_array_elements(
                            cast(Completions.completions, JSONB)
                        ).op("->")("result")
                    )
                    .op("->")("value")
                    .op("->>")("text")
                    .op("~")("[0-9]+")
                ),
                INTEGER,
            ).label("is_num"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("deleted_at")
            .label("deleted_at"),
        )
        .filter(Completions.project_id == project_id)
        .subquery()
    )

    numeric_value_in_label = (
        db.session.query(is_num_subquery)
        .with_entities(
            is_num_subquery.c.label,
            func.sum(is_num_subquery.c.is_num).label("contain_num"),
            (
                cast(func.sum(is_num_subquery.c.is_num),
                     FLOAT) * 100 / func.count()
            ).label("contain_num_per"),
            func.count().label("total"),
        )
        .filter(is_num_subquery.c.deleted_at == None)
        .group_by(text("label"), text("deleted_at"))
        .order_by(text("label"))
        .all()
    )
    numeric_value_in_label = list(
        filter(lambda label: label[0] in labels, numeric_value_in_label)
    )
    numeric_value_in_label = list(
        filter(lambda x: x[1] > 0, numeric_value_in_label))
    title = "Numeric Values Across Labels"
    if not len(numeric_value_in_label):
        no_data_found["layout"]["title"] = title
        return no_data_found

    numeric_value_in_label = pd.DataFrame(numeric_value_in_label)
    numeric_value_in_label.columns = [
        "label",
        "contain_num",
        "contain_num_per",
        "total",
    ]

    context["data"] = [
        {
            "x": numeric_value_in_label["label"].tolist(),
            "y": numeric_value_in_label["contain_num"].tolist(),
            "name": "Total number of label occurrences <br>that include numeric values",
            "type": "bar",
            "hovertemplate": "Count: %{y}<br>Percentage: %{text:.2f}%",
            "text": numeric_value_in_label["contain_num_per"].astype("str").tolist(),
        },
        {
            "x": numeric_value_in_label["label"].tolist(),
            "y": numeric_value_in_label["total"].tolist(),
            "name": "Total",
            "type": "bar",
        },
    ]

    context["layout"] = {
        "margin": dict(b=250),
        "height": 600,
        "title": title,
        "xaxis": {"title": "Label", "type": "category"},
        "yaxis": {"title": "Total number of label occurrences"},
        "barmode": "group",
    }
    return context


# Confusion with other entities​
def confusion_with_other_entities(project_id: int):
    context = {}
    completions_json = (
        Completions.query.with_entities(
            func.jsonb_array_elements(cast(Completions.completions, JSONB)).label(
                "completion_json"
            )
        )
        .filter(Completions.project_id == project_id)
        .subquery()
    )

    start_end_text_subquery = (
        db.session.query(completions_json)
        .with_entities(
            completions_json.c.completion_json.op("->>")("id").label("c_id"),
            func.jsonb_array_elements(
                func.jsonb_array_elements(
                    completions_json.c.completion_json.op("->")("result")
                )
                .op("->")("value")
                .op("->")(
                    func.jsonb_array_elements(
                        completions_json.c.completion_json.op("->")("result")
                    ).op("->>")("type")
                )
            ).label("label"),
            func.jsonb_array_elements(
                completions_json.c.completion_json.op("->")("result")
            )
            .op("->")("value")
            .op("->>")("start")
            .label("start"),
            func.jsonb_array_elements(
                completions_json.c.completion_json.op("->")("result")
            )
            .op("->")("value")
            .op("->>")("end")
            .label("end"),
            func.jsonb_array_elements(
                completions_json.c.completion_json.op("->")("result")
            )
            .op("->>")("id")
            .label("text_id"),
        )
        .subquery()
    )

    t1 = start_end_text_subquery.alias("t1")
    t2 = start_end_text_subquery.alias("t2")
    conflict = func.sum(
        case(
            [
                (
                    or_(
                        cast(t1.c.start, INTEGER).between(
                            cast(t2.c.start, INTEGER), cast(t2.c.end, INTEGER)
                        ),
                        cast(t1.c.end, INTEGER).between(
                            cast(t2.c.start, INTEGER), cast(t2.c.end, INTEGER)
                        ),
                        cast(t2.c.start, INTEGER).between(
                            cast(t1.c.start, INTEGER), cast(t1.c.end, INTEGER)
                        ),
                        cast(t2.c.end, INTEGER).between(
                            cast(t1.c.start, INTEGER), cast(t1.c.end, INTEGER)
                        ),
                    ),
                    1,
                )
            ],
            else_=0,
        )
    )
    confusion_with_other_entities = (
        db.session.query(t1, t2)
        .with_entities(
            t1.c.label, t2.c.label.label("label2"), conflict.label("conflict")
        )
        .filter(
            t1.c.c_id == t2.c.c_id,
            t1.c.label != t2.c.label,
            t1.c.text_id != t2.c.text_id,
            t1.c.label is not None,
            t2.c.label is not None,
        )
        .group_by(t1.c.label, t2.c.label)
        .having(conflict > 0)
        .order_by(t1.c.label, t2.c.label)
        .all()
    )

    title = "Token overlap between labels​"
    if not len(confusion_with_other_entities):
        no_data_found["layout"]["title"] = title
        return no_data_found

    confusion_with_other_entities = pd.DataFrame(confusion_with_other_entities)
    table_data = (
        confusion_with_other_entities.pivot_table(
            index="label", columns="label2", fill_value="-"
        )
        .reset_index()
        .T.reset_index()
        .T
    )
    table_data[0]["label2"] = "<b>Label Name</b>"
    header = list(table_data.loc["label2"])
    table_data = table_data.drop(["level_0"]).drop(columns=[0])
    set_width = 800

    for i in range(2, len(header)):
        set_width = set_width + 250

    fill_color = []
    for i in range(len(header)):
        fill_color.append(
            [
                "#2077b4" if i == 0 else (
                    "#A9A9A9" if (i == j + 1) else "white")
                for j in range(len(header) - 1)
            ]
        )

    context["data"] = [
        {
            "type": "table",
            "header": {
                "values": header,
                "align": ["left", "center"],
                "line": {"width": 1, "color": "black"},
                "fill": {"color": "#2077b4"},
                "font": {"family": "Arial", "size": 14, "color": "white"},
            },
            "cells": {
                "values": table_data.values.tolist(),
                "align": ["left", "center"],
                "line": {"color": "black", "width": 1},
                "fill": {"color": fill_color},
                "font": {"family": "Arial", "size": 14, "color": ["white", "#506784"]},
                "height": 30,
                "overflowY": "scroll",
            },
        }
    ]
    context["layout"] = {"title": title, "width": set_width}
    return context


# Completion tab
def completion_summary(project_id: int, **kwargs):
    context = {}

    context["total_completions"] = {
        "data": [
            {
                "type": "indicator",
                "mode": "number",
                "title": {"text": "Total completions"},
                "value": 0,
                "domain": {"x": [0, 1], "y": [0, 1]},
            }
        ],
        "layout": {"height": 200, "margin": {"t": 0, "b": 0, "l": 0, "r": 0}},
    }

    context["total_completions_in_last_30_days"] = {
        "data": [
            {
                "type": "indicator",
                "mode": "number",
                "title": {"text": "Total completions in last 30 days"},
                "value": 0,
                "domain": {"x": [0, 1], "y": [0, 1]},
            }
        ],
        "layout": {"height": 200, "margin": {"t": 0, "b": 0, "l": 0, "r": 0}},
    }

    total_completions_sub = (
        Completions.query.with_entities(
            func.count(func.json_array_length(
                Completions.completions)).label("total"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("deleted_at")
            .label("deleted_at"),
        )
        .filter(Completions.project_id == project_id)
        .group_by(text("deleted_at"))
        .subquery()
    )

    total_completions = (
        db.session.query(total_completions_sub)
        .with_entities(total_completions_sub.c.total)
        .filter(total_completions_sub.c.deleted_at == None)
        .first()
        or 0
    )
    total_completions = (
        total_completions if type(
            total_completions) == int else total_completions[0]
    )

    if not total_completions:
        return context

    context["total_completions"]["data"][0]["value"] = total_completions
    total_completions_in_last_30_days_sub = (
        Completions.query.with_entities(
            func.count(func.json_array_length(
                Completions.completions)).label("count"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("deleted_at")
            .label("deleted_at"),
        )
        .filter(
            cast(Completions.created_at, DATE).between(
                cast(func.now() + func.cast(concat(-30, " DAY"), INTERVAL), DATE),
                cast(func.now() + func.cast(concat(0, " DAY"), INTERVAL), DATE),
            ),
            Completions.project_id == project_id,
        )
        .group_by(text("deleted_at"))
        .subquery()
    )
    total_completions_in_last_30_days = (
        db.session.query(total_completions_in_last_30_days_sub)
        .with_entities(total_completions_in_last_30_days_sub.c.count)
        .filter(total_completions_in_last_30_days_sub.c.deleted_at == None)
        .first()
        or 0
    )
    context["total_completions_in_last_30_days"]["data"][0]["value"] = (
        total_completions_in_last_30_days
        if type(total_completions_in_last_30_days) == int
        else total_completions_in_last_30_days[0]
    )
    return context


def completions_per_annotator(project_id: int, **kwargs):
    context = {}
    subquery = (
        Completions.query.with_entities(
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("created_username")
            .label("created_username"),
            func.count().label("count"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("deleted_at")
            .label("deleted_at"),
        )
        .filter(Completions.project_id == project_id)
        .group_by(text("created_username"), text("deleted_at"))
        .subquery()
    )
    completions_per_annotator = (
        db.session.query(subquery)
        .with_entities(
            subquery.c.created_username,
            subquery.c.count,
        )
        .filter(subquery.c.deleted_at == None)
        .all()
    )

    title = "Total Number of Completions Per Annotator"
    if not len(completions_per_annotator):
        no_data_found["layout"]["title"] = title
        return no_data_found
    completions_per_annotator = pd.DataFrame(completions_per_annotator)
    completions_per_annotator.columns = ["created_username", "count"]

    context["data"] = [
        {
            "x": completions_per_annotator["created_username"].tolist(),
            "y": completions_per_annotator["count"].astype("str").tolist(),
            "name": "Completions",
            "type": "bar",
        }
    ]

    context["layout"] = {
        "title": title,
        "xaxis": {
            "title": "Annotator",
            "tickangle": 30,
        },
        "yaxis": {"title": "Number of Completions"},
    }
    return context


# Completions By Annotator
def completions_by_annotator_over_time(project_id: int, **kwargs):
    context = {}
    subquery = (
        Completions.query.with_entities(
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->>")("created_username")
            .label("created_username"),
            cast(
                func.jsonb_array_elements(cast(Completions.completions, JSONB)).op(
                    "->>"
                )("created_ago"),
                DATE,
            ).label("created_ago"),
            func.count().label("frequency"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("deleted_at")
            .label("deleted_at"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->>")("honeypot")
            .label("honeypot"),
        )
        .filter(Completions.project_id == project_id)
        .group_by(
            text("created_username"),
            text("created_ago"),
            text("deleted_at"),
            text("honeypot"),
        )
        .order_by(text("created_username"), text("created_ago"))
        .subquery()
    )

    completions_by_annotator = (
        db.session.query(subquery)
        .with_entities(
            subquery.c.created_username,
            subquery.c.created_ago,
            subquery.c.frequency,
        )
        .filter(
            subquery.c.honeypot == "true",
            subquery.c.deleted_at == None,
        )
        .all()
    )

    title = "Submitted Completions Over Time"
    if not len(completions_by_annotator):
        no_data_found["layout"]["title"] = title
        return no_data_found

    completions_by_annotator = pd.DataFrame(completions_by_annotator)
    completions_by_annotator.columns = [
        "created_username", "created_ago", "frequency"]

    data_for_csv = completions_by_annotator.sort_values(
        "created_ago", key=pd.to_datetime
    )
    generate_csv(
        project_id,
        "completions_by_annotator_over_time",
        data_for_csv
    )

    context["data"] = []
    for created_username, group in completions_by_annotator.groupby(
        completions_by_annotator.created_username
    ):
        context["data"].append(
            {
                "x": group["created_ago"].astype("str").tolist(),
                "y": group["frequency"].astype("str").tolist(),
                "name": created_username,
                "type": "scatter",
            }
        )

    context["layout"] = {
        "title": title,
        "xaxis": {
            "title": "Date",
            "type": "date",
            "tickformat": "%b %d",
        },
        "yaxis": {"title": "Total Number of Completions"},
    }
    return context


# Time charts for completions
def new_completions_over_time(project_id: int, **kwargs):
    context = {}
    subquery = (
        Completions.query.with_entities(
            cast(
                cast(
                    func.date_trunc(
                        "day",
                        cast(
                            func.jsonb_array_elements(
                                cast(Completions.completions, JSONB)
                            ).op("->>")("created_ago"),
                            DATE,
                        ),
                    ),
                    DATE,
                ),
                VARCHAR,
            ).label("created_at_date"),
            func.count().label("count"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("deleted_at")
            .label("deleted_at"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->>")("honeypot")
            .label("honeypot"),
        )
        .filter(Completions.project_id == project_id)
        .group_by(text("created_at_date"), text("deleted_at"), text("honeypot"))
        .order_by(text("created_at_date"))
        .subquery()
    )

    new_completions_over_time = (
        db.session.query(subquery)
        .with_entities(
            subquery.c.created_at_date,
            subquery.c.count,
        )
        .filter(
            subquery.c.honeypot == "true",
            subquery.c.deleted_at == None,
        )
        .all()
    )
    title = "Submitted completions over time"
    if not len(new_completions_over_time):
        no_data_found["layout"]["title"] = title
        return no_data_found

    new_completions_over_time = pd.DataFrame(new_completions_over_time)
    new_completions_over_time.columns = ["created_at_date", "count"]
    context["data"] = [
        {
            "x": new_completions_over_time["created_at_date"].tolist(),
            "y": new_completions_over_time["count"].tolist(),
            "line": {"shape": "spline"},
            "type": "scatter",
        }
    ]

    context["layout"] = {
        "title": title,
        "xaxis": {
            "title": "Date",
            "type": "date",
            "tickformat": "%b %d",
        },
        "yaxis": {"title": "Total Number of Completions"},
    }
    return context


def average_time_per_submitted_completions(project_id: int, **kwargs):
    context = {}
    lead_time_by_ann = {}
    time_period = kwargs.get("time_period")
    if not time_period:
        time_period = 1
    subquery = (
        Completions.query.with_entities(
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("created_username")
            .label("created_username"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("deleted_at")
            .label("deleted_at"),
            func.jsonb_array_elements(cast(Completions.completions, JSONB))
            .op("->")("lead_time")
            .label("lead_time"),
            Completions.completion_id.label("task_id"),
        )
        .filter(Completions.project_id == project_id)
        .group_by(
            text("created_username"),
            text("deleted_at"),
            text("lead_time"),
            text("task_id"),
        )
        .subquery()
    )
    completions_per_annotator = (
        db.session.query(subquery)
        .with_entities(
            subquery.c.created_username,
            subquery.c.lead_time,
            subquery.c.task_id,
        )
        .filter(
            subquery.c.deleted_at == None,
        )
        .all()
    )
    title = "Average Time the Annotators Spent on One Task"
    if not len(completions_per_annotator):
        no_data_found["layout"]["title"] = title
        return no_data_found
    time_period = int(time_period)
    annotator_dict = defaultdict(list)
    annotator_task_dict = defaultdict(set)
    for annotator_data in completions_per_annotator:
        if annotator_data[1]:
            annotator_dict[annotator_data[0]].append(annotator_data[1])
        annotator_task_dict[annotator_data[0]].add(annotator_data[2])

    data_list = []
    if time_period:
        for k, v in annotator_dict.items():
            item = (k, (sum(v) / len(annotator_task_dict[k])) / time_period)
            data_list.append(item)
    df = pd.DataFrame(data_list, columns=["created_username", "lead_time"])
    df["lead_time"] = df["lead_time"].round(decimals=2)
    context["data"] = [
        {
            "x": df["created_username"].tolist(),
            "y": df["lead_time"].tolist(),
            "type": "bar",
        }
    ]
    context["layout"] = {
        "title": title,
        "xaxis": {
            "title": "Annotator",
            "tickangle": 30,
        },
        "yaxis": {"title": "Average time spent"},
    }
    return context


def chunk_extracted_by_label(project_id: int, **kwargs):
    context = {"data": []}
    data_for_csv = []
    annotators = []
    if kwargs.get("annotators"):
        annotators = json.loads(kwargs["annotators"])

    is_visual_ner = bool(kwargs.get("is_visual_ner", False))
    extracted_chunks = Completions.get_completion_for_CEBA(
        project_id=project_id, is_visual_ner=is_visual_ner
    )

    annotators_list = list(
        filter(lambda data: data[0] in annotators, extracted_chunks)
    )

    ann_dict = {}
    for data in annotators_list:
        ann_dict[data.label] = {}

    for data in annotators_list:
        ann_dict[data.label][data.chunk] = {
            "Label": data.label,
            "Chunks": data.chunk,
            data.username: 0,
        }

    for data in annotators_list:
        if (
            data.username in annotators
            and data.username not in ann_dict[data.label][data.chunk]
        ):
            ann_dict[data.label][data.chunk][data.username] = 0
        if (
            data.chunk in ann_dict[data.label]
            and data.username in ann_dict[data.label][data.chunk]
        ):
            ann_dict[data.label][data.chunk][data.username] += 1

    for selected_label, filtered_label in ann_dict.items():
        if filtered_label is None:
            no_data = deepcopy(no_data_found)
            no_data.update({"selected_label": selected_label})
            context["data"].append(no_data)
            continue

        chunks_df = pd.DataFrame(filtered_label, dtype=float).T
        chunks_df = chunks_df.fillna(0)
        data_for_csv.append(chunks_df)

        chunks_df = chunks_df.head(20)
        chunks_df = chunks_df.iloc[:, 1:]
        completions_annotator = chunks_df.columns
        columns = [list(chunks_df[user]) for user in completions_annotator]
        columnwidth = [30]
        columnwidth.extend(15 for user in completions_annotator)

        context["data"].append(
            {
                "type": "table",
                "columnwidth": columnwidth,
                "header": {
                    "values": list(chunks_df.columns),
                    "align": ["left", "center"],
                    "line": {"width": 1, "color": "#13476b"},
                    "fill": {"color": "#3663e4"},
                    "font": {"size": 16, "color": "white"},
                },
                "cells": {
                    "values": columns,
                    "align": ["left", "center"],
                    "line": {"color": "#3663e4", "width": 1},
                    "fill": {"color": "#ccdbf1"},
                    "font": {"size": 14},
                    "height": 30,
                    "overflowY": "scroll",
                },
                "selected_label": selected_label,
            }
        )
    if data_for_csv:
        data_for_csv = pd.concat(data_for_csv)
        generate_csv(project_id, "chunk_extracted_by_label", data_for_csv)

    return context



def chunk_extracted_by_annotator(project_id: int, **kwargs):
    context = {"data": []}
    data_for_csv = []
    annotators = []
    if kwargs.get("annotators"):
        annotators = json.loads(kwargs["annotators"])
    is_visual_ner = bool(kwargs.get("is_visual_ner", False))
    extracted_chunks = Completions.get_completion_for_CEBA(
        project_id=project_id,
        is_visual_ner=is_visual_ner
    )

    user_chunk_map = defaultdict(list)
    for chunks_data in extracted_chunks:
        user_chunk_map[chunks_data[0]].append(tuple(chunks_data))

    for annotator in annotators:
        if annotator not in user_chunk_map:
            no_data = deepcopy(no_data_found)
            no_data.update({
                "selected_annotator": annotator
            })
            context["data"].append(no_data)

    annotators_chunk_data = {}
    for selected_annotator, all_extracted_chunks in user_chunk_map.items():
        annotators_chunk_data.update({
            selected_annotator: [
                k + (v,) for k, v in Counter(all_extracted_chunks).items()
            ]
        })

    for selected_annotator, chunk_data in annotators_chunk_data.items():
        chunk_data = sorted(chunk_data, key=lambda x: (-x[3], x[2]))
        data_for_csv.extend(chunk_data)
        chunks_df = pd.DataFrame(
            chunk_data[:20],
            columns=["Annotator", "Chunks", "Label", "Frequency"]
        )

        context["data"].append(
            {
                "type": "table",
                "columnwidth": [10, 10, 5],
                "header": {
                    "values": ["Chunks", "Label", "Frequency"],
                    "align": ["left", "center"],
                    "line": {"width": 1, "color": "#13476b"},
                    "fill": {"color": "#3663e4"},
                    "font": {"size": 16, "color": "white"},
                },
                "cells": {
                    "values": [
                        list(chunks_df["Chunks"]),
                        list(chunks_df["Label"]),
                        list(chunks_df["Frequency"]),
                    ],
                    "align": ["left", "center"],
                    "line": {"color": "#3663e4", "width": 1},
                    "fill": {"color": "#ccdbf1"},
                    "font": {"size": 14},
                    "height": 30,
                    "overflowY": "scroll",
                },
                "selected_annotator": selected_annotator
            }
        )
    context["annotators"] = annotators
    if data_for_csv:
        data_for_csv = pd.DataFrame(
            data_for_csv,
            columns=["Annotator", "Chunks", "Label", "Frequency"]
        )
        generate_csv(
            project_id,
            "chunk_extracted_by_annotator",
            data_for_csv
        )

    return context


def prepare_chunk_context(project_id, all_extracted_chunks):
    extracted_chunks = []
    tasks_data = dict()
    for chunks_data in all_extracted_chunks:
        prefix = suffix = "..."
        chunk_list_data = list(chunks_data)
        if chunk_list_data[0] is None:
            continue
        if tasks_data.get(chunks_data[2]):
            task_data = tasks_data[chunks_data[2]]
        else:
            task_data = Tasks.get_task(
                project_id, chunks_data[2]
            ).data.get("text")
            tasks_data.update({chunks_data[2]: task_data})
        start_index = int(chunk_list_data[3]) - 20
        if start_index < 0:
            prefix = ""
            start_index = 0
        end_index = int(chunk_list_data[4]) + 20
        if end_index > len(task_data):
            suffix = ""
        chunk_list_data.append(
            f"{prefix}{task_data[start_index:end_index]}{suffix}"
        )
        extracted_chunks.append(chunk_list_data)
    return extracted_chunks


def all_extracted_chunks(project_id: int, **kwargs):
    is_visual_ner = bool(kwargs.get("is_visual_ner", False))
    columns = []
    values = []
    if is_visual_ner:
        values = ["Task Id", "Chunks", "Label"]
        columns = ["Label", "Chunks", "Task Id", "X", "Y", "Width", "Height"]
    else:
        values = ["Task Id", "Chunks", "Label", "Context"]
        columns = ["Label", "Chunks", "Task Id", "start", "end", "Context"]

    context = {"data": []}
    data_for_csv = []
    annotators = []
    if kwargs.get("annotators"):
        annotators = json.loads(kwargs["annotators"])


    get_method = Completions.get_completion_result_by_annotator_vner if is_visual_ner else Completions.get_completion_result_by_annotator

    all_extracted_chunks = get_method(
        project_id=project_id
    )

    user_chunk_map = defaultdict(list)
    for chunks_data in all_extracted_chunks:
        user_chunk_map[chunks_data.username].append(chunks_data[:-1])
    for annotator in annotators:
        if annotator not in user_chunk_map:
            no_data = deepcopy(no_data_found)
            no_data.update({
                "selected_annotator": annotator
            })
            context["data"].append(no_data)
    for selected_annotator, all_extracted_chunks in user_chunk_map.items():
        if not is_visual_ner:
            all_extracted_chunks = prepare_chunk_context(project_id, all_extracted_chunks)
        all_extracted_chunks.sort(key=lambda extracted_chunks: extracted_chunks[2])

        data_for_csv.extend(all_extracted_chunks)
        chunks_df = pd.DataFrame(
            all_extracted_chunks[:20],
            dtype=int,
            columns=columns,
        )

        context["data"].append(
            {
                "type": "table",
                "columnwidth": [30, 100, 60, 150],
                "header": {
                    "values": values,
                    "align": ["left", "center"],
                    "line": {"width": 1, "color": "#13476b"},
                    "fill": {"color": "#3663e4"},
                    "font": {"size": 16, "color": "white"},
                    "overflowX": "scroll",
                },
                "cells": {
                    "values": [list(chunks_df[v]) for v in values],
                    "align": ["left", "center"],
                    "line": {"color": "#3663e4", "width": 1},
                    "fill": {"color": "#ccdbf1"},
                    "font": {"size": 14},
                    "height": 30,
                    "overflowY": "scroll",
                },
                "selected_annotator": selected_annotator
            }
        )
    if data_for_csv:
        data_for_csv = pd.DataFrame(
            data_for_csv,
            dtype=int,
            columns=columns,
        )
        generate_csv(
            project_id,
            "all_extracted_chunks",
            data_for_csv
        )

    context["layout"] = {}
    context["annotators"] = annotators
    return context


def get_all_common_task_of_annotator_pair(
    project_id: int,
    selected_annotators: list,
    task_ids: list,
    is_visual_ner: bool = False,
    is_assertion = None
):
    common_task_data_of_annotator_pair = {}
    for user in selected_annotators:
        common_task_data_of_annotator_pair[user] = []
        for id in task_ids:

            get_method = (
                Completions.get_completion_result_by_annotator_vner
                if is_visual_ner
                else Completions.get_completion_result_by_annotator
            )

            common_task_data_of_annotator_pair[user].append(
                set(
                    get_method(
                        project_id=project_id, completion_id=id, username=user, is_assertion=is_assertion
                    )
                )
            )
    token = {}
    difference_count = 0
    agreement_list = []
    annotator = list(common_task_data_of_annotator_pair.keys())
    for i in range(len(common_task_data_of_annotator_pair[annotator[0]])):
        for annotator_data in (
            common_task_data_of_annotator_pair[annotator[0]][i]
            & common_task_data_of_annotator_pair[annotator[1]][i]
        ):
            if annotator_data.label not in token:
                token[annotator_data.label] = {}

            if "Agreement" not in token[annotator_data.label]:
                token[annotator_data.label]["Agreement"] = 1
            else:
                token[annotator_data.label]["Agreement"] += 1

            item = (
                annotator_data.chunk,
                annotator_data.label,
                annotator_data.label,
                annotator_data.taskid,
                "TRUE",
            )
            agreement_list.append(item)
    f_annotator_extra = []
    s_annotator_extra = []
    for i in range(len(common_task_data_of_annotator_pair[annotator[0]])):
        for annotator_data in (
            common_task_data_of_annotator_pair[annotator[0]][i].union(
                common_task_data_of_annotator_pair[annotator[1]][i]
            )
        ) - common_task_data_of_annotator_pair[annotator[1]][i]:
            f_annotator_extra.append(annotator_data)
    for i in range(len(common_task_data_of_annotator_pair[annotator[0]])):
        for annotator_data in (
            common_task_data_of_annotator_pair[annotator[0]][i].union(
                common_task_data_of_annotator_pair[annotator[1]][i]
            )
        ) - common_task_data_of_annotator_pair[annotator[0]][i]:
            s_annotator_extra.append(annotator_data)
    disagreement_list = []
    for f_ann in f_annotator_extra:
        for s_ann in s_annotator_extra:
            if f_ann.label != s_ann.label and f_ann[1:] == s_ann[1:]:
                item = (f_ann.chunk, f_ann.label, s_ann.label, f_ann.taskid, "FALSE")
                disagreement_list.append(item)
                if s_ann.label not in token:
                    token[s_ann.label] = {}
                if "Disagreement" not in token[s_ann.label]:
                    difference_count += 1
                    token[s_ann.label]["Disagreement"] = 1
                else:
                    difference_count += 1
                    token[s_ann.label]["Disagreement"] += 1
                if f_ann.label not in token:
                    token[f_ann.label] = {}
                if "Disagreement" not in token[f_ann.label]:
                    difference_count += 1
                    token[f_ann.label]["Disagreement"] = 1
                else:
                    difference_count += 1
                    token[f_ann.label]["Disagreement"] += 1
    f_ann_chunk_data = []
    s_ann_chunk_data = []
    for f_ann in f_annotator_extra:
        item = (f_ann.chunk, f_ann.taskid)
        f_ann_chunk_data.append(item)
    for s_ann in s_annotator_extra:
        item = (s_ann.chunk, s_ann.taskid)
        s_ann_chunk_data.append(item)
    not_found_chunk = []
    not_found_chunk.append(
        set(f_ann_chunk_data).union(set(s_ann_chunk_data))
        - set(s_ann_chunk_data)
    )
    f_annotator_chunk = []
    s_annotator_chunk = []
    for f_ann in f_annotator_extra:
        for data in not_found_chunk[0]:
            if set(data).issubset(f_ann):
                item = (f_ann.chunk, f_ann.label, "-", f_ann.taskid, "FALSE")
                f_annotator_chunk.append(item)
                if f_ann.label not in token:
                    token[f_ann.label] = {}
                if "Disagreement" not in token[f_ann.label]:
                    difference_count += 1
                    token[f_ann.label]["Disagreement"] = 1
                else:
                    difference_count += 1
                    token[f_ann.label]["Disagreement"] += 1
    not_found_chunk = []
    not_found_chunk.append(
        set(f_ann_chunk_data).union(set(s_ann_chunk_data))
        - set(f_ann_chunk_data)
    )
    for s_ann in s_annotator_extra:
        for data in not_found_chunk[0]:
            if set(data).issubset(s_ann):
                item = (s_ann.chunk, "-", s_ann.label, s_ann.taskid, "FALSE")
                s_annotator_chunk.append(item)
                if s_ann.label not in token:
                    token[s_ann.label] = {}
                if "Disagreement" not in token[s_ann.label]:
                    difference_count += 1
                    token[s_ann.label]["Disagreement"] = 1
                else:
                    difference_count += 1
                    token[s_ann.label]["Disagreement"] += 1
    interannotator_agreement = []
    interannotator_agreement = (
        disagreement_list
        + agreement_list
        + f_annotator_chunk
        + s_annotator_chunk
    )
    interannotator_agreement.sort(key=lambda x: x[3])
    return interannotator_agreement, annotator, difference_count, token


def IAA_between_all_common_tasks(project_id: int, is_assertion: bool, **kwargs):
    context = {"data": []}
    annotators = []
    data_for_csv = []
    is_visual_ner = bool(kwargs.get("is_visual_ner", False))
    if kwargs.get("annotators"):
        annotators = json.loads(kwargs["annotators"])
    title = f"Annotators Comparison (by Chunks)"
    if len(annotators) < 2:
        no_data_found["layout"]["title"] = title
        return no_data_found
    selected_annotators_group = [
        i for i in itertools.combinations(annotators, 2)
    ]
    for selected_annotators in selected_annotators_group:
        task_ids = get_common_tasks(project_id, selected_annotators)

        if not task_ids:
            no_data = deepcopy(no_data_found)
            no_data.update({
                "selected_annotators": selected_annotators
            })
            context["data"].append(no_data)
            continue

        (
            iaa,
            annotator,
            difference_count,
            token
        ) = get_all_common_task_of_annotator_pair(
            project_id, selected_annotators, task_ids, is_visual_ner, is_assertion
        )

        if not iaa:
            no_data_found["layout"]["title"] = title
            context.update(no_data_found)
            continue

        iaa.sort(key=lambda x: x[3])
        chunks_df = pd.DataFrame(
            iaa[:20],
            columns=[
                "Chunks",
                annotator[0],
                annotator[1],
                "Task Id",
                "Agreement"
            ],
        )
        for each_data in iaa:
            list_data = list(each_data)
            list_data.insert(1, annotator[0])
            list_data.insert(3, annotator[1])
            data_for_csv.append(list_data)
        context["data"].append(
            {
                "type": "table",
                "columnwidth": [50, 100, 100, 150],
                "header": {
                    "values": [
                        "Task Id",
                        "Chunks",
                        annotator[0],
                        annotator[1],
                        "Agreement",
                    ],
                    "align": ["left", "center"],
                    "line": {"width": 1, "color": "#13476b"},
                    "fill": {"color": "#3663e4"},
                    "font": {"size": 16, "color": "white"},
                    "overflowX": "scroll",
                },
                "cells": {
                    "values": [
                        list(chunks_df["Task Id"]),
                        list(chunks_df["Chunks"]),
                        list(chunks_df[annotator[0]]),
                        list(chunks_df[annotator[1]]),
                        list(chunks_df["Agreement"]),
                    ],
                    "align": ["left", "center"],
                    "line": {"color": "#3663e4", "width": 1},
                    "fill": {
                        "color": [
                            "#ccdbf1",
                            "#ccdbf1",
                            "#ccdbf1",
                            "#ccdbf1",
                            [
                                "#f8d7da" if agreement == "FALSE" else "#d1e7dd"
                                for agreement in chunks_df["Agreement"]
                            ]
                        ]
                    },
                    "font": {"size": 14},
                    "height": 30,
                    "overflowY": "scroll",
                },
                "difference_count": difference_count,
                "task_count": len(task_ids),
                "selected_annotators": selected_annotators
            }
        )

    if data_for_csv:
        data_for_csv = pd.DataFrame(
            data_for_csv,
            columns=[
                "Chunks",
                "Annotator1",
                "Label from Annotator1",
                "Annotator2",
                "Label from Annotator2",
                "Task Id",
                "Agreement"
            ],
        )

        generate_csv(
            project_id,
            f"IAA_between_all_common_tasks{'_assertion' if is_assertion else ''}",
            data_for_csv
        )

    return context


def high_level_IAA_between_all_common_tasks(project_id: int, is_assertion: bool, **kwargs):
    context = {"data": [], "layout": {"height": 400}}
    annotators = []
    if kwargs.get("annotators"):
        annotators = json.loads(kwargs["annotators"])
    title = "High level IAA between all common tasks"
    logger.debug(
        f"Annotators for high_level_IAA_between_all_common_tasks: {annotators}"
    )
    if len(annotators) < 2:
        no_data_found["layout"]["title"] = title
        return no_data_found
    selected_annotators_group = [
        i for i in itertools.combinations(annotators, 2)
    ]
    for selected_annotators in selected_annotators_group:
        task_ids = get_common_tasks(project_id, selected_annotators)
        logger.debug(f"Common tasks for {selected_annotators}: {task_ids}")

        if not task_ids:
            no_data = deepcopy(no_data_found)
            no_data.update({
                "selected_annotators": selected_annotators
            })
            context["data"].append(no_data)
            continue

        (
            iaa,
            annotators,
            difference_count,
            token
        ) = get_all_common_task_of_annotator_pair(
            project_id, 
            selected_annotators, 
            task_ids, 
            bool(kwargs.get("is_visual_ner", False)),
            is_assertion
        )
        true = 0
        false = 0
        for common_task_data in iaa:
            if common_task_data[4] == "FALSE":
                false += 1
            else:
                true += 1
        total = true + false
        true = round(true / total, 2)
        false = round(false / total, 2)
        context["data"].append(
            {
                "values": [true, false],
                "labels": ["Agreement", "Disagreement"],
                "type": "pie",
                "pull": [0.1, 0],
                "marker": {"colors": ["#1F77B4", "#FF7F18"]},
                "sort": False,
                "difference_count": difference_count,
                "task_count": len(task_ids),
                "selected_annotators": selected_annotators
            }
        )

    return context


def IAA_between_and_on_all_common_task(project_id: str, is_assertion: bool, **kwargs):
    context = {"data": []}
    annotators = []
    if kwargs.get("annotators"):
        annotators = json.loads(kwargs["annotators"])
    title = "IAA between and on all common tasks"
    if len(annotators) < 2:
        no_data_found["layout"]["title"] = title
        return no_data_found
    selected_annotators_group = [
        i for i in itertools.combinations(annotators, 2)
    ]
    for selected_annotators in selected_annotators_group:
        task_ids = get_common_tasks(project_id, selected_annotators)
        if not task_ids:
            no_data = deepcopy(no_data_found)
            no_data.update({
                "selected_annotators": selected_annotators
            })
            context["data"].append(no_data)
            continue
        (
            _,
            annotator,
            difference_count,
            token,
        ) = get_all_common_task_of_annotator_pair(
            project_id, selected_annotators, task_ids,
            bool(kwargs.get("is_visual_ner", False)),
            is_assertion
        )
        agree = []
        disagree = []
        for k, v in token.items():
            if "Agreement" in v and "Disagreement" in v:
                agree.append(v.get("Agreement"))
                disagree.append(v.get("Disagreement"))
            if "Agreement" in v and "Disagreement" not in v:
                agree.append(v.get("Agreement"))
                disagree.append(0)
            if "Agreement" not in v and "Disagreement" in v:
                agree.append(0)
                disagree.append(v.get("Disagreement"))
        zipped_lists = zip(agree, disagree)
        total_chunk_count = [x + y for (x, y) in zipped_lists]
        total_agreement_of_chunk = zip(agree, total_chunk_count)
        agree_chunk = [(x / y) * 100 for (x, y) in total_agreement_of_chunk]
        total_disagreement_of_chunk = zip(disagree, total_chunk_count)
        disagree_chunk = [
            (x / y) * 100 for (x, y) in total_disagreement_of_chunk
        ]
        agree_chunk = [
            '%.2f' % elem for elem in agree_chunk
        ]
        disagree_chunk = [
            '%.2f' % elem for elem in disagree_chunk
        ]
        context["data"].append([
            {
                "x": list(token.keys()),
                "y": agree_chunk,
                "name": "Agreement",
                "type": "bar",
                "marker": {"color": "#1F77B4"},
                "selected_annotators": selected_annotators
            },
            {
                "x": list(token.keys()),
                "y": disagree_chunk,
                "name": "Disagreement",
                "type": "bar",
                "marker": {"color": "#FF7F18"},
                "selected_annotators": selected_annotators
            }
        ])

    context["layout"] = {
        "margin": dict(b=250),
        "height": 600,
        "tickangle": 30,
        "xaxis": {"title": "Label", "type": "category"},
        "barmode": "stack",
        "legend": {"traceorder": "normal"},
    }
    return context


def prediction_vs_ground_truth(project_id: str, **kwargs):
    context = {"data": []}
    prediction_names = ["ProjectNLP Pre-annotation"]
    annotators = []
    is_visual_ner = bool(kwargs.get("is_visual_ner", False))

    if kwargs.get("annotators"):
        annotators = json.loads(kwargs["annotators"])

    title = "Prediction vs Ground Truth"
    if not annotators:
        no_data_found["layout"]["title"] = title
        return no_data_found

    predictions = []
    completions = []
    data_for_csv = []

    if is_visual_ner:
        get_completions = Completions.get_completions_for_PVGT_vner
        get_predictions = Completions.get_predictions_for_PVGT_vner
    else:
        get_completions = Completions.get_completions_for_PVGT
        get_predictions = Completions.get_predictions_for_PVGT

    predictions = get_predictions(project_id)
    if not predictions:
        return no_data_found

    task_ids = set()
    prediction_name_map = defaultdict(list)
    for prediction in predictions:
        task_ids.add(int(prediction.taskid))

        # prediction[1:] => label, chunk, taskid, x, y, width, height
        prediction_name_map[prediction.username].append(prediction[1:])

    completions = get_completions(project_id, task_ids)

    completion_user_map = defaultdict(list)
    for completion in completions:
        if completion[0] in annotators:
            # completion[1:] => label, chunk, taskid, x, y, width, height
            completion_user_map[completion.username].append(completion[1:])

    for selected_prediction, predictions in prediction_name_map.items():

        prediction_ids = set([p[2] for p in predictions])  # p[2] taskid
        for selected_annotator, completions in completion_user_map.items():
            filtered_completions = [
                c for c in completions if c[2] in prediction_ids  # c[2] taskid
            ]
            completion_ids = set(
                [c[2] for c in filtered_completions]
            )  # c[2] taskid
            filtered_predictions = [
                p for p in predictions if p[2] in completion_ids  # p[2] taskid
            ]

            agreement_list = []
            for annotator_data in set(filtered_predictions) & set(
                filtered_completions
            ):
                annotator_data_list = list(annotator_data)
                item = (
                    annotator_data_list[1],  # chunk
                    *annotator_data_list[3:],  # *[x, y, width, height]
                    annotator_data_list[0],  # label
                    annotator_data_list[0],  # label
                    annotator_data_list[2],  # task id
                    "TRUE",  # Agreement is true
                )
                agreement_list.append(item)

            f_annotator_extra = []
            s_annotator_extra = []
            for annotator_data in set(filtered_predictions).union(
                set(filtered_completions)
            ) - set(filtered_completions):
                f_annotator_extra.append(annotator_data)

            for annotator_data in set(filtered_predictions).union(
                set(filtered_completions)
            ) - set(filtered_predictions):
                s_annotator_extra.append(annotator_data)

            prediction_data = []
            completion_data = []
            for i in f_annotator_extra:
                # i[1] -> chunk, i[3:] -> x, y, width, height
                item = (i[1], *i[3:])
                prediction_data.append(item)
            for i in s_annotator_extra:
                # i[1] -> chunk, i[3:] -> x, y, width, height
                item = (i[1], *i[3:])
                completion_data.append(item)

            f_annotator_chunk = []
            for i in f_annotator_extra:
                for data in set(prediction_data).union(
                    set(completion_data)
                ) - set(completion_data):
                    if set(data).issubset(i):
                        # (chunk, *(x, y, width, height), -, label, task id, disagreement)
                        item = (i[1], *i[3:], "-", i[0], i[2], "FALSE")
                        f_annotator_chunk.append(item)

            s_annotator_chunk = []
            for i in s_annotator_extra:
                for data in set(prediction_data).union(
                    set(completion_data)
                ) - set(prediction_data):
                    if set(data).issubset(i):

                        # (chunk, *(x, y, width, height), label, -, task id, disagreement)
                        item = (i[1], *i[3:], i[0], "-", i[2], "FALSE")
                        s_annotator_chunk.append(item)

            disagreement_list = []
            for i in f_annotator_extra:
                for j in s_annotator_extra:
                    # i[0] -> label
                    # i[1:] -> [chunk, task id, x, y, width, height]
                    if i[0] != j[0] and i[1:] == j[1:]:
                        # (chunk, *(x, y, width, height), second ann label, first ann label, task id, disagreement)
                        item = (i[1], *i[3:], j[0], i[0], i[2], "FALSE")
                        disagreement_list.append(item)

            iaa = (
                agreement_list
                + s_annotator_chunk
                + f_annotator_chunk
                + disagreement_list
            )

            extra_columns = (
                ["X", "Y", "Width", "Height"]
                if is_visual_ner
                else ["Start", "End"]
            )

            # x[7] -> task id
            iaa.sort(key=lambda x: x[3 + len(extra_columns)])

            for each_data in iaa:
                list_data = list(each_data)
                # 5 -> before first ann label
                list_data.insert(1 + len(extra_columns), selected_annotator)
                # 7 -> before second ann label
                list_data.insert(3 + len(extra_columns), selected_prediction)
                data_for_csv.append(list_data)

            prediction_vs_ground_truth_df = pd.DataFrame(
                iaa[:20],
                columns=[
                    "Chunks",
                    *extra_columns,
                    selected_annotator,
                    selected_prediction,
                    "Task Id",
                    "Agreement",
                ],
            )

            context["data"].append(
                {
                    "type": "table",
                    "selected_annotator": selected_annotator,
                    "selected_prediction": selected_prediction,
                    "columnwidth": [50, 100, 100, 150],
                    "header": {
                        "values": [
                            "Task Id",
                            "Chunks",
                            selected_annotator,
                            selected_prediction,
                            "Agreement",
                        ],
                        "align": ["left", "center"],
                        "line": {"width": 1, "color": "#13476b"},
                        "fill": {"color": "#3663e4"},
                        "font": {"size": 16, "color": "white"},
                        "overflowX": "scroll",
                    },
                    "cells": {
                        "values": [
                            list(prediction_vs_ground_truth_df["Task Id"]),
                            list(prediction_vs_ground_truth_df["Chunks"]),
                            list(
                                prediction_vs_ground_truth_df[
                                    selected_annotator
                                ]
                            ),
                            list(
                                prediction_vs_ground_truth_df[
                                    selected_prediction
                                ]
                            ),
                            list(prediction_vs_ground_truth_df["Agreement"]),
                        ],
                        "align": ["left", "center"],
                        "line": {"color": "#3663e4", "width": 1},
                        "fill": {
                            "color": [
                                "#ccdbf1",
                                "#ccdbf1",
                                "#ccdbf1",
                                "#ccdbf1",
                                [
                                    "#f8d7da"
                                    if agreement == "FALSE"
                                    else "#d1e7dd"
                                    for agreement in prediction_vs_ground_truth_df[
                                        "Agreement"
                                    ]
                                ],
                            ]
                        },
                        "font": {
                            "size": 14,
                        },
                        "height": 30,
                        "overflowY": "scroll",
                    },
                }
            )
    if data_for_csv:
        data_for_csv = pd.DataFrame(
            data_for_csv,
            columns=[
                "Chunks",
                *extra_columns,
                "Annotator",
                "Label from Annotator",
                "Prediction",
                "Label from Prediction",
                "Task Id",
                "Agreement",
            ],
        )

        generate_csv(project_id, "prediction_vs_ground_truth", data_for_csv)
    context["name"] = list(prediction_names)
    context["annotators"] = annotators
    context["layout"] = {"title": title, "height": 400}
    return context


def display_if_no_annotator(project_id: str, **kwargs):
    return no_annotator_found


def invalid(project_id: int):
    return {"error": "invalid chart type"}


def refresh_chart(project_id: int, updated_by: str, **kwargs):
    chart_types = {
        "task_summary": task_summary,
        "task_created_by": task_created_by,
        "label_frequency": label_frequency,
        "label_avg_frequency": label_avg_frequency,
        "label_frequency_by_annotator": label_frequency_by_annotator,
        "label_variability_by_distinct_value": label_variability_by_distinct_value,
        "length_of_extractions_by_tokens": length_of_extractions_by_tokens,
        "numeric_value_in_label": numeric_value_in_label,
        "confusion_with_other_entities": confusion_with_other_entities,
        "completion_summary": completion_summary,
        "completions_per_annotator": completions_per_annotator,
        "completions_by_annotator_over_time": completions_by_annotator_over_time,
        "new_completions_over_time": new_completions_over_time,
        "annotator_summary": annotator_summary,
        "average_time_per_submitted_completions": average_time_per_submitted_completions,
        "chunk_extracted_by_label": chunk_extracted_by_label,
        "chunk_extracted_by_annotator": chunk_extracted_by_annotator,
        "all_extracted_chunks": all_extracted_chunks,
        "IAA_between_all_common_tasks": IAA_between_all_common_tasks,
        "IAA_between_all_common_tasks_assertion": IAA_between_all_common_tasks,
        "high_level_IAA_between_all_common_tasks": high_level_IAA_between_all_common_tasks,
        "high_level_IAA_between_all_common_tasks_assertion": high_level_IAA_between_all_common_tasks,
        "IAA_between_and_on_all_common_task": IAA_between_and_on_all_common_task,
        "IAA_between_and_on_all_common_task_assertion": IAA_between_and_on_all_common_task,
        "prediction_vs_ground_truth": prediction_vs_ground_truth,
        "display_if_no_annotator":display_if_no_annotator
    }
    kwargs.pop("secret", None)
    kwargs.pop("plab_url", None)
    kwargs.pop("run_id", None)
    available_charts = list(reduce(lambda i, j :i + j, AVAILABLE_CHARTS.values()))
    total_charts = len(available_charts)
    for index, chart_type in enumerate(available_charts, 1):
        logger.debug(
            f"Updating chart ({index} of {total_charts}) {chart_type}"
        )
        try:
            if kwargs.get("is_visual_ner") == 'True' and "_assertion" in chart_type:
                continue
            response = chart_types[chart_type](
                project_id, 
                is_assertion = "_assertion" in chart_type, 
                **kwargs
            )
        except Exception as ex:
            logger.error(
                f"{index}. Could not update chart {chart_type}; Error: {ex}"
            )
            continue
        update_chart_db_entry(project_id, chart_type, response, updated_by)
        logger.debug(f"{index}. DONE with {chart_type}")

    project = UserProjects.get_project_by_project_id(
        project_id, ["project_name", "analytics_permission"]
    )
    analytics_permission = project.analytics_permission
    analytics_permission.update({
        "analytics_updated_at": datetime.now().isoformat()
    })
    data = {
        "analytics_permission": analytics_permission
    }
    UserProjects.update_project_details_by_project_name(
        project.project_name, data
    )


def update_chart_db_entry(project_id, chart_type, data, updated_by):
    db_entry = ChartsData.read(project_id, chart_type)
    if not db_entry:
        db_entry = ChartsData(project_id, chart_type)
    db_entry.data = data
    db_entry.updated_at = datetime.utcnow()
    db_entry.updated_by = updated_by
    db_entry.save()


def prepare_chart_data(chart_type, chart, updated_at, updated_by):
    return {
        "name": chart_type,
        "data": chart,
        "updated_at": convert_datetime_to_ago(
            str(updated_at)
        ),
        "updated_by": updated_by
    }

def read_charts_data(project_id, is_visual_ner):
    charts_detail = {}
    for chart_tab, chart_types in AVAILABLE_CHARTS.items():
        data = []
        for chart_type in chart_types:
            if is_visual_ner and "_assertion" in chart_type:
                continue
            db_entry = ChartsData.read(project_id, chart_type)
            if not db_entry:
                data.append({
                    "name": chart_type,
                    "data": "No data available yet."
                })
            else:
                chart_data = db_entry.data
                if chart_type in ["task_summary", "completion_summary"]:
                    data += [prepare_chart_data(
                            chart_type, 
                            chart,
                            db_entry.updated_at,
                            db_entry.updated_by
                        ) for chart_type, chart in chart_data.items()]
                else:
                    data.append(prepare_chart_data(
                        chart_type, 
                        db_entry.data,
                        db_entry.updated_at,
                        db_entry.updated_by
                    ))  
        charts_detail[chart_tab] = data                
    return charts_detail

def check_if_chart_refresh_running(resource_id):
    try:
        with airflow_db.connect() as connection:
            query = f"""
                SELECT * FROM dag_run WHERE
                dag_id='refresh_analytics_chart'
                AND run_id like '{resource_id}_%%'
                AND state in ('queued', 'running')
            """
            result = connection.execute(query)
            data = result.fetchone()
            connection.close()
            return data
    except Exception as err:
        logger.error(f"Error while connecting with airflow db {err}")


def create_chart_refresh_request(run_id, input_data):
    request_url = f"{AIRFLOW_URL}/api/v1/dags/refresh_analytics_chart/dagRuns"
    headers = {
        "Content-Type": "application/json",
        "Cache-Control": "no-cache",
    }
    params = {"dag_run_id": run_id, "conf": input_data}
    try:
        response = requests.post(
            request_url,
            headers=headers,
            json=params,
        )
        logger.debug(f"Response from chart_refresh DAG: {response.json()}")
    except requests.exceptions.ConnectionError:
        error_msg = "Can't connect to the server to create chart"
        logger.error(error_msg)
        return error_msg
    


def ensure_chart_directory(project_id):
    directory = os.path.join("/projects", str(project_id), "charts")
    if not os.path.exists(directory):
        os.makedirs(directory)


def generate_csv(project_id, chart_type, data):
    csv_file = os.path.join(
        "/projects",
        str(project_id),
        "charts",
        f"{chart_type}.csv"
    )
    data.to_csv(csv_file, index=False)
    with open(csv_file, "a") as fp:
        fp.write(
            "\n\n====================================\n"
            f"Report generated on: {datetime.utcnow()} (UTC)\n"
            "====================================\n"
        )
    logger.debug(f"csv generated: {csv_file}")
