from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from .baseline import EntryDraw, build_landmarks
from .fitting import StudyFit
from .intensity import Quartiles, ScheduleProbe
from .records import Course
from .trajectory import Matrix, pack


def subject_states(
    study: StudyFit, courses: Sequence[Course], draw: EntryDraw, month: float
) -> tuple[list[Course], Matrix]:
    selected = []
    rows = []
    for course in courses:
        if course.person.end_month <= month:
            continue
        selected.append(course)
        values = build_landmarks([course], draw, month if month > 0 else 12)
        rows.append(values[int(month > 0)])
    if not rows:
        raise ValueError("no at-risk participants for representation probe")
    study.raw.eval()
    outputs = []
    chunk = study.config.engineering.batch_size
    with torch.no_grad():
        for start in range(0, len(rows), chunk):
            batch = pack(rows[start : start + chunk], study.scale).to(
                study.parallel.device
            )
            states = study.raw.summary(batch)
            outputs.append(states.cpu().numpy())
    return selected, np.concatenate(outputs)


def probe_quartiles(
    study: StudyFit,
    fitting: Sequence[Course],
    held: Sequence[Course],
    draw: EntryDraw,
    month: float,
) -> float:
    train, train_states = subject_states(study, fitting, draw, month)
    test, test_states = subject_states(study, held, draw, month)
    bins = Quartiles.fit(train)
    classifier = ScheduleProbe.fit(
        train_states, [bins.index(c) for c in train], [c.person.key for c in train]
    )
    return classifier.macro_auc(
        test_states, [bins.index(c) for c in test], [c.person.key for c in test]
    )
