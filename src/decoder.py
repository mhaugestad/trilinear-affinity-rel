import numpy as np
from scipy.ndimage import label

def token_span_to_char_span(
    start: int,
    end: int,
    offsets: list[tuple[int, int]],
) -> dict[str, int]:

    return {
        "start": offsets[start][0],
        "end": offsets[end - 1][1],
    }

def decode_matrix(
    matrix: np.ndarray,
) -> list[tuple[int, int, int, int]]:

    components, num_components = label(matrix)

    spans = []

    for component_id in range(1, num_components + 1):

        rows, cols = np.where(
            components == component_id
        )

        spans.append((
            int(rows.min()),
            int(rows.max()) + 1,
            int(cols.min()),
            int(cols.max()) + 1,
        ))

    return spans

def decode_relations(
    matrices: np.ndarray,
    relation_labels: list[str],
    offsets: list[tuple[int, int]],
) -> list[dict]:

    relations = []

    for matrix, label in zip(matrices, relation_labels):

        for s1, s2, o1, o2 in decode_matrix(matrix):

            relations.append({
                "subject": token_span_to_char_span(
                    s1, s2, offsets
                ),
                "object": token_span_to_char_span(
                    o1, o2, offsets
                ),
                "label": label,
            })

    return relations