from code_eval_harness.agents.schemas import Answer, GoldenEntry, DeterministicScore


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union)


def _iou_lines(pred_ranges: list[tuple[int, int]], ref_ranges: list[tuple[int, int]]) -> float:
    def to_set(ranges: list[tuple[int, int]]) -> set[int]:
        s: set[int] = set()
        for start, end in ranges:
            s.update(range(start, end + 1))
        return s
    pred_lines = to_set(pred_ranges)
    ref_lines = to_set(ref_ranges)
    if not pred_lines and not ref_lines:
        return 1.0
    if not pred_lines or not ref_lines:
        return 0.0
    intersection = pred_lines & ref_lines
    union = pred_lines | ref_lines
    return len(intersection) / len(union)


def grade(answer: Answer, entry: GoldenEntry) -> DeterministicScore:
    pred_files = {c.file_path for c in answer.code_citations}
    ref_files = set(entry.reference_files)
    file_overlap = _jaccard(pred_files, ref_files)

    # Filter pred ranges to only files that appear in reference (avoids inflating denominator
    # with citations to irrelevant files), then compare against all reference ranges
    matching_files = pred_files & ref_files
    pred_ranges = [(c.line_start, c.line_end) for c in answer.code_citations if c.file_path in matching_files]
    line_overlap = _iou_lines(pred_ranges, entry.reference_line_ranges)

    citation_count_ok = 1 <= len(answer.code_citations) <= 5

    return DeterministicScore(
        file_overlap=round(file_overlap, 4),
        line_overlap=round(line_overlap, 4),
        citation_count_ok=citation_count_ok,
    )
