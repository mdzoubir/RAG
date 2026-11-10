from src.models import MinimalSource
from typing import List, Tuple

import ast


def chunk_text(
        file_path: str, content: str, max_size: int = 2000
) -> List[Tuple[MinimalSource, str]]:
    chunks = []
    for start, end in split_sections(file_path, content, max_size):
        source = MinimalSource(
                file_path=file_path,
                first_character_index=start,
                last_character_index=end)
        chunks.append((source, content[start:end]))
    return chunks


def find_headings(text: str) -> List[int]:
    lines = text.splitlines(keepends=True)
    offsets = []
    index = 0
    in_code = False
    for line in lines:
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code and line.startswith("#"):
            offsets.append(index)
        index += len(line)
    return offsets


def find_python_boundaries(text: str) -> List[int]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    line_starts = [0]
    for line in text.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))

    offsets = []
    for item in tree.body:
        if isinstance(
            item,
            (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)
        ):
            offsets.append(line_starts[item.lineno - 1])
    return offsets


def split_range(text: str, start: int, end: int,
                max_size: int = 2000) -> List[Tuple[int, int]]:
    pieces = []
    pos = start
    while end - pos > max_size:
        nl = text.rfind("\n", pos, pos + max_size)
        cut = nl + 1 if nl > pos else pos + max_size
        pieces.append((pos, cut))
        pos = cut
    pieces.append((pos, end))
    return pieces


def split_sections(
        file_path: str, text: str, max_size: int = 2000
) -> List[Tuple[int, int]]:
    if not text:
        return []
    if file_path.endswith(".py"):
        boundaries = find_python_boundaries(text)
    else:
        boundaries = find_headings(text)
    if not boundaries or boundaries[0] != 0:
        boundaries.insert(0, 0)
    boundaries.append(len(text))

    sections = []
    for i in range(len(boundaries) - 1):
        sections += split_range(
            text, boundaries[i], boundaries[i + 1], max_size)
    return sections
