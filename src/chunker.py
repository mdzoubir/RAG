from src.models import MinimalSource
from typing import List, Tuple

import ast


def chunk_text(
        file_path: str, content: str, max_size: int = 2000
) -> List[Tuple[MinimalSource, str]]:
    if not content:
        return []
    if file_path.endswith(".py"):
        boundaries = _find_python_boundaries(content)
    else:
        boundaries = _find_md_boundaries(content)
    if not boundaries or boundaries[0] != 0:
        boundaries.insert(0, 0)
    boundaries.append(len(content))

    chunks = []
    for start, end in zip(boundaries, boundaries[1:]):
        pos = start
        while pos < end:
            cut = min(pos + max_size, end)
            # if cut < end:
            #     #  avoid cutting a word or line of code in the middle
            #     nl = content.rfind("\n", pos, cut)
            #     if nl > pos:  # new line found
            #         cut = nl + 1
            if content[pos:cut].strip():
                chunks.append((
                    MinimalSource(
                        file_path=file_path,
                        first_character_index=pos,
                        last_character_index=cut
                    ),
                    content[pos:cut]
                ))
            pos = cut
    return chunks


def _find_md_boundaries(text: str) -> List[int]:
    # offsets = []
    # index = 0
    # in_code = False
    # for line in text.splitlines(keepends=True):
    #     if line.lstrip().startswith("```"):
    #         in_code = not in_code
    #     if not in_code and line.lstrip().startswith(
    #                     ("# ", "## ", "### ", "#### ", "##### ", "###### ")):
    #         offsets.append(index)
    #     index += len(line)
    return [0, len(text)]


def _find_python_boundaries(text: str) -> List[int]:
    # try:
    #     tree = ast.parse(text)
    # except SyntaxError:
    #     return []
    # line_starts = [0]
    # for line in text.splitlines(keepends=True):
    #     line_starts.append(line_starts[-1] + len(line))
    #
    # offsets = []
    # for item in tree.body:
    #     if isinstance(
    #         item,
    #         (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)
    #     ):
    #         offsets.append(line_starts[item.lineno - 1])
    return [0, len(text)]
