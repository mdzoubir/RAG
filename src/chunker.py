from src.models import MinimalSource


def chunk_text(file_path, max_size=2000):
    chunks = []
    start = 0

    with open(file_path, 'r', encoding='utf-8') as file:
        text = file.read()

    while start < len(text):
        end = min(start + max_size, len(text))
        source = MinimalSource(
                file_path=file_path,
                first_character_index=start,
                last_character_index=end)
        chunks.append((source, text[start:end]))
        start = end

    return chunks


def find_headings(text: str):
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

def split_sections(text: str):

