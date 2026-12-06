
import csv
from pathlib import Path

DATA_FOLDER = Path(
    r"C:\Users\rayen\Downloads\Compressed\MachineLearningCVE"
)

files = sorted(DATA_FOLDER.glob("*.csv"))

reference_header = None

print(f"Files found: {len(files)}")

for file in files:
    with file.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        header = next(csv.reader(f))

    normalized = [column.strip() for column in header]

    print(f"\nFile: {file.name}")
    print(f"Number of columns: {len(normalized)}")

    duplicates = sorted({
        name for name in normalized
        if normalized.count(name) > 1
    })

    if duplicates:
        print("Duplicate headers:", duplicates)

    if reference_header is None:
        reference_header = normalized
        print("Reference file established.")
    elif normalized == reference_header:
        print("Header status: MATCH")
    else:
        print("Header status: DIFFERENT")

        for index, (ref, current) in enumerate(
            zip(reference_header, normalized)
        ):
            if ref != current:
                print(
                    f"Column {index}: "
                    f"Expected '{ref}', found '{current}'"
                )

        if len(normalized) != len(reference_header):
            print("Column count differs from reference.")
