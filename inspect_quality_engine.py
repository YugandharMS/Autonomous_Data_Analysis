
import json
from pathlib import Path

from tools.data_loader import discover_sources, load_source
from tools.profiler import profile_tables
from tools.relationship_engine import infer_relationships
from tools.quality_engine import evaluate


def main() -> None:
    project_root = Path(__file__).resolve().parent
    input_directory = project_root / "data" / "input" / "olist"

    if not input_directory.is_dir():
        raise FileNotFoundError(
            f"Olist input directory not found: {input_directory}"
        )

    # 1. Discover and load the raw CSV sources.
    sources = discover_sources(input_directory)
    tables = {}

    for source in sources:
        loaded = load_source(source)

        for table_name, dataframe in loaded["tables"].items():
            if table_name in tables:
                raise ValueError(
                    f"Duplicate table name detected: {table_name}"
                )
            tables[table_name] = dataframe

    # 2. Generate the deterministic table profiles.
    profiles = profile_tables(tables)

    # 3. Infer cross-table relationships.
    relationship_result = infer_relationships(tables, profiles)

    print("\n=== RAW DATA QUALITY DIAGNOSTICS ===")

    for table_name, dataframe in tables.items():
        print(f"\n--- {table_name} ---")
        print(f"Rows: {len(dataframe):,} | Columns: {len(dataframe.columns):,}")
        print(f"Exact duplicate rows: {dataframe.duplicated().sum():,}")

        missing_percent = dataframe.isna().mean() * 100
        missing_percent = missing_percent[missing_percent > 0].sort_values(
            ascending=False
        )

        if missing_percent.empty:
            print("Missing values: none")
        else:
            print("Columns containing missing values:")
            for column, percentage in missing_percent.items():
                print(f"  {column}: {percentage:.2f}%")

        constant_columns = [
            column
            for column in dataframe.columns
            if dataframe[column].nunique(dropna=False) <= 1
        ]
        print(f"Constant columns: {constant_columns}")

    # 4. Evaluate quality using the profiles and relationships.
    quality_result = evaluate(profiles, relationship_result)

    # 5. Display a summary and the actual findings.
    print("\n=== AGENT 1 QUALITY ENGINE ===")
    print(f"Tables profiled: {profiles['table_count']}")
    print(
        "Primary relationships detected: "
        f"{relationship_result['relationship_count']}"
    )
    print(f"Quality findings: {quality_result['finding_count']}")
    print(
        "Severity counts: "
        f"{json.dumps(quality_result['severity_counts'])}"
    )

    print("\n=== DETAILED QUALITY FINDINGS ===")
    print(json.dumps(quality_result, indent=2, ensure_ascii=False))

    # 6. Save the result so it can be inspected without rerunning the script.
    output_path = project_root / "quality_output.json"
    output_path.write_text(
        json.dumps(quality_result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nFull output saved to: {output_path}")


if __name__ == "__main__":
    main()
