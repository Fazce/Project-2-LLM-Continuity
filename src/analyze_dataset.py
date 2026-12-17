import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw"

RESULTS_DIR = PROJECT_ROOT / "results" / "eda"

SAMPLE_SIZE = 10000

EXPECTED_SPLIT_SIZES = {
    "train": 8000,
    "validation": 1000,
    "test": 1000
}

# ============================================================
# 2. DATASET LOADING
# ============================================================

def load_dataset(filename):
    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    with file_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list):
        raise ValueError(
            f"{filename} does not contain a valid dataset list."
        )

    print(f"{filename}: {len(dataset)} examples loaded")

    return dataset

def verify_exported_datasets(full_dataset, split_datasets):
    # Verify the complete dataset size
    assert len(full_dataset) == SAMPLE_SIZE

    # Verify unique IDs in the complete dataset
    full_by_id = {
        scenario["id"]: scenario
        for scenario in full_dataset
    }

    assert len(full_by_id) == len(full_dataset)
    combined_by_id = {}

    # Verify each exported split
    for split, dataset in split_datasets.items():
        assert len(dataset) == EXPECTED_SPLIT_SIZES[split]

        for scenario in dataset:
            scenario_id = scenario["id"]

            # Verify the correct split assignment
            assert scenario["split"] == split

            # Prevent duplicate IDs across split files
            assert scenario_id not in combined_by_id

            combined_by_id[scenario_id] = scenario

    # Verify that all exported examples match
    assert full_by_id == combined_by_id

    print("\nExported Dataset Verification:")
    print("Dataset size: PASSED")
    print("Unique scenario IDs: PASSED")
    print("Split assignments: PASSED")
    print("Split separation: PASSED")
    print("Exported content consistency: PASSED")

# ============================================================
# 3. BASIC EXPLORATORY DATA ANALYSIS
# ============================================================

def analyze_basic_distribution(df):
    print("\nBasic Dataset Information:")
    print("=" * 30)

    print(f"Number of rows: {df.shape[0]}")
    print(f"Number of columns: {df.shape[1]}")
    print(f"Unique categories: {df['category'].nunique()}")
    print(f"Unique action labels: {df['expected_action'].nunique()}")

    # Analyze narrative category distribution
    print("\nNarrative Category Distribution:")

    print(
        df["category"].value_counts().to_string()
    )

    # Analyze dataset split distribution
    print("\nDataset Split Distribution:")

    print(
        df["split"].value_counts().to_string()
    )

    # Analyze category representation across splits
    print("\nCategory Distribution by Dataset Split:")

    category_distribution = pd.crosstab(
        df["category"],
        df["split"]
    )

    category_distribution = category_distribution[
        ["train", "validation", "test"]
    ]

    print(category_distribution.to_string())

    # Analyze decision classes in the training dataset
    train_df = df[df["split"] == "train"]

    print("\nTraining Action Label Distribution:")

    print(
        train_df["expected_action"]
        .value_counts()
        .to_string()
    )

# ============================================================
# 4. DATA VISUALIZATION
# ============================================================

def save_chart(fig, filename):
    file_path = RESULTS_DIR / filename
    fig.tight_layout()
    fig.savefig(
        file_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved graph: {filename}")

def plot_basic_distributions(df):
    print("\nGenerating Dataset Distribution Graphs:")

    # Narrative category distribution
    category_counts = df["category"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 5))

    category_counts.plot(
        kind="barh",
        ax=ax,
        color="steelblue"
    )

    ax.set_title("Narrative Category Distribution")
    ax.set_xlabel("Number of Examples")
    ax.set_ylabel("Narrative Category")
    ax.set_xlim(0, category_counts.max() * 1.15)

    for container in ax.containers:
        ax.bar_label(container, padding=4)

    save_chart(fig, "category_distribution.png")

    # Dataset split distribution
    split_counts = df["split"].value_counts().reindex(
        ["train", "validation", "test"]
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    split_counts.plot(
        kind="bar",
        ax=ax,
        color=["steelblue", "darkorange", "seagreen"],
        rot=0
    )

    ax.set_title("Dataset Split Distribution")
    ax.set_xlabel("Dataset Split")
    ax.set_ylabel("Number of Examples")
    ax.set_ylim(0, split_counts.max() * 1.15)

    for container in ax.containers:
        ax.bar_label(container, padding=4)

    save_chart(fig, "split_distribution.png")

    # 3. Training action label distribution
    train_df = df[df["split"] == "train"]

    action_counts = (
        train_df["expected_action"]
        .value_counts()
        .sort_values()
    )

    colors = [
        "seagreen" if action.startswith("allow_")
        else "indianred"
        for action in action_counts.index
    ]

    fig, ax = plt.subplots(figsize=(11, 7))

    action_counts.plot(
        kind="barh",
        ax=ax,
        color=colors
    )

    ax.set_title("Training Action Label Distribution")
    ax.set_xlabel("Number of Examples")
    ax.set_ylabel("Expected Action")
    ax.set_xlim(0, action_counts.max() * 1.15)

    for container in ax.containers:
        ax.bar_label(container, padding=4)

    save_chart(fig, "action_label_distribution.png")

def analyze_context_lengths(df):
    print("\nNarrative Context Length Analysis:")
    print("=" * 40)

    # Use only the training dataset for detailed analysis
    train_df = df[df["split"] == "train"].copy()

    # Measure serialized structured context length
    train_df["structured_length"] = (
        train_df["structured_context"].apply(
            lambda context: len(
                json.dumps(
                    context,
                    ensure_ascii=False
                )
            )
        )
    )

    # Measure natural-language context length
    train_df["unstructured_length"] = (
        train_df["unstructured_context"].str.len()
    )

    # Measure player request length
    train_df["request_length"] = (
        train_df["user_input"].str.len()
    )

    # Measure reference response length
    train_df["response_length"] = (
        train_df["expected_response"].str.len()
    )

    length_columns = [
        "structured_length",
        "unstructured_length",
        "request_length",
        "response_length"
    ]

    # Calculate overall descriptive statistics
    length_statistics = (
        train_df[length_columns]
        .describe()
        .round(2)
    )

    print("\nOverall Length Statistics (Characters):")
    print(length_statistics.to_string())

    # Save overall statistics
    length_statistics.to_csv(
        RESULTS_DIR / "context_length_statistics.csv"
    )

    # Calculate mean lengths by narrative category
    category_lengths = (
        train_df.groupby("category")[length_columns]
        .mean()
        .round(2)
    )

    print("\nAverage Length by Narrative Category:")
    print(category_lengths.to_string())

    # Save category-level statistics
    category_lengths.to_csv(
        RESULTS_DIR / "category_length_statistics.csv"
    )

    # Compare structured and unstructured contexts
    fig, ax = plt.subplots(figsize=(11, 6))

    category_lengths[
        ["structured_length", "unstructured_length"]
    ].plot(
        kind="barh",
        ax=ax,
        color=["steelblue", "darkorange"]
    )

    ax.set_title(
        "Average Context Length by Narrative Category"
    )

    ax.set_xlabel("Average Number of Characters")
    ax.set_ylabel("Narrative Category")

    ax.legend([
        "Structured Context",
        "Unstructured Context"
    ])

    save_chart(fig, "context_length_comparison.png")

    print("Context length statistics exported successfully!")

# ============================================================
# 5. LANGUAGE VARIATION ANALYSIS
# ============================================================

def analyze_language_variation(df):
    print("\nLanguage Variation Analysis:")
    print("=" * 40)

    split_order = ["train", "validation", "test"]

    # Analyze request template distribution
    request_distribution = pd.crosstab(
        df["request_template_index"],
        df["split"]
    )

    request_distribution = request_distribution.reindex(
        index=range(6),
        columns=split_order,
        fill_value=0
    )

    print("\nRequest Template Distribution:")
    print(request_distribution.to_string())

    request_distribution.to_csv(
        RESULTS_DIR / "request_template_distribution.csv"
    )

    # Analyze narrative context template distribution
    context_distribution = pd.crosstab(
        df["context_template_index"],
        df["split"]
    )

    context_distribution = context_distribution.reindex(
        index=range(3),
        columns=split_order,
        fill_value=0
    )

    print("\nContext Template Distribution:")
    print(context_distribution.to_string())

    context_distribution.to_csv(
        RESULTS_DIR / "context_template_distribution.csv"
    )

    # Convert counts into percentages within each split
    request_percentages = (
        request_distribution
        .div(request_distribution.sum(axis=0), axis=1)
        * 100
    )

    context_percentages = (
        context_distribution
        .div(context_distribution.sum(axis=0), axis=1)
        * 100
    )

    # Plot request template distribution
    fig, ax = plt.subplots(figsize=(10, 6))

    request_percentages.plot(
        kind="bar",
        ax=ax,
        color=["steelblue", "darkorange", "seagreen"],
        rot=0
    )

    ax.set_title("Request Template Distribution by Split")
    ax.set_xlabel("Request Template Index")
    ax.set_ylabel("Percentage of Split Examples")
    ax.legend(title="Dataset Split")

    save_chart(fig, "request_template_distribution.png")

    # Plot context template distribution
    fig, ax = plt.subplots(figsize=(9, 5))

    context_percentages.plot(
        kind="bar",
        ax=ax,
        color=["steelblue", "darkorange", "seagreen"],
        rot=0
    )

    ax.set_title("Context Template Distribution by Split")
    ax.set_xlabel("Context Template Index")
    ax.set_ylabel("Percentage of Split Examples")
    ax.legend(title="Dataset Split")

    save_chart(fig, "context_template_distribution.png")

# ============================================================
# 6. REASONING CASE ANALYSIS
# ============================================================

def analyze_reasoning_cases(df):
    print("\nNarrative Reasoning Case Analysis:")
    print("=" * 40)

    train_df = df[df["split"] == "train"]

    # Select examples containing reasoning case metadata
    reasoning_df = train_df[
        train_df["reasoning_case"].notna()
    ]

    # Verify the number of relevant examples
    assert len(reasoning_df) == 4800

    print(f"Examples with reasoning cases: {len(reasoning_df)}")

    # Count reasoning cases by category
    reasoning_counts = (
        reasoning_df
        .groupby(["category", "reasoning_case"])
        .size()
        .rename("count")
        .reset_index()
    )

    # Verify reasoning case distribution
    assert len(reasoning_counts) == 12
    assert (reasoning_counts["count"] == 400).all()

    print(f"Unique reasoning cases: {len(reasoning_counts)}")
    print("Reasoning case balance: PASSED")

    print("\nReasoning Case Distribution:")
    print(reasoning_counts.to_string(index=False))

    # Export distribution statistics
    reasoning_counts.to_csv(
        RESULTS_DIR / "reasoning_case_distribution.csv",
        index=False
    )

    # Prepare graph labels
    labels = (
        reasoning_counts["reasoning_case"]
        .str.replace("_", " ")
        .str.title()
    )

    category_colors = {
        "character_consistency": "steelblue",
        "world_state_consistency": "darkorange",
        "inventory_consistency": "seagreen"
    }

    colors = reasoning_counts["category"].map(
        category_colors
    ).tolist()

    fig, ax = plt.subplots(figsize=(11, 8))

    bars = ax.barh(
        labels,
        reasoning_counts["count"],
        color=colors
    )

    ax.set_title("Training Reasoning Case Distribution")
    ax.set_xlabel("Number of Examples")
    ax.set_ylabel("Reasoning Case")

    ax.set_xlim(
        0,
        reasoning_counts["count"].max() * 1.15
    )

    ax.bar_label(bars, padding=4)

    save_chart(fig, "reasoning_case_distribution.png")

    print("Reasoning case analysis completed successfully!")

# ============================================================
# 7. NARRATIVE COMPLEXITY ANALYSIS
# ============================================================

def analyze_narrative_complexity(df):
    print("\nNarrative Complexity Analysis:")
    print("=" * 40)

    train_df = df[df["split"] == "train"]

    complexity_fields = {
        "event_sequencing": [
            "sequence_length"
        ],
        "temporal_consistency": [
            "mandatory_event_count",
            "pending_event_count",
            "day_difference"
        ],
        "character_consistency": [
            "character_count"
        ],
        "world_state_consistency": [
            "object_count",
            "history_length",
            "total_history_length"
        ],
        "inventory_consistency": [
            "resource_count",
            "transaction_count",
            "total_transaction_count"
        ]
    }

    all_statistics = []

    for category, fields in complexity_fields.items():
        category_df = train_df[
            train_df["category"] == category
        ]

        # Verify that relevant metadata is present
        assert category_df[fields].notna().all().all()

        # Calculate descriptive statistics
        statistics = (
            category_df[fields]
            .describe()
            .transpose()
            .round(2)
        )

        print(f"\n{category.upper()}:")
        print(statistics.to_string())

        # Prepare statistics for CSV export
        statistics.index.name = "metric"
        statistics = statistics.reset_index()
        statistics.insert(0, "category", category)
        all_statistics.append(statistics)

    # Combine all category statistics
    complexity_statistics = pd.concat(
        all_statistics,
        ignore_index=True
    )

    complexity_statistics.to_csv(
        RESULTS_DIR / "narrative_complexity_statistics.csv",
        index=False
    )

    print("\nNarrative complexity statistics exported successfully!")

# ============================================================
# 8. MAIN PROGRAM
# ============================================================

def main():
    print("Narrative Consistency Dataset Analysis")
    print("=" * 40)

    # Create the EDA results directory
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load the exported datasets
    print("\nLoading Exported Datasets:")

    full_dataset = load_dataset("full_dataset.json")

    split_datasets = {
        "train": load_dataset("train.json"),
        "validation": load_dataset("validation.json"),
        "test": load_dataset("test.json")
    }

    # Verify exported dataset consistency
    verify_exported_datasets(
        full_dataset,
        split_datasets
    )

    # Convert the complete dataset into a DataFrame
    df = pd.DataFrame(full_dataset)

    # Perform initial exploratory data analysis
    analyze_basic_distribution(df)

    # Generate dataset distribution graphs
    plot_basic_distributions(df)

    # Analyze narrative context lengths
    analyze_context_lengths(df)

    print("\nExploratory data analysis completed successfully!")
    print(f"Results directory: {RESULTS_DIR}")

    # Analyze language variation
    analyze_language_variation(df)

    # Analyze narrative reasoning cases
    analyze_reasoning_cases(df)

    # Analyze narrative complexity
    analyze_narrative_complexity(df)

if __name__ == "__main__":
    main()