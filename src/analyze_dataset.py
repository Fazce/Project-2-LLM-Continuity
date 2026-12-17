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
# 5. MAIN PROGRAM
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

if __name__ == "__main__":
    main()