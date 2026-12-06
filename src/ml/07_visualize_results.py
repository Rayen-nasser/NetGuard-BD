
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Create output directory
output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# =====================================
# 1. CONFUSION MATRIX
# =====================================

confusion_matrix = [
    [451723, 257],
    [4603, 106260]
]

plt.figure(figsize=(7, 5))

sns.heatmap(
    confusion_matrix,
    annot=True,
    fmt=",",
    cmap="Blues",
    xticklabels=["Normal", "Attack"],
    yticklabels=["Normal", "Attack"]
)

plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.savefig(
    output_dir / "random_forest_confusion_matrix.png",
    dpi=300
)

plt.show()
plt.close()


# =====================================
# 2. FEATURE IMPORTANCE
# =====================================

features = [
    "Packet Length Std",
    "Packet Length Variance",
    "Max Packet Length",
    "Destination Port",
    "Average Packet Size",
    "Bwd Packet Length Mean",
    "Total Length of Fwd Packets",
    "Bwd Packet Length Std",
    "Fwd Packet Length Max",
    "Subflow Fwd Bytes"
]

importance = [
    0.108406,
    0.107782,
    0.063587,
    0.045188,
    0.044120,
    0.042400,
    0.039109,
    0.036693,
    0.032162,
    0.028498
]

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.title("Random Forest - Top 10 Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig(
    output_dir / "random_forest_feature_importance.png",
    dpi=300
)

plt.show()
plt.close()

print("Visualisations saved successfully!")
print(f"Output directory: {output_dir.resolve()}")
