import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# ChatGPT (OpenAI) was used as an AI tool, as permitted by the module brief,
# to support some code review and clarification of the rules.

DATA_FILE = Path(__file__).resolve().with_name("adult.csv")
RANDOM_STATE = 42
TEST_SIZE = 0.30
LABELS = ["<=50K", ">50K"]

def manual_rule(row):
    # Earlier full-dataset exploration informed these rules,
    # so their test score may be optimistic.
    if row["education.num"] >= 13 and row["capital.gain"] > 0:
        return ">50K"
    if row["education.num"] >= 14:
        return ">50K"
    return "<=50K"

def prepare_one_r_features(data):
    features = pd.DataFrame(index=data.index)
    features["education"] = data["education.num"].astype(str)
    features["hours_group"] = pd.cut(
        data["hours.per.week"],
        bins=[0, 30, 40, 60, 100],
        labels=["1-30", "31-40", "41-60", "61-100"],
        include_lowest=True,
    ).astype(str)
    features["capital_gain_group"] = data["capital.gain"].gt(0).map(
        {True: "positive", False: "zero"}
    )
    return features

def learn_one_r(features, labels):
    # Find the most common label.
    default_label = labels.value_counts().idxmax()

    best_feature = ""
    best_rules = {}
    best_error = 1

    # Check each feature.
    for feature in features.columns:
        counts = pd.crosstab(features[feature], labels)
        rules = counts.idxmax(axis=1).to_dict()

        predictions = features[feature].map(rules).fillna(default_label)
        error = (predictions != labels).mean()

        # Save this feature if it has fewer mistakes.
        if error < best_error:
            best_error = error
            best_feature = feature
            best_rules = rules

    return best_feature, best_rules, default_label, best_error

def show_results(name, actual, predicted):
    print(f"\n--- {name} ---")
    print(f"Accuracy: {accuracy_score(actual, predicted) * 100:.1f}%")
    print("Confusion matrix (rows = actual; columns = predicted):")
    print(confusion_matrix(actual, predicted, labels=LABELS))
    print(
        classification_report(
            actual,
            predicted,
            labels=LABELS,
            target_names=LABELS,
            zero_division=0,
            digits=2,
        )
    )

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError("Put adult.csv in the same folder as this Python file.")

    data = pd.read_csv(DATA_FILE, na_values=["?"])
    if "income" not in data.columns:
        raise ValueError("The dataset must contain an 'income' column.")

    print("Dataset size:", data.shape)
    print("\nIncome counts:")
    print(data["income"].value_counts())
    print("\nMissing values:")
    missing = data.isna().sum()
    print(missing[missing > 0])
    print("\nExact duplicate rows retained:", data.duplicated().sum())

    X = data.drop(columns=["income"])
    y = data["income"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print("\nTraining records:", len(X_train))
    print("Test records:", len(X_test))
    print("Test income counts:")
    print(y_test.value_counts())

    # System 1: manually written IF-THEN rules.
    manual_predictions = X_test.apply(manual_rule, axis=1)

    # System 2: OneR rules learned from training data only.
    train_features = prepare_one_r_features(X_train)
    test_features = prepare_one_r_features(X_test)
    best_feature, rules, default_label, training_error = learn_one_r(
        train_features, y_train
    )
    print("\nOneR selected feature:", best_feature)
    print(f"OneR training error: {training_error * 100:.1f}%")
    print("Learned IF-THEN rules:")
    for value, label in rules.items():
        print(f"IF {best_feature} = {value}, THEN predict {label}")

    one_r_predictions = test_features[best_feature].map(rules).fillna(default_label)
    baseline_predictions = pd.Series(default_label, index=y_test.index)

    show_results("Manual rules", y_test, manual_predictions)
    show_results("OneR learned rules", y_test, one_r_predictions)
    show_results("Majority-label baseline", y_test, baseline_predictions)

if __name__ == "__main__":
    main()
