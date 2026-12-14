from ml_pipeline.data import (
    load_dataset,
    validate_dataset,
    inspect_dataset,
)

def main():
    dataset = load_dataset()

    validated_data = validate_dataset(dataset)

    report = inspect_dataset(validated_data)

    print("Dataset inspection report")
    print("-------------------------")

    for key, value in report.items():
        print(f"{key}: {value}")

if __name__ == "__main__":
    main()    