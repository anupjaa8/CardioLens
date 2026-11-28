import pandas as pd
import pytest

from cardio_dashboard.data import FEATURES, load_dataset, prepare_prediction_data
from cardio_dashboard.model import train_model


def valid_record(record_id: int = 1, **overrides) -> dict:
    record = {
        "id": record_id,
        "age": 45 * 365,
        "gender": 1,
        "height": 165,
        "weight": 65.0,
        "ap_hi": 120,
        "ap_lo": 80,
        "cholesterol": 1,
        "gluc": 1,
        "smoke": 0,
        "alco": 0,
        "active": 1,
        "cardio": 0,
    }
    record.update(overrides)
    return record


def test_load_dataset_parses_source_csv_and_filters_invalid_pressure(tmp_path):
    source = pd.DataFrame(
        [
            valid_record(1),
            valid_record(2, ap_hi=70),
            valid_record(3, ap_hi=100, ap_lo=110),
        ]
    )
    path = tmp_path / "cardio.csv"
    source.to_csv(path, sep=";", index=False)

    result = load_dataset(path)

    assert result["id"].tolist() == [1]
    assert result.loc[0, "age_years"] == pytest.approx(45 * 365 / 365.25)
    assert result.loc[0, "bmi"] == pytest.approx(65 / 1.65**2)


def test_load_dataset_reports_missing_source_columns(tmp_path):
    path = tmp_path / "incomplete.csv"
    pd.DataFrame({"id": [1], "cardio": [0]}).to_csv(path, sep=";", index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(path)


def test_train_model_produces_two_class_probabilities():
    rows = []
    for index in range(100):
        record = valid_record(
            index,
            age=30 * 365 + index * 100,
            height=150 + index % 40,
            weight=50 + index % 60,
            ap_hi=100 + index % 60,
            cardio=index % 2,
        )
        rows.append(record)
    frame = pd.DataFrame(rows)
    frame["age_years"] = frame["age"] / 365.25
    frame["bmi"] = frame["weight"] / (frame["height"] / 100) ** 2

    trained = train_model(frame)

    assert list(trained.x_test.columns) == FEATURES
    assert len(trained.y_test) == 20
    assert trained.evaluation_model.predict_proba(trained.x_test.iloc[:3]).shape == (3, 2)
    assert trained.model.predict_proba(trained.x_test.iloc[:3]).shape == (3, 2)


def test_prepare_prediction_data_converts_kaggle_source_columns():
    record = valid_record(42)
    record.pop("cardio")
    features, identifiers, rejected_count = prepare_prediction_data(pd.DataFrame([record]))

    assert identifiers.tolist() == [42]
    assert rejected_count == 0
    assert features.loc[0, "age_years"] == pytest.approx(record["age"] / 365.25)
    assert features.loc[0, "bmi"] == pytest.approx(
        record["weight"] / (record["height"] / 100) ** 2
    )


def test_prepare_prediction_data_accepts_model_features_and_excludes_invalid_rows():
    record = {
        "age_years": 45,
        "gender": 1,
        "bmi": 23.9,
        "ap_hi": 120,
        "ap_lo": 80,
        "cholesterol": 1,
        "gluc": 1,
        "smoke": 0,
        "alco": 0,
        "active": 1,
    }

    features, identifiers, rejected_count = prepare_prediction_data(
        pd.DataFrame(
            [
                {**record, "id": 7},
                {**record, "id": 8, "ap_hi": 70},
                {**record, "id": 7},
            ]
        )
    )

    assert list(features.columns) == FEATURES
    assert identifiers.tolist() == [7]
    assert rejected_count == 2
    with pytest.raises(ValueError, match="No valid records"):
        prepare_prediction_data(pd.DataFrame([{**record, "ap_hi": 70}]))
