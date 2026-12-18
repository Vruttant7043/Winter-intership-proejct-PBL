"""Standalone Python implementation of house-price-prediction.ipynb.

Expects Kaggle's House Prices dataset files (`train.csv` and `test.csv`)
in the same directory as this script (or in `./data/`).
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.special import boxcox1p
from scipy.stats import boxcox_normmax
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import xgboost as xgb

warnings.simplefilter(action="ignore")


def resolve_data_file(filename: str) -> Path:
    """Locate train.csv or test.csv in the project directory or ./data/."""
    base_dir = Path(__file__).parent
    for candidate in (base_dir / filename, base_dir / "data" / filename):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Missing '{filename}'. Place Kaggle's train.csv and test.csv in {base_dir}."
    )


def filling_null(features: pd.DataFrame) -> pd.DataFrame:
    """Impute missing categorical and numerical features."""
    features = features.copy()
    features["Functional"] = features["Functional"].fillna("Typ")

    for col in ("Electrical", "KitchenQual", "Exterior1st", "Exterior2nd", "SaleType"):
        features[col] = features[col].fillna(features[col].mode()[0])

    features["MSZoning"] = features.groupby("MSSubClass")["MSZoning"].transform(
        lambda x: x.fillna(x.mode()[0])
    )
    features["LotFrontage"] = features.groupby("Neighborhood")["LotFrontage"].transform(
        lambda x: x.fillna(x.median())
    )

    cat_features = features.select_dtypes(include="object").columns
    num_features = features.select_dtypes(exclude="object").columns
    features[cat_features] = features[cat_features].fillna("None")
    features[num_features] = features[num_features].fillna(0)
    return features


def new_features(features: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific aggregate and indicator features."""
    features = features.copy()
    features["HasPool"] = (features["PoolArea"] > 0).astype(int)
    features["Has2ndFloor"] = (features["2ndFlrSF"] > 0).astype(int)
    features["HasGarage"] = (features["GarageArea"] > 0).astype(int)
    features["HasBsmt"] = (features["TotalBsmtSF"] > 0).astype(int)
    features["HasFireplace"] = (features["Fireplaces"] > 0).astype(int)

    features["TotalSF"] = (
        features["TotalBsmtSF"] + features["1stFlrSF"] + features["2ndFlrSF"]
    )
    features["Total_Bathrooms"] = (
        features["FullBath"]
        + 0.5 * features["HalfBath"]
        + features["BsmtFullBath"]
        + 0.5 * features["BsmtHalfBath"]
    )
    features["Total_porch_sf"] = (
        features["OpenPorchSF"]
        + features["3SsnPorch"]
        + features["EnclosedPorch"]
        + features["ScreenPorch"]
    )
    features["YearsSinceRemodel"] = (
        features["YrSold"].astype(int) - features["YearRemodAdd"].astype(int)
    )
    return features


def fix_skew(features: pd.DataFrame) -> pd.DataFrame:
    """Apply Box-Cox transformation to highly skewed numerical columns."""
    features = features.copy()
    numerical_columns = features.select_dtypes(exclude="object").columns
    skewed_features = features[numerical_columns].apply(lambda x: x.skew())
    high_skew = skewed_features[abs(skewed_features) > 0.5].index

    for column in high_skew:
        features[column] = boxcox1p(
            features[column], boxcox_normmax(features[column] + 1)
        )
    return features


def evaluate(name: str, model, X_train, y_train, X_test, y_test) -> None:
    """Print train and test RMSE, MSE, and MAE (log-SalePrice scale)."""
    for split_name, X_split, y_split in (
        ("Train", X_train, y_train),
        ("Test", X_test, y_test),
    ):
        pred = model.predict(X_split)
        mse = mean_squared_error(y_split, pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_split, pred)
        print(f"[{name}] {split_name} -> RMSE: {rmse:.6f} | MSE: {mse:.6f} | MAE: {mae:.6f}")


def main() -> None:
    train = pd.read_csv(resolve_data_file("train.csv"))
    test = pd.read_csv(resolve_data_file("test.csv"))

    test_id = test["Id"]
    train = train.drop("Id", axis=1)
    test = test.drop("Id", axis=1)

    # Remove extreme living-area outliers and log-transform SalePrice
    train = train[train["GrLivArea"] < 4500].copy()
    train["SalePrice"] = np.log1p(train["SalePrice"])

    y = train["SalePrice"].reset_index(drop=True)
    features = pd.concat((train.drop("SalePrice", axis=1), test)).reset_index(drop=True)

    # Treat categorical codes stored as numbers as strings
    for col in ("MSSubClass", "MoSold", "YrSold"):
        features[col] = features[col].astype(str)

    # Drop sparse columns (>80% missing in combined dataset)
    features = features.drop(["PoolQC", "MiscFeature", "Alley", "Fence"], axis=1)

    features = filling_null(features)
    features = new_features(features)
    features = fix_skew(features)
    features = pd.get_dummies(features).reset_index(drop=True)

    X = features.iloc[: len(y), :]
    X_submit = features.iloc[len(y) :, :]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0
    )

    lasso = Lasso(alpha=0.1).fit(X_train, y_train)
    ridge = Ridge(alpha=0.1).fit(X_train, y_train)
    xgb_model = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.1).fit(
        X_train, y_train
    )

    evaluate("Lasso", lasso, X_train, y_train, X_test, y_test)
    evaluate("Ridge", ridge, X_train, y_train, X_test, y_test)
    evaluate("XGBRegressor", xgb_model, X_train, y_train, X_test, y_test)

    # Generate final submission using Ridge (lowest test RMSE)
    submission = pd.DataFrame(
        {
            "Id": test_id,
            "SalePrice": np.expm1(ridge.predict(X_submit)),
        }
    )
    out_path = Path(__file__).parent / "result_ridge.csv"
    submission.to_csv(out_path, index=False, header=True)
    print(f"Saved {len(submission)} predictions to {out_path}")


if __name__ == "__main__":
    main()
