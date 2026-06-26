"""
Utility functions used throughout the project.
"""

import time
import joblib
import pandas as pd
from pathlib import Path
from functools import wraps

"""
Create a directory if it does not already exist.
"""

def create_directory(path: Path) -> None:
    path.mkdir(
        parents=True,
        exist_ok=True,
    )

"""
Save an object as a pickle file.
"""

def save_pickle(
    obj,
    filepath: Path,
):
    create_directory(
        filepath.parent
    )
    joblib.dump(
        obj,
        filepath,
    )

"""
Load a pickle file.
"""

def load_pickle(filepath: Path):
    return joblib.load(filepath)

"""
Save dataframe as CSV.
"""

def save_dataframe(
    df: pd.DataFrame,
    filepath: Path,
):
    create_directory(
        filepath.parent
    )
    df.to_csv(
        filepath,
        index=False,
    )

"""
Print formatted section header.
"""

def print_header(title: str):
    print("\n")
    print("=" * 60)
    print(title)
    print("=" * 60)

"""
Print success message.
"""

def print_success(
    message: str,
):
    print(f" {message}")

"""
Measure execution time.
"""

def timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(
            *args,
            **kwargs,
        )
        end = time.time()
        print(
            f"{func.__name__} completed in {end-start:.2f} seconds."
        )

        return result
    return wrapper