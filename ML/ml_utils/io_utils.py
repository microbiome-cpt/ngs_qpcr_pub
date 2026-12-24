from pathlib import Path
from typing import Union, Optional

import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_data(path: Union[str, Path], *, verbose: bool = True) -> pd.DataFrame:
    p = str(path)
    seps = [",", ";", "\t", "|"]
    encs = ["utf-8", "utf-8-sig", "cp1251", "latin1"]

    last_err: Optional[Exception] = None

    def _cleanup(df: pd.DataFrame) -> pd.DataFrame:
        df.columns = [str(c).strip() for c in df.columns]
        drop_cols = [c for c in df.columns if c.startswith("Unnamed")]
        if drop_cols:
            df = df.drop(columns=drop_cols, errors="ignore")
        return df

    for enc in encs:
        for sep in seps:
            try:
                df = pd.read_csv(p, sep=sep, encoding=enc,
                                 engine="c" if sep == ";" else "python",
                                 decimal="," if sep == ";" else ".")
                if df.shape[1] >= 2:
                    if verbose:
                        print(
                            f"[load_data] enc='{enc}', sep='{sep}', cols={df.shape[1]}"
                        )
                    return _cleanup(df)
            except Exception as e:
                last_err = e
                continue

    try:
        if verbose:
            print(
                "[load_data] fallback: encoding='cp1251', sep=None (auto), "
                "errors='replace', on_bad_lines='skip'"
            )
        df = pd.read_csv(
            p,
            sep=None,
            engine="python",
            encoding="cp1251",
            encoding_errors="replace",
            on_bad_lines="skip",
        )
        return _cleanup(df)
    except Exception as e:
        raise last_err or e


def patient_groups(df: pd.DataFrame, id_col: str):
    """Resolve study PCR extraction IDs without changing the original sample IDs."""
    ids = df[id_col].astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any():
        raise ValueError(f"Missing identifiers in {id_col}")
    if id_col in {"Name", "Sample"} and (
        ids.str.match(r"^MHF-\d+-").any()
        or any(c.startswith("PCR_") for c in df.columns)
    ):
        path = Path(__file__).resolve().parents[2] / "datasets" / "df.pcr.meta.csv"
        meta = pd.read_csv(path, sep=";", dtype=str, usecols=["Sample", "Name"])
        mapping = meta.set_index("Sample", verify_integrity=True)["Name"]
        patients = ids.map(mapping).where(~ids.isin(mapping.values), ids)
        if patients.isna().any():
            raise ValueError(f"Unmapped PCR identifiers: {ids[patients.isna()].head().tolist()}")
        ids = patients
    return ids.to_numpy(dtype=str)


SEX_COLUMNS = ("Sex", "Пол", "Sex_enc")


def ensure_sex_encoded(df):
    sex_col = None
    for cand in SEX_COLUMNS[:-1]:
        if cand in df.columns:
            sex_col = cand
            break
    
    if "Sex_enc" not in df.columns and sex_col is not None:
        sex_mapping = {
            "male": 1, "m": 1, "м": 1, "муж": 1,
            "female": 0, "f": 0, "ж": 0, "жен": 0,
        }
        
        s = (
            df[sex_col]
            .astype(str)
            .str.lower()
            .map(sex_mapping)
        )
        
        df["Sex_enc"] = pd.to_numeric(s, errors="coerce").fillna(0).astype(int)
    
    return df


def encode_target(df: pd.DataFrame, target_col: str):
    resolved = target_col
    if (
        resolved not in df.columns
        and target_col == "Disease"
        and "Заболевание" in df.columns
    ):
        resolved = "Заболевание"
    if resolved not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")
    y_raw = df[resolved].astype(str)
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    return y, le, resolved


def select_feature_blocks(
    df: pd.DataFrame, target_col: str, id_col: str, exclude_cols: list,
    include_covariates=(),
):
    # Resolve exclusions before deriving features. Keep identifiers for splitting
    # and reporting even when they are explicitly excluded from training.
    reserved = {target_col, id_col}
    excl = set(exclude_cols or []) | reserved
    requested = set(include_covariates or ())
    if "all" not in requested:
        excl.update({"Age", "BMI"} - requested)
        if requested.isdisjoint(SEX_COLUMNS):
            excl.update(SEX_COLUMNS)
    if excl.intersection(SEX_COLUMNS):
        excl.update(SEX_COLUMNS)
    drop_cols = [c for c in df.columns if c not in reserved
                 and (c in excl or c.startswith("Unnamed"))]
    if drop_cols:
        df.drop(columns=drop_cols, inplace=True, errors="ignore")

    if not excl.intersection(SEX_COLUMNS):
        ensure_sex_encoded(df)
    exclude = excl.union(SEX_COLUMNS)
    covs = [c for c in ["Sex_enc", "Age", "BMI"] if c in df.columns and c not in excl]

    micro_cols = []
    for c in df.columns:
        if c in exclude or c in covs:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            micro_cols.append(c)
        else:
            try:
                df[c] = pd.to_numeric(df[c], errors="raise")
                micro_cols.append(c)
            except Exception:
                pass

    if len(micro_cols) == 0:
        raise ValueError(
            "No microbiome numeric signatures were found after exclusions."
        )
    return micro_cols, covs
