import os


def to_csv(df, path, **kwargs):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False, **kwargs)
