import pandas as pd
from river import stream

def get_stream(file_path):
    df_sample = pd.read_csv(file_path, nrows=1)
    converters = {col: float for col in df_sample.columns}
    converters['Class'] = int

    return stream.iter_csv(
        file_path,
        target='Class',
        converters=converters
    )
