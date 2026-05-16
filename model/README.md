Model artifacts are generated automatically when the Streamlit app trains:

- `trained_model.pkl`
- `scaler.pkl`
- `similarity_matrix.pkl`

They are not committed as static binaries because they depend on the active `data/dataset.csv`.
