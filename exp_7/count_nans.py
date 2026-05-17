import pandas as pd
path = '/gscratch/cardss/nksp2/daklagwats/backup/master_copy/with_embeddings/deident_dev_set_with_embeddings.csv'
df = pd.read_csv(path)
latents = [f"latent_{i}" for i in range(256)]
ecg_metrics = [
    "HeartRateMin", "HeartRateMax", "HeartRateMean",
    "ECG_PRintervalMin", "ECG_PRintervalMax", "ECG_PRintervalMean",
    "ECG_QRSDurationMin", "ECG_QRSDurationMax", "ECG_QRSDurationMean",
    "ECG_QTIntervalMin", "ECG_QTIntervalMax", "ECG_QTIntervalMean",
    "ECG_QTCCalculationMin", "ECG_QTCCalculationMax", "ECG_QTCCalculationMean"
]

latent_nan_count = df[latents].isna().any(axis=1).sum()
ecg_nan_count = df[ecg_metrics].isna().any(axis=1).sum()
both_nan_count = df[latents + ecg_metrics].isna().any(axis=1).sum()

print(f"Total rows: {len(df)}")
print(f"Rows with NaN in latents: {latent_nan_count}")
print(f"Rows with NaN in ECG metrics: {ecg_nan_count}")
print(f"Total rows with any NaN in features: {both_nan_count}")
