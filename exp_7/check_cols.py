import pandas as pd
for path in [
    '/gscratch/cardss/nksp2/daklagwats/backup/master_copy/with_embeddings/deident_dev_set_with_embeddings.csv',
    '/gscratch/cardss/nksp2/daklagwats/backup/master_copy/with_embeddings/deident_temporal_val_with_embeddings.csv'
]:
    print(f"\nChecking: {path}")
    df = pd.read_csv(path, nrows=1)
    print(list(df.columns))
    if 'y_true' in df.columns:
        print("FOUND y_true")
    else:
        print("MISSING y_true")
        arrest_cols = [c for c in df.columns if 'arrest' in c.lower()]
        print(f"Possible label columns: {arrest_cols}")
