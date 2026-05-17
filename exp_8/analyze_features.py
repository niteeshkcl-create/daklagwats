import pandas as pd
path = '/gscratch/cardss/nksp2/daklagwats/backup/master_copy/with_embeddings/deident_dev_set_with_embeddings.csv'
df = pd.read_csv(path, nrows=1)
cols = list(df.columns)

# Drop non-predictors
drops = [
    'Patient_ID', 'Deident_ID', 'Run_ID', 'Acquisition_Date', 'Deident_File_Name', 
    'StudyPatientID', 'CardiacArrest1', 'CardiacArrest2', 'CardiacArrestDate', 
    'date_diff', 'Unnamed: 0', 'CardiacArrest1_structured', 'CardiacArrest2_structured',
    'ECG', 'HasO2', 'HasResp', 'HasHW', 'HasBP', 'HasECG', 'HasECGNoPR', 'HasLV'
]

predictors = [c for c in cols if c not in drops]

# Separate latents
latents = [c for c in predictors if c.startswith('latent_')]
clinical = [c for c in predictors if not c.startswith('latent_')]

print(f"Total Predictors: {len(predictors)}")
print(f"Latents: {len(latents)}")
print(f"Clinical/Demographic/Meds: {len(clinical)}")
print("\nClinical Predictors:")
print(clinical)
