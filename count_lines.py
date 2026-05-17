import os

directory = "/gscratch/cardss/nksp2/ecgml"
for root, dirs, files in os.walk(directory):
    for file in files:
        if file.endswith(".csv") or file.endswith(".tsv"):
            filepath = os.path.join(root, file)
            try:
                with open(filepath, 'r') as f:
                    count = sum(1 for _ in f)
                print(f"{count} {filepath}")
            except Exception as e:
                pass
