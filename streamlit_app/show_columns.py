import pickle

with open("model_columns.pkl", "rb") as f:
    cols = pickle.load(f)

print("Nombre de colonnes :", len(cols))

for c in cols:
    print(c)