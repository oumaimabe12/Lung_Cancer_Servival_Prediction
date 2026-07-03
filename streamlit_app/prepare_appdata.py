import pandas as pd


def prepare_input(
    tumor_size,
    age,
    sex,
    race,
    marital,
    stage,
    grade,
    histology,
    chemotherapy,
    radiation,
    model_columns
):
    """
    Transforme les données saisies par l'utilisateur
    vers les 53 variables attendues par le modèle.
    """

    # ===========================
    # Création du DataFrame
    # ===========================

    data = {
        "Tumor_Size_Clean": [tumor_size],
        "Age_Group": [age],
        "Sex": [sex],
        "Race recode (W, B, AI, API)": [race],
        "Marital status at diagnosis": [marital],
        "Stage_Group": [stage],
        "Grade_Group": [grade],
        "Histology recode - broad groupings": [histology],
        "Chemotherapy_Group": [chemotherapy],
        "Radiation_Group": [radiation]
    }

    df = pd.DataFrame(data)

    # ===========================
    # One-Hot Encoding
    # ===========================

    categorical_columns = [
        "Age_Group",
        "Sex",
        "Race recode (W, B, AI, API)",
        "Marital status at diagnosis",
        "Stage_Group",
        "Grade_Group",
        "Histology recode - broad groupings",
        "Chemotherapy_Group",
        "Radiation_Group"
    ]

    df = pd.get_dummies(
        df,
        columns=categorical_columns,
        drop_first=True
    )

    # ===========================
    # Ajouter les colonnes manquantes
    # ===========================

    for col in model_columns:

        if col not in df.columns:

            df[col] = 0

    # ===========================
    # Même ordre que l'entraînement
    # ===========================

    df = df[model_columns]

    return df