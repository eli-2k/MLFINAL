import pandas as pd

# methods to add extra features to the dataset


def add_features(df):
    # use copy of main df
    df = df.copy()

    # total nutrients
    df["NPK_Total"] = df["Nitrogen"] + df["Potassium"] + df["Phosphorous"]

    # differences between nutrients
    df["N_minus_P"] = df["Nitrogen"] - df["Phosphorous"]
    df["N_minus_K"] = df["Nitrogen"] - df["Potassium"]
    df["P_minus_K"] = df["Phosphorous"] - df["Potassium"]

    # ratios between nutrients
    df["N_to_P"] = df["Nitrogen"] / (df["Phosphorous"] + 1)
    df["N_to_K"] = df["Nitrogen"] / (df["Potassium"] + 1)
    df["P_to_K"] = df["Phosphorous"] / (df["Potassium"] + 1)

    # soil and crop as categorical
    df["Soil_Crop"] = df["Soil Type"].astype(str) + "_" + df["Crop Type"].astype(str)

    return df