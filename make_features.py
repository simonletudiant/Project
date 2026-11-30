def make_features(df, cutoff):
    """
    A function to transform the X vector where it has one line per action to one line per user.
    """
    cutoff = pd.Timestamp(cutoff)

    # retirer les lignes sans utilisateur (Login, Register… présents dans le test)
    df = df[df["userId"].notna() & (df["userId"] != "")]
    df_sorted = df.sort_values("time", kind="stable")

    feats = pd.crosstab(df["userId"], df["page"], normalize="index")

    feats["gender"] = (
        df[["gender", "userId"]]
        .groupby("userId")
        .first()["gender"]
        .map({"M": 0, "F": 1})
    )
    feats["last_level"] = (
        df_sorted[["level", "userId"]]
        .groupby("userId")
        .last()["level"]
        .map({"free": 0, "paid": 1})
    )

    prev_level = df_sorted.groupby("userId")["level"].shift()
    df_sorted = df_sorted.assign(
        up=(prev_level == "free") & (df_sorted["level"] == "paid"),
        down=(prev_level == "paid") & (df_sorted["level"] == "free"),
    )
    feats["upgraded"] = (
        df_sorted[["up", "userId"]].groupby("userId").any()["up"].astype(int)
    )
    feats["downgraded"] = (
        df_sorted[["down", "userId"]].groupby("userId").any()["down"].astype(int)
    )

    feats["total_length"] = (
        df[["length", "userId"]].groupby("userId").sum()["length"] / 3600
    )
    feats["nb_songs"] = df[["song", "userId"]].groupby("userId").nunique()["song"]
    feats["nb_artists"] = df[["artist", "userId"]].groupby("userId").nunique()["artist"]

    dates = (
        df[["time", "registration", "userId"]]
        .groupby("userId")
        .agg({"time": "max", "registration": "first"})
    )
    feats["days_since_registration"] = (dates["time"] - dates["registration"]).dt.days

    feats["nb_sessions"] = (
        df[["sessionId", "userId"]].groupby("userId").nunique()["sessionId"]
    )
    feats["days_since_last_action"] = (
        cutoff - df.groupby("userId")["time"].max()
    ).dt.days
    return feats
