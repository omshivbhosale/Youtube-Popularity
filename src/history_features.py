"""Features from a channel's own past videos, used by 03_model.ipynb.

Every feature for a video uses only videos from EARLIER quarters of the same channel, whose results
were already known when the video was uploaded. The video's own quarter is never used.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

HISTORY_FEATURES = ["similar_titles_popular", "similar_length_popular", "n_past_videos",
                    "duration_vs_channel", "title_length_vs_channel", "caps_vs_channel"]
N_NEIGHBORS = 15
MIN_PAST_VIDEOS = 5


def title_text(df):
    return df["title"].fillna("") + " " + df["tags"].fillna("").str.replace("|", " ")


def add_history(past, videos):
    """Return `videos` with HISTORY_FEATURES added; missing when a channel has too few past videos."""
    videos = videos.reset_index(drop=True)
    tfidf = TfidfVectorizer(min_df=2, sublinear_tf=True)
    past_words = tfidf.fit_transform(title_text(past))
    words = tfidf.transform(title_text(videos))
    out = pd.DataFrame(np.nan, index=videos.index, columns=HISTORY_FEATURES)

    for (channel, quarter), rows in videos.groupby(["channel_id", "quarter"]).indices.items():
        known = np.where((past["channel_id"] == channel) & (past["quarter"] < quarter))[0]
        if len(known) < MIN_PAST_VIDEOS:
            continue
        history = past.iloc[known]
        popular = history["popular"].to_numpy()

        # How often did the channel's most similar past titles do well? (similarity-weighted)
        similarity = (words[rows] @ past_words[known].T).toarray()
        nearest = np.argsort(-similarity, axis=1)[:, :N_NEIGHBORS]
        weight = np.take_along_axis(similarity, nearest, axis=1) + 1e-6
        out.loc[rows, "similar_titles_popular"] = (
            (weight * popular[nearest]).sum(axis=1) + 0.5) / (weight.sum(axis=1) + 1)

        # How often did its past videos of similar length do well?
        past_len = np.log1p(history["duration_min"].to_numpy())
        new_len = np.log1p(videos["duration_min"].to_numpy()[rows])
        closest = np.argsort(np.abs(new_len[:, None] - past_len[None]), axis=1)[:, :N_NEIGHBORS]
        out.loc[rows, "similar_length_popular"] = popular[closest].mean(axis=1)

        # How unusual is this video for the channel?
        out.loc[rows, "n_past_videos"] = len(known)
        out.loc[rows, "duration_vs_channel"] = new_len - np.median(past_len)
        out.loc[rows, "title_length_vs_channel"] = (
            videos["title_length"].to_numpy()[rows] - history["title_length"].median())
        out.loc[rows, "caps_vs_channel"] = (
            videos["title_caps_ratio"].to_numpy()[rows] - history["title_caps_ratio"].median())
    return videos.join(out)
