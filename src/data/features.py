"""Feature Engineering

Create a new csv with metrics on past appearances and negative examples for model training"""

import pandas as pd


def create_historical_features(input_path, output_path):
    df = pd.read_csv(input_path)
    feature_rows = []

    #Pick out festivals available (will be more useful with more festivals in the database)
    festivals = df["festival"].unique()
    #Mark out the available years in the data
    years = sorted(df["year"].unique())

    for festival in festivals:
        for year in years:
            #Do not include previous years for negative examples
            previous_rows = df[df["year"] < year]

            #Set of artists who have already performed in prior years
            previous_artists = set(
                previous_rows["artist_alias"]
            )

            #Show artists who appeared in the current year
            current_artists = set(
                df[
                    (df["festival"] == festival) &
                    (df["year"] == year)
                ]["artist_alias"]
            )

            #List of possible artists available for negative examples
            candidate_artists = previous_artists.union(current_artists)

            previous_year_rows = df[
                (df["festival"] == festival)
                & (df["year"] == year - 1)
            ]

            #Use only festival years that actually have historical data
            prior_festival_years = [
                prior_year
                for prior_year in years
                if prior_year < year
                and not df[
                    (df["festival"] == festival)
                    & (df["year"] == prior_year)
                ].empty
            ]

            recent_festival_years = [
                prior_year
                for prior_year in prior_festival_years
                if year - 3 <= prior_year < year
            ]

            for artist in candidate_artists:
                #How many times have they appeared
                artist_history = previous_rows[
                    previous_rows["artist_alias"] == artist
                ]

                #How many times have they appeared at that specific festival
                festival_history = artist_history[
                    artist_history["festival"] == festival
                ]

                #How many times they appeared at other festivals
                other_festival_history = artist_history[
                    artist_history["festival"] != festival
                ]

                if not festival_history.empty:
                    last_appearance_year = festival_history["year"].max()
                    years_since_appearance = year - last_appearance_year
                else:
                    years_since_appearance = -1

                #Added features to help distinguish artists with similar histories
                recent_festival_history = festival_history[
                    festival_history["year"].isin(recent_festival_years)
                ]

                #Mark whether the artist appeared in the current year
                appeared = int(artist in current_artists)

                #Add each row into the feature rows data frame
                feature_rows.append({
                    "festival": festival,
                    "year": year,
                    "artist_alias": artist,

                    "artist_total_prior_appearances": len(
                        artist_history
                    ),

                    "artist_festival_prior_appearances": len(
                        festival_history
                    ),

                    "artist_other_festival_prior_appearances": len(
                        other_festival_history
                    ),

                    "years_since_festival_appearance":
                        years_since_appearance,

                    "festival_previous_year_size": len(
                        previous_year_rows
                    ),

                    #New historical features
                    "artist_appeared_last_year": int(
                        artist in set(previous_year_rows["artist_alias"])
                    ),

                    "artist_appearances_last_3_years": len(
                        recent_festival_history
                    ),

                    "artist_years_active": artist_history["year"].nunique(),

                    "artist_recent_appearance_rate": len(
                        recent_festival_history
                    ) / max(len(recent_festival_years), 1),

                    "artist_festival_appearance_rate": len(
                        festival_history
                    ) / max(len(prior_festival_years), 1),

                    "appeared": appeared,
                })

    features = pd.DataFrame(feature_rows)
    features = features.sort_values(
        by=["festival", "year", "artist_alias"]
    )
    #Save final features data frame to the processed data folder
    features.to_csv(output_path, index=False)
    return features

#create predictions for 2027
def create_prediction_features(input_path, output_path, prediction_year=2027):
    df = pd.read_csv(input_path)

    feature_rows = []
    festivals = sorted(df["festival"].unique())
    candidates = sorted(df["artist_alias"].unique())

    for festival in festivals:
        previous_rows = df[df["year"] < prediction_year]

        previous_year_rows = df[
            (df["festival"] == festival)
            & (df["year"] == prediction_year - 1)
        ]

        prior_festival_years = sorted(
            df[
                (df["festival"] == festival)
                & (df["year"] < prediction_year)
            ]["year"].unique()
        )

        recent_festival_years = [
            year for year in prior_festival_years
            if prediction_year - 3 <= year < prediction_year
        ]
        #add all artists to the candidate pool for 2027
        for artist in candidates:
            artist_history = previous_rows[
                previous_rows["artist_alias"] == artist
            ]

            festival_history = artist_history[
                artist_history["festival"] == festival
            ]

            other_festival_history = artist_history[
                artist_history["festival"] != festival
            ]

            if festival_history.empty:
                years_since_appearance = -1
            else:
                last_year = festival_history["year"].max()
                years_since_appearance = prediction_year - last_year

            recent_history = festival_history[
                festival_history["year"].isin(recent_festival_years)
            ]

            feature_rows.append({
                "festival": festival,
                "year": prediction_year,
                "artist_alias": artist,

                "artist_total_prior_appearances": len(artist_history),
                "artist_festival_prior_appearances": len(festival_history),
                "artist_other_festival_prior_appearances": len(
                    other_festival_history
                ),
                "years_since_festival_appearance": years_since_appearance,
                "festival_previous_year_size": len(previous_year_rows),

                "artist_appeared_last_year": int(
                    artist in set(previous_year_rows["artist_alias"])
                ),

                "artist_appearances_last_3_years": len(recent_history),
                "artist_years_active": artist_history["year"].nunique(),

                "artist_recent_appearance_rate": len(recent_history)
                / max(len(recent_festival_years), 1),

                "artist_festival_appearance_rate": len(festival_history)
                / max(len(prior_festival_years), 1),
            })

    prediction_features = pd.DataFrame(feature_rows)
    prediction_features.to_csv(output_path, index=False)

    return prediction_features

if __name__ == "__main__":
    create_historical_features(
        "data/processed/lineups_clean.csv",
        "data/processed/features.csv",
    )