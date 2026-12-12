"""MLP model

This model uses an mlp with 2 hidden layers. Both layers are linear regression layers with a ReLU activation layer. Each layer's width can be adjusted, as with all of the other parameters. The overall design is very similar to that of the baseline model that we used earlier. With this model however, we are outputting the actual lineup predictions since we might actually use this model for the final app depending on its performance.
"""

import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

#Pick out the features we want to learn from in the model
FEATURE_COLUMNS = [
    "artist_total_prior_appearances",
    "artist_festival_prior_appearances",
    "artist_other_festival_prior_appearances",
    "years_since_festival_appearance",
    "festival_previous_year_size",
    "artist_appeared_last_year",
    "artist_appearances_last_3_years",
    "artist_years_active",
    "artist_recent_appearance_rate",
    "artist_festival_appearance_rate",
]
#Separate festivals for the output later
FESTIVALS = ["Bass Canyon", "Lost Lands"]
#Column containing the artist identity used for one-hot encoding
ARTIST_COLUMNS = ["artist_alias"]
#Same hyperparameters as baseline
DATA_PATH = "data/processed/features.csv"
TRAIN_END_YEAR = 2024
VALIDATION_YEAR = 2025
TEST_YEAR = 2026
EPOCHS = 100
LEARNING_RATE = 0.0005
#Added layer parameters for performance expermentation
HIDDEN_LAYERS = (16, 8)
SEED = 42
MODEL_OUTPUT = "models/mlp_lineup_model.pt"
METRICS_OUTPUT = "models/mlp_lineup_metrics.json"


class LineupMLP(nn.Module):
    def __init__(self, input_size, hidden_layers=HIDDEN_LAYERS):
        super().__init__()
        layers = []
        previous_size = input_size
        #Sets hidden layers which can be adjusted based on initialization of the model
        for hidden_size in hidden_layers:
            layers.extend([
                nn.Linear(previous_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(p=0.10),
            ])
            previous_size = hidden_size
        #Run layers through sequential layer after all hidden layer outputs
        layers.append(nn.Linear(previous_size, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs).squeeze(1)

#Randomize seed before training
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def features(
    dataframe,
    means=None,
    standard_deviations=None,
    artist_names=None,
):
    #Check for missing columns
    missing_columns = [
        column for column in FEATURE_COLUMNS + ["festival"] + ARTIST_COLUMNS
        if column not in dataframe.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    numeric = dataframe[FEATURE_COLUMNS].astype(float).copy()
    festival = pd.get_dummies(dataframe["festival"], dtype=float)

    for festival_name in FESTIVALS:
        if festival_name not in festival.columns:
            festival[festival_name] = 0.0
    festival = festival[FESTIVALS]

    #Create one column for each artist known during training.  Reindexing
    #ensures validation, test, and prediction data use the same columns.
    if artist_names is None:
        artist_names = sorted(dataframe["artist_alias"].astype(str).unique())
    else:
        artist_names = list(artist_names)

    artists = pd.get_dummies(
        dataframe["artist_alias"].astype(str),
        dtype=float,
    )
    artists = artists.reindex(columns=artist_names, fill_value=0.0)

    #Calculate mean and std for the inputs
    if means is None:
        means = numeric.mean()
    else:
        means = pd.Series(means).reindex(FEATURE_COLUMNS)

    if standard_deviations is None:
        standard_deviations = numeric.std().replace(0, 1)
    else:
        standard_deviations = pd.Series(standard_deviations).reindex(FEATURE_COLUMNS)

    standard_deviations = (standard_deviations.fillna(1).replace(0, 1))


    #Standardize features
    numeric = (numeric - means) / standard_deviations
    values = np.concatenate(
        [numeric.to_numpy(), festival.to_numpy(), artists.to_numpy()],
        axis=1,
    )
    return values.astype(np.float32), means, standard_deviations, artist_names

def calculate_metrics(probabilities, labels):
    #Convert probability values into predictions
    predictions = (probabilities >= 0.5).astype(int)
    labels = labels.astype(int)

    #Set up 4 outcomes of the model
    true_positive = int(((predictions == 1) & (labels == 1)).sum())
    true_negative = int(((predictions == 0) & (labels == 0)).sum())
    false_positive = int(((predictions == 1) & (labels == 0)).sum())
    false_negative = int(((predictions == 0) & (labels == 1)).sum())

     #Calculate performance metrics
    precision = true_positive / max(true_positive + false_positive, 1) #percentage of correct predicted appearances
    recall = true_positive / max(true_positive + false_negative, 1) #percentage of actual appearances found
    f1 = 2 * precision * recall / max(precision + recall, 1e-12) #balance of percision and recall
    accuracy = (true_positive + true_negative) / max(len(labels), 1) #percentage of correct predictions

    #Place results in a dictionary
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
    }

#evaluate model performance
def evaluate(model, inputs, labels):
    model.eval()
    #turn off gradients for eval
    with torch.no_grad():
        probabilities = torch.sigmoid(model(inputs)).cpu().numpy()
    return calculate_metrics(probabilities, labels.cpu().numpy())


def _probabilities(model, values):
    model.eval()
    inputs = torch.tensor(values, dtype=torch.float32)
    with torch.no_grad():
        return torch.sigmoid(model(inputs)).cpu().numpy()

#Returns top artists for one festival as a dataframe
def predict_top_artists(
    model,
    dataframe,
    means,
    standard_deviations,
    artist_names,
    festival,
    top_n=20,
):

    if "artist" in dataframe.columns:
        artist_column = "artist"
    elif "artist_alias" in dataframe.columns:
        artist_column = "artist_alias"
    else:
        raise ValueError(
            "The dataframe must contain either an 'artist' or 'artist_alias' column."
        )

    festival_data = dataframe[dataframe["festival"] == festival].copy()

    if festival_data.empty:
        return pd.DataFrame(
            columns=["artist", "predicted_probability"]
        )

    values, _, _, _ = features(
        festival_data,
        means,
        standard_deviations,
        artist_names,
    )

    festival_data["artist"] = festival_data[artist_column]
    inputs = torch.tensor(values, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        prediction_scores = model(inputs).cpu().numpy()

    festival_data["prediction_score"] = prediction_scores
    #use raw prediction score rather than using sigmoid to differentiate the data more
    festival_data["predicted_probability"] = 1 / (1 + np.exp(-prediction_scores))

    result = festival_data.sort_values(
        "prediction_score",
        ascending=False,
    ).head(top_n)
    return result.reset_index(drop=True)


def predict_lineups(
    model,
    preprocessing,
    data_path=DATA_PATH,
    prediction_year=TEST_YEAR,
    top_n=20,
):

    #Return data frames for each festival from predictions
    data = pd.read_csv(data_path)
    prediction_data = data[data["year"] == prediction_year].copy()
    if prediction_data.empty:
        raise ValueError(f"No rows found for prediction year {prediction_year}.")

    return {
        festival: predict_top_artists(
            model,
            prediction_data,
            preprocessing["numeric_means"],
            preprocessing["numeric_standard_deviations"],
            preprocessing["artist_names"],
            festival,
            top_n,
        )
        for festival in FESTIVALS
    }

def train_mlp_model(
    #Set parameters for training
    data_path=DATA_PATH,
    train_end_year=TRAIN_END_YEAR,
    validation_year=VALIDATION_YEAR,
    test_year=TEST_YEAR,
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    hidden_layers=HIDDEN_LAYERS,
    seed=SEED,
):
    set_seed(seed)

    #Feed csv into dataframe
    data = pd.read_csv(data_path)

    #Set training years for data and prepare test & validation years
    train = data[data["year"] <= train_end_year].copy()
    validation = data[data["year"] == validation_year].copy()
    test = data[data["year"] == test_year].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("The requested train, validation, or test split is empty.")

    #Prepare testing, validation, and training inputs
    train_values, means, standard_deviations, artist_names = features(train)
    validation_values, _, _, _ = features(
        validation,
        means,
        standard_deviations,
        artist_names,
    )
    test_values, _, _, _ = features(
        test,
        means,
        standard_deviations,
        artist_names,
    )

    train_inputs = torch.tensor(train_values)
    validation_inputs = torch.tensor(validation_values)
    test_inputs = torch.tensor(test_values)
    train_labels = torch.tensor(train["appeared"].to_numpy(), dtype=torch.float32)
    validation_labels = torch.tensor(validation["appeared"].to_numpy(), dtype=torch.float32)
    test_labels = torch.tensor(test["appeared"].to_numpy(), dtype=torch.float32)

    #Prepare model for training with all values from features call
    model = LineupMLP(train_inputs.shape[1], hidden_layers=hidden_layers)
    positive_count = train_labels.sum().item()
    negative_count = len(train_labels) - positive_count
    #Changed loss function 
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.0001)
    history = []
    validation_history = []

    #Model training loop
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = loss_function(model(train_inputs), train_labels)
        loss.backward()
        optimizer.step()
        history.append(float(loss.item()))

        #Track validation loss after each training epoch without updating weights
        model.eval()
        with torch.no_grad():
            validation_loss = loss_function(
                model(validation_inputs),
                validation_labels,
            )
        validation_history.append(float(validation_loss.item()))
    #Save preprocessing data
    preprocessing = {
        "numeric_means": means.to_dict(),
        "numeric_standard_deviations": standard_deviations.to_dict(),
        "artist_names": artist_names,
    }

    #Track outputs of the training in a report
    report = {
        "model": "mlp",
        "hidden_layers": list(hidden_layers),
        "train_end": train_end_year,
        "validation_year": validation_year,
        "test_year": test_year,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "split_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "metrics": {
            "train": evaluate(model, train_inputs, train_labels),
            "validation": evaluate(model, validation_inputs, validation_labels),
            "test": evaluate(model, test_inputs, test_labels),
        },
        "final_training_loss": round(history[-1], 6),
        "input_size": train_inputs.shape[1],
        "loss_history": history,
        "validation_loss_history": validation_history,
        **preprocessing,
    }
    return model, report, preprocessing
#This will train the final model with all years including 2026, so that we can predict 2027 lineup
#It is practically identical to the training model above, but I wanted to separate it so that I know that it is training on exactly what I want it to
def train_final_mlp_model(
    data_path=DATA_PATH,
    end_year=2026,
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    hidden_layers=HIDDEN_LAYERS,
    seed=SEED,
):
    set_seed(seed)

    data = pd.read_csv(data_path)
    training_data = data[data["year"] <= end_year].copy()

    if training_data.empty:
        raise ValueError("No training data was found.")

    values, means, standard_deviations, artist_names = features(
        training_data
    )

    inputs = torch.tensor(values, dtype=torch.float32)
    labels = torch.tensor(
        training_data["appeared"].to_numpy(),
        dtype=torch.float32,
    )

    model = LineupMLP(
        inputs.shape[1],
        hidden_layers=hidden_layers,
    )

    loss_function = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.0001,
    )

    loss_history = []

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()

        predictions = model(inputs)
        loss = loss_function(predictions, labels)

        loss.backward()
        optimizer.step()

        loss_history.append(float(loss.item()))

    preprocessing = {
        "numeric_means": means.to_dict(),
        "numeric_standard_deviations": standard_deviations.to_dict(),
        "artist_names": artist_names,
    }

    report = {
        "model": "final_mlp",
        "training_end_year": end_year,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "hidden_layers": list(hidden_layers),
        "input_size": inputs.shape[1],
        "training_rows": len(training_data),
        "final_training_loss": loss_history[-1],
        "loss_history": loss_history,
        **preprocessing,
    }

    return model, report, preprocessing

#Save model weights and preprocessing data for later
def save_model(model, report, path=MODEL_OUTPUT):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": report["input_size"],
            "feature_columns": FEATURE_COLUMNS,
            "artist_names": report["artist_names"],
            "hidden_layers": report["hidden_layers"],
            "numeric_means": report["numeric_means"],
            "numeric_standard_deviations": report["numeric_standard_deviations"],
        },
        output_path,
    )

#Load model for usage in front end
def load_model(path=MODEL_OUTPUT):
    checkpoint = torch.load(path, map_location="cpu")
    model = LineupMLP(checkpoint["input_size"],hidden_layers=tuple(checkpoint["hidden_layers"]),)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    preprocessing = {
        "numeric_means": checkpoint["numeric_means"],
        "numeric_standard_deviations": checkpoint[
            "numeric_standard_deviations"
        ],
        "artist_names": checkpoint["artist_names"],
    }
    return model, preprocessing

def main():
    model, report, _ = train_mlp_model()
    save_model(model, report)
    metrics_path = Path(METRICS_OUTPUT)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()


    