# Wub and Bass - Music Festival Lineup Predictor

## Abstract

This is a machine learning focused project that predicts the upcoming artists to perform at various music festivals within the U.S. It uses a one-layer linear logistic regression model as a baseline and an adjustable multi-layer perceptron(MLP) model as its primary prediction model. 

## The Idea
As an avid festival goer, I am always on the lookout to travel around the country to see all of my favorite artists and attend all of the special events that every state holds. The problem with this enthusiasm is that traveling can be incredibly expensive, and with the current economy, it is even more important to plan ahead. This project is an attempt at solving this problem by taking in all historical lineups and feeding them into a model that will predict who is most likely to perform at the future festivals, so that enthusiasts like myself can get a jump on festival planning.Because the music festival industry is so vast in its variety, I decided to focus on festivals that feature Electronic Dance Music specifically. 

## Dataset

## Architecture

## Training

## Development Problems
The model was saturating the results too much so I needed to add a learning rate decay and make the overall hyperparameters less aggressive
originally tuned w/ 600 epochs and hidden layers of (32, 16) but it was oversaturating predictions

Because there are so many identical rows, the mlp is struggling to differentiate artists from each other, leading to every artist being predicted at the same probability
Even if the validation accuracy went up, that would be because of the number of artists overlapping every year of the festival

Solution attempt: Create more features so that the number of identical rows goes down (did not work)

Stop using sigmoid and just use the raw probability data
Data is oversaturated

Next solution attempt:


## Evaluation

## Results

## Limitations

## How to run it