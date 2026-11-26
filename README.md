# Neural Network SMS Text Classifier

An SMS spam classification project from the freeCodeCamp Machine Learning with Python curriculum. The original notebook trains a recurrent neural network to classify messages as spam or ham.

## Problem and objective

Classify a text message as spam or ham and satisfy the freeCodeCamp challenge's prediction checks.

## Data

The notebook downloads the training and validation TSV files from the freeCodeCamp project-data URL. The datasets are not included in this repository.

## Model and implementation

The notebook tokenizes messages (vocabulary capped at 10,000 words), pads sequences to a maximum length of 100, and trains a Keras model with an embedding layer, two stacked bidirectional LSTM layers, dropout, and dense output layers. It includes early stopping, validation evaluation, a `predict_message` helper, and the original challenge test function.

## Results

Measured by actually executing the notebook end-to-end:

- Training set: 4,179 messages (3,619 ham / 560 spam); validation set: 1,392 messages (1,205 ham / 187 spam); vocabulary size 7,693.
- **Validation accuracy: 98.78%**, validation loss: 0.0507.
- All 7 of the challenge's test messages were classified correctly (`predict_message` + the official `test_predictions()` check).
- The notebook's own check prints **"You passed the challenge. Great job!"**

## Run

Install the packages below and open SMS_Spam_Classifier.ipynb in Jupyter or Google Colab. Run cells in order. The data-download cells use wget.

## Dependencies

See requirements.txt. Package versions have not been pinned.

## References

- freeCodeCamp Machine Learning with Python: https://www.freecodecamp.org/learn/machine-learning-with-python/
- Original project data: https://cdn.freecodecamp.org/project-data/sms/

## Future improvements

Tune the decision threshold on a validation set, report precision and recall, and package tokenizer and model preprocessing for repeatable inference.
