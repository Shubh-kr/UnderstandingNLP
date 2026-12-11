# Understanding NLP

Study notebooks that walk through NLP from the basics: turning text into tensors, word embeddings, a first recurrent network, and the spaCy toolkit behind simple chatbots. Each step is explained in plain language next to the code.

## What's inside

| Notebook | Covers |
|---|---|
| [`Working with Text data.ipynb`](Working%20with%20Text%20data.ipynb) | Word- and character-level one-hot encoding, the hashing trick, Keras `Tokenizer`, learning an `Embedding` layer on IMDB reviews, and loading pretrained GloVe vectors |
| [`1.2. Understanding RNN.ipynb`](1.2.%20Understanding%20RNN.ipynb) | What an RNN is (pseudocode, then a NumPy version), Keras `SimpleRNN` layers and stacking, and sentiment classification on IMDB |
| [`NLP for Chatbots.ipynb`](NLP%20for%20Chatbots.ipynb) | spaCy part-of-speech tagging, lemmatization vs NLTK stemming, named entity recognition, stop words, dependency parsing, noun chunks, similarity and regular expressions |

The Keras notebooks follow the examples in François Chollet's *Deep Learning with Python* (1st edition, chapter 6), rewritten as personal notes.

## Results

All numbers are the saved outputs in the notebooks, on IMDB movie-review sentiment (binary).

| Model | Setup | Validation accuracy |
|---|---|---|
| `Embedding` + `Flatten` + `Dense` | 10,000-word vocabulary, first 20 words of each review | 0.745 after 10 epochs |
| `Embedding` + `SimpleRNN(32)` | first 500 words, 30% validation split | 0.851 at its best (epoch 5), 0.805 after 10 epochs |
| `Embedding` + `Dense`, GloVe 100-d | only 200 training reviews | 0.536 after 10 epochs, 0.529 on the test set |
| Same, embeddings learned from scratch | only 200 training reviews | 0.534 after 10 epochs |

The simple RNN overfits after a few epochs (training accuracy reaches 0.99), which the plot shows. With only 200 training reviews, neither embedding approach does much better than chance.

![SimpleRNN training and validation accuracy](images/rnn_acc.png)

*Training vs validation accuracy for the SimpleRNN, from `1.2. Understanding RNN.ipynb`.*

## How to run

The notebooks were written in 2019 on Python 3.7 with standalone Keras on TensorFlow 1.x and spaCy 2, and `requirements.txt` pins those versions. They will not run unchanged on TensorFlow 2 or spaCy 3.

```bash
git clone https://github.com/Shubh-kr/UnderstandingNLP.git
cd UnderstandingNLP
python3.7 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
jupyter notebook
```

The IMDB data used by `keras.datasets.imdb` downloads itself. The GloVe section of `Working with Text data.ipynb` also needs two downloads, with the paths in cells 28 and 32 changed to where you save them:

- the raw IMDB reviews (`aclImdb`) from <https://ai.stanford.edu/~amaas/data/sentiment/>
- the GloVe 6B vectors (`glove.6B.100d.txt`) from <https://nlp.stanford.edu/projects/glove/>

## Notes

- Cell 38 of `Working with Text data.ipynb` sets `model.layers[0].translate = False`. The Keras attribute is `trainable`, so the GloVe embeddings were not actually frozen in that run.
