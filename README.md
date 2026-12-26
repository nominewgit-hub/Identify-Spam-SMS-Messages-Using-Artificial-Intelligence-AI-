# SMS spam classifier

A Naive Bayes model that decides whether a text message is spam, with a small Streamlit app to try it.

![The app marking a prize message as spam](docs/screenshot.png)

## Results

Measured on 1,032 messages the model had never seen:

| Measure | Result | Meaning |
| --- | --- | --- |
| Accuracy | 98.3% | Share of all messages judged correctly |
| Precision | 98.2% | When it says spam, how often it is right |
| Recall | 87.5% | Share of spam it catches |

It caught 112 of 128 spam messages and wrongly flagged 2 of 904 normal ones. Accuracy alone looks better than it is, because only 12% of the messages are spam.

## How it works

1. **Clean:** lower-case the text, replace links, long numbers and money symbols with shared words, and reduce each word to its stem.
2. **Weigh:** TF-IDF scores the 3,000 most useful words.
3. **Decide:** Multinomial Naive Bayes gives a spam score.

Training and the app both use `spam_filter.py`, so messages are always cleaned the same way.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py        # try the app
python train.py             # repeat the measurements
python -m pytest            # run the tests (needs: pip install pytest)
```

## Files

| Path | Content |
| --- | --- |
| `spam_filter.py` | Text cleaning, data loading and the model |
| `train.py` | Evaluation, saved to `results/metrics.json` |
| `app.py` | Streamlit app |
| `notebooks/exploration.ipynb` | Data exploration and a comparison of 11 classifiers |
| `data/spam.csv` | The dataset |

## Limits

- Misses about 1 in 8 spam messages
- Trained on English messages collected before 2012, so newer scams and other languages are harder for it
- The model score is not a true probability

## Credits

Data: [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Tiago Almeida and José Hidalgo, UCI Machine Learning Repository, CC BY 4.0.
