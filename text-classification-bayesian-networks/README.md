# Text Classification & Bayesian Networks, Made Simple

Companion code for the 13-part beginner series on [mian-basam.github.io](https://mian-basam.github.io).
Every script is self-contained, uses tiny everyday data, and prints numbers you can check by hand.

| # | Script | Article |
|---|---|---|
| 1 | [01_big_picture.py](01_big_picture.py) | [The Big Picture](https://mian-basam.github.io/blog/text-classification-and-bayesian-networks-made-simple/) |
| 2 | [02_bag_of_words.py](02_bag_of_words.py) | [Bag of Words: Turning Text Into Numbers](https://mian-basam.github.io/blog/bag-of-words-turning-text-into-numbers/) |
| 3 | [03_tf_idf.py](03_tf_idf.py) | [TF-IDF Explained](https://mian-basam.github.io/blog/tf-idf-explained-rare-words-matter-more/) |
| 4 | [04_multinomial_naive_bayes.py](04_multinomial_naive_bayes.py) | [Multinomial Naive Bayes Explained Simply](https://mian-basam.github.io/blog/multinomial-naive-bayes-explained/) |
| 5 | [05_why_logs.py](05_why_logs.py) | [Why Naive Bayes Adds Logs](https://mian-basam.github.io/blog/why-naive-bayes-adds-logs-instead-of-multiplying/) |
| 6 | [06_laplace_smoothing.py](06_laplace_smoothing.py) | [Laplace Smoothing and the Zero-Count Problem](https://mian-basam.github.io/blog/laplace-smoothing-and-the-zero-count-problem/) |
| 7 | [07_full_example_by_hand.py](07_full_example_by_hand.py) | [A Full Worked Example by Hand](https://mian-basam.github.io/blog/naive-bayes-full-worked-example-by-hand/) |
| 8 | [08_spam_filter.py](08_spam_filter.py) | [Build a Spam Filter](https://mian-basam.github.io/blog/build-a-spam-filter-with-naive-bayes/) |
| 9 | [09_why_bayesian_networks.py](09_why_bayesian_networks.py) | [Why Bayesian Networks?](https://mian-basam.github.io/blog/why-bayesian-networks/) |
| 10 | [10_dags_cpts_inference.py](10_dags_cpts_inference.py) | [DAGs, CPTs and Inference](https://mian-basam.github.io/blog/bayesian-networks-dags-cpts-and-inference/) |
| 11 | [11_explaining_away.py](11_explaining_away.py) | [Explaining Away](https://mian-basam.github.io/blog/explaining-away-in-bayesian-networks/) |
| 12 | [12_pgmpy_hands_on.py](12_pgmpy_hands_on.py) | [Bayesian Networks in Python With pgmpy](https://mian-basam.github.io/blog/bayesian-networks-in-python-with-pgmpy/) |
| 13 | [13_common_mistakes.py](13_common_mistakes.py) | [6 Common Mistakes](https://mian-basam.github.io/blog/naive-bayes-and-bayesian-networks-common-mistakes/) |

[make_figures.py](make_figures.py) regenerates every chart and diagram used in the articles (into `figures/`).

## Run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt     # pgmpy 1.0+ needs Python 3.10+
python 07_full_example_by_hand.py   # or any other script
python make_figures.py              # optional: rebuild the figures
```

## License

Released under the Mian Basam Ahmad License; see [LICENSE](../LICENSE).
