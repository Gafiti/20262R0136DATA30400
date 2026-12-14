"""Category signals from the 500-leaf taxonomy.

Two classifiers predict a distribution over the leaf categories: one from the reviews of an
instance, one from a product's metadata. Their agreement sum_c P(c | reviews) * P(c | product)
tells whether a candidate product is the right *kind* of product for the reviews.

Only products of the training split carry category labels; dev / ltr products are treated as
unlabelled (like test products), so the product classifier never sees their labels.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data import product_text, review_texts


class CategoryModel:
    """Two TF-IDF + logistic regression classifiers over the 500 leaf categories.

    - review model: joined reviews of an instance -> P(category | reviews)
    - product model: product metadata -> P(category | product)
    """

    def __init__(self, taxonomy, C=10.0, max_features=50_000):
        self.taxonomy = list(taxonomy)
        self.label_of = {path: idx for idx, path in enumerate(self.taxonomy)}
        self.C = C                                                          # weak regularisation, many classes
        self.max_features = max_features                                    # caps RAM (200k features needed ~19 GB)

    def _fit(self, texts, labels):
        # TF-IDF settings:
        #  - sublinear tf (long review texts repeat words)
        #  - unigrams + bigrams (phrases like "phone case")
        vectorizer = TfidfVectorizer(
            sublinear_tf=True, min_df=2, ngram_range=(1, 2), max_features=self.max_features,
            stop_words="english", dtype=np.float32,
        )
        x = vectorizer.fit_transform(texts)
        clf = LogisticRegression(C=self.C, max_iter=300)
        clf.fit(x, labels)
        return vectorizer, clf

    def _predict(self, model, texts):
        vectorizer, clf = model
        probs = np.zeros((len(texts), len(self.taxonomy)), dtype=np.float32)
        probs[:, clf.classes_] = clf.predict_proba(vectorizer.transform(texts))   # unseen classes stay 0
        return probs

    def fit(self, data, train_instances):
        labels = np.array([self.label_of[inst["category_path"]] for inst in train_instances])
        review_docs = [" ".join(review_texts(inst)) for inst in train_instances]
        product_docs = [product_text(data.catalog[data.item_index[inst["item_id"]]]) for inst in train_instances]
        self.review_model = self._fit(review_docs, labels)
        self.product_model = self._fit(product_docs, labels)
        return self

    def review_probs(self, instances):
        return self._predict(self.review_model, [" ".join(review_texts(inst)) for inst in instances])

    def product_probs(self, catalog):
        return self._predict(self.product_model, [product_text(item) for item in catalog])


def agreement(review_probs, product_probs, item_idx, chunk=256):
    """Category agreement for every (instance, candidate) pair: item_idx has shape [n, k]."""
    out = np.zeros(item_idx.shape, dtype=np.float32)
    for start in range(0, len(item_idx), chunk):
        stop = start + chunk
        cand = product_probs[item_idx[start:stop]].astype(np.float32)                 # -> n, k, num_categories
        out[start:stop] = np.einsum("nc,nkc->nk", review_probs[start:stop].astype(np.float32), cand)
    return out
