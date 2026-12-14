# Pretrained model provenance

The project rules forbid pretrained models that were fine-tuned on Amazon product data. Before
using any checkpoint we checked its documented training data (model card and paper, 2026-12-10).

| Checkpoint | Used for | Documented training data | Amazon data? |
|---|---|---|---|
| `intfloat/e5-base-v2` | dense retrieval (zero-shot baseline), initialisation of the fine-tuned bi-encoders and of the review-to-review memory encoder | Contrastive pre-training on CCPairs: Reddit (post, comment), StackExchange (question, answer), English Wikipedia, S2ORC scientific papers, Common Crawl and news (title, passage); fine-tuning on MS MARCO passage ranking, Natural Questions and NLI ([Wang et al., 2022](https://arxiv.org/abs/2212.03533), Sec. 3, 4.2, 5.1) | No |
| `intfloat/e5-large-v2` | initialisation of the fine-tuned e5-large bi-encoder (zero-shot comparison) | Same recipe as e5-base-v2 | No |
| `facebook/contriever-msmarco` | dense retrieval (zero-shot comparison) | Unsupervised contrastive pre-training on Wikipedia and CCNet; fine-tuned on MS MARCO ([Izacard et al., 2021](https://arxiv.org/abs/2112.09118)) | No |
| `cross-encoder/ms-marco-MiniLM-L12-v2` | initialisation of the cross-encoder reranker | "trained on the MS Marco Passage Ranking task" (model card) | No |

Amazon datasets appear in the E5 paper only as MTEB *evaluation* tasks, not as training data.

Models deliberately **not** used because their training data includes or may include Amazon data:
`sentence-transformers/all-*` (trained on Amazon QA / Amazon review pairs), GTE, Nomic Embed,
and BGE (the C-Pack paper lists Amazon-Review-Zh in its pre-training data and does not itemise the
English data).

No external LLM API was used.
