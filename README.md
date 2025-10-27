# RaSE-KGC: A Relation-Aware Segment Encoding Approach for Knowledge Graph Completion

### Step 1: Install dependencies

```bash
pip install torch transformers loguru
```

### Step 2: Prepare datasets

The `WN18RR` and `FB15k-237` datasets, sourced from [KG-BERT](https://github.com/yao8839836/kg-bert), are already included in this project.

The Wikidata5M dataset is not included due to its large size. To download it, run the following command:

```bash
bash download_wikidata.sh
```

Alternatively, you can manually download [Wikidata5M](https://deepgraphlearning.github.io/project/wikidata5m) from its official website and organize the files using the following directory structure:

```
WNI-KGC
    └─ data
        ├─ FB15k-237
        │    ├─ FB15k_mid2description.txt
        │    ├─ FB15k_mid2name.txt
        │    ├─ test.txt
        │    ├─ train.txt
        │    └─ valid.txt
        ├─ wikidata5m
        │    ├─ wikidata5m_entity.txt
        │    ├─ wikidata5m_relation.txt
        │    ├─ wikidata5m_text.txt
        │    ├─ wikidata5m_transductive_test.txt
        │    ├─ wikidata5m_transductive_train.txt
        │    └─ wikidata5m_transductive_valid.txt
        └─ WN18RR
             ├─ test.txt
             ├─ train.txt
             ├─ valid.txt
             └─ wordnet-mlj12-definitions.txt
```

### Step 3: Train the model

- Train WN18RR:
```bash
python main.py --dataset WN18RR --train-epochs 50 --lr 5e-5
```

- Train FB15k-237:
```bash
python main.py --dataset FB15k-237 --train-epochs 10 --lr 1e-5
```

- Train wikidata5m-trans:
```bash
python main.py --dataset wikidata5m --train-epochs 1 --lr 3e-5
```

Checkpoints and logs are saved to the save folder by default. To specify a different location, use the `--save-path` argument.

To specify the number of sampled neighbors in warm-up phase, use the `--num-neighbors {k}` argument.
