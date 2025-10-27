import os.path as osp
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict as ddict
import numpy as np
import torch


class IndexDict:
    def __init__(self):
        self.index = 0
        self.obj2id = {}
        self.keys = []

    def __getitem__(self, obj):
        if obj in self.obj2id:
            return self.obj2id[obj]
        self.keys.append(obj)
        self.obj2id[obj] = self.index
        self.index += 1
        return self.index - 1

    def __contains__(self, item):
        return item in self.obj2id

    def __len__(self):
        return len(self.obj2id)


def _read_lines(file_path, separator='\t', num_items=3):
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            s = line.rstrip('\n').split(separator)
            if num_items == -1 or len(s) == num_items:
                yield s


def _truncate(text, max_len):
    return ' '.join(text.split()[:max_len])


def _parse_fb15k237_relation(relation):
    words = []
    for word in relation.replace('./', '/').replace('_', ' ').strip().split('/'):
        if word not in words[-3:]:
            words.append(word)
    words = words[::-1]
    return ' '.join([t for i, t in enumerate(words) if i == 0 or words[i] != words[i - 1]])


def _read_wn18rr_text(data_folder, max_len):
    id2name, id2desc = {}, {}
    for h, w, d in _read_lines(osp.join(data_folder, 'wordnet-mlj12-definitions.txt')):
        name = w.replace('__', '')
        name = ' '.join(name.split('_')[:-2])
        id2name[h] = name
        id2desc[h] = _truncate(d, max_len)
    return id2name, id2desc


def _read_fb15k237_text(data_folder, max_len):
    id2name, id2desc = {}, {}
    for h, t in _read_lines(osp.join(data_folder, 'FB15k_mid2description.txt'), num_items=2):
        id2desc[h] = _truncate(t, max_len)
    for h, t in _read_lines(osp.join(data_folder, 'FB15k_mid2name.txt'), num_items=2):
        id2name[h] = t.replace('_', ' ').strip()
    return id2name, id2desc


def _read_wiki5m_relations(data_folder, max_len):
    id2rel = {}
    for items in _read_lines(osp.join(data_folder, 'wikidata5m_relation.txt'), num_items=-1):
        if len(items) > 1:
            id2rel[items[0]] = _truncate(items[1], max_len)
    return id2rel


def _read_wiki5m_text(data_folder, max_len):
    id2name, id2desc = {}, {}
    for items in _read_lines(osp.join(data_folder, 'wikidata5m_entity.txt'), num_items=-1):
        if len(items) > 1:
            id2name[items[0]] = _truncate(items[1], 10)
    for items in _read_lines(osp.join(data_folder, 'wikidata5m_text.txt'), num_items=-1):
        if len(items) > 1:
            id2desc[items[0]] = _truncate(' '.join(items[1:]), max_len - 10)
    return id2name, id2desc


def load_data(data_path, dataset, max_seq_len):
    data_folder = osp.join(data_path, dataset)
    # read triples
    ent2idx, rel2idx = IndexDict(), IndexDict()
    hr2t, all_hr2t, links = ddict(set), ddict(set), ddict(set)
    data = ddict(list)
    prefix = 'wikidata5m_transductive_' if dataset == 'wikidata5m' else ''
    for split in ['train', 'valid', 'test']:
        for head, rel, tail in _read_lines(osp.join(data_folder, f'{prefix}{split}.txt')):
            h, r, t = ent2idx[head], rel2idx[rel], ent2idx[tail]
            all_hr2t[(h, r)].add(t)
            all_hr2t[(t, - r - 1)].add(h)
            data[split].append((h, r, t))
            if split == 'train':
                hr2t[(h, r)].add(t)
                hr2t[(t, - r - 1)].add(h)
                links[h].add(t)
                links[t].add(h)
    # define parser
    if dataset == 'WN18RR':
        relations = [rel.replace('_', ' ').strip() for rel in rel2idx.keys]
        id2name, id2desc = _read_wn18rr_text(data_folder, max_seq_len)
    elif dataset == 'FB15k-237':
        relations = [_parse_fb15k237_relation(rel) for rel in rel2idx.keys]
        id2name, id2desc = _read_fb15k237_text(data_folder, max_seq_len)
    else:
        key2rel = _read_wiki5m_relations(data_folder, max_seq_len)
        relations = []
        for key in rel2idx.keys:
            relations.append(key2rel.get(key, ''))
        id2name, id2desc = _read_wiki5m_text(data_folder, max_seq_len)
    # post process
    names, descriptions = [], []
    for key in ent2idx.keys:
        names.append(id2name.get(key, ''))
        descriptions.append(id2desc.get(key, ''))

    return data, hr2t, all_hr2t, links, names, descriptions, relations, len(ent2idx), len(rel2idx)


def get_loaders(args):
    data, hr2t, all_hr2t, links, names, descriptions, relations, num_entities, num_relations = load_data(args.data_path, args.dataset, args.max_seq_len)
    entity_sampler = EntitySampler(num_entities, links, names, descriptions, args.max_seq_len, args.append_neighbors)
    entity_loader = DataLoader(entity_sampler, batch_size=args.batch_size * 2, collate_fn=entity_sampler,
                               num_workers=args.num_workers)
    test_sampler = TestSampler(num_entities, links, names, descriptions, args.max_seq_len, args.append_neighbors,
                               data['test'], relations, hr2t)
    test_loader = DataLoader(test_sampler, batch_size=args.batch_size * 2, collate_fn=test_sampler,
                             num_workers=args.num_workers)
    if args.test:
        return entity_loader, test_loader, num_entities, num_relations

    valid_sampler = TestSampler(num_entities, links, names, descriptions, args.max_seq_len, args.append_neighbors,
                               data['valid'], relations, hr2t)
    valid_loader = DataLoader(valid_sampler, batch_size=args.batch_size * 2, collate_fn=valid_sampler,
                              num_workers=args.num_workers)
    train_sampler = TrainSampler(num_entities, links, names, descriptions, args.max_seq_len, args.append_neighbors,
                                 data['train'], relations, hr2t, args.num_neighbors, args.batch_size)
    batch_size = args.batch_size // (args.num_neighbors * 2 + 2) if args.num_neighbors else args.batch_size // 2
    train_loader =  DataLoader(train_sampler, batch_size=batch_size, collate_fn=train_sampler,
                               num_workers=args.num_workers, shuffle=True)
    return entity_loader, test_loader, num_entities, num_relations, valid_loader, train_loader


class BaseSampler(Dataset):
    def __init__(self, data_size, links, names, descriptions, max_seq_len, append_neighbors):
        self.data_size, self.links = data_size, links
        self.names, self.descriptions = names, descriptions
        self.max_seq_len, self.append_neighbors = max_seq_len, append_neighbors

    def __len__(self):
        return self.data_size

    def __getitem__(self, idx):
        return idx

    def _get_text(self, entity_id):
        name, desc = self.names[entity_id], self.descriptions[entity_id]

        if name and desc.lower().startswith(name.lower()):
            desc = desc[len(name):].strip()

        if self.append_neighbors:
            size = len(name.split()) + len(desc.split())
            if size < self.max_seq_len:
                for node_id in self.links.get(entity_id, set()):
                    node_name = self.names[node_id]
                    if node_name:
                        name_size = len(node_name.split())
                        desc += ' ' + node_name
                        size += name_size
                        if size >= self.max_seq_len:
                            break
                desc = desc.strip()

        return f'{name}: {desc}' if desc else name


class EntitySampler(BaseSampler):
    def __init__(self, num_entities, links, names, descriptions, max_seq_len, append_neighbors):
        super().__init__(num_entities, links, names, descriptions, max_seq_len, append_neighbors)

    def __call__(self, indices):
        return [self._get_text(i) for i in indices]


class TestSampler(BaseSampler):
    def __init__(self, num_entities, links, names, descriptions, max_seq_len, append_neighbors, triples, relations, hr2t):
        super().__init__(len(triples), links, names, descriptions, max_seq_len, append_neighbors)
        self.num_entities, self.relations = num_entities, relations
        self.triples, self.hr2t = triples, hr2t

    def __call__(self, indices):
        size = len(indices)
        heads, rels, tails, relations = [], [], [], []
        forward_mask = torch.zeros(size, self.num_entities, dtype=torch.bool)
        backward_mask = torch.zeros(size, self.num_entities, dtype=torch.bool)

        for i, idx in enumerate(indices):
            h, r, t = self.triples[idx]
            heads.append(h)
            rels.append(r)
            tails.append(t)
            relations.append(self.relations[r])
            forward_mask[i, list(self.hr2t[(h, r)])] = True
            forward_mask[i, t] = False
            backward_mask[i, list(self.hr2t[(t, -r - 1)])] = True
            backward_mask[i, h] = False

        return {
            "heads": heads,
            "rels": rels,
            "tails": tails,
            "relations": relations,
            "links": self.links,
            "forward_mask": forward_mask,
            "backward_mask": backward_mask
        }


class TrainSampler(BaseSampler):
    def __init__(self, num_entities, links, names, descriptions, max_seq_len, append_neighbors, triples, relations,
                 hr2t, num_neighbors, batch_size):
        super().__init__(len(triples), links, names, descriptions, max_seq_len, append_neighbors)
        self.num_entities, self.relations = num_entities, relations
        self.triples, self.hr2t, self.num_neighbors, self.batch_size = triples, hr2t, num_neighbors, batch_size

    def __call__(self, indices):
        size = len(indices)
        head_indices, tail_indices, relations = [], [], []
        links, candidates = [[] for _ in range(size)], []
        id2idx = IndexDict()
        for i, idx in enumerate(indices):
            h, r, t = self.triples[idx]
            head_indices.append(id2idx[h])
            tail_indices.append(id2idx[t])
            relations.append(self.relations[r])
            if self.num_neighbors:
                neighbors = self.links[h].union(self.links[t])
                neighbors.discard(h)
                neighbors.discard(t)
                if len(neighbors) > self.num_neighbors:
                    candidates.append((i, neighbors))
                else:
                    for k in neighbors:
                        links[i].append((id2idx[k], k))

        if self.num_neighbors:
            # collect entities by usage count
            cnt = ddict(list)
            for i, n in candidates:
                keys = []
                for k in n:
                    if k in id2idx:
                        links[i].append((id2idx[k], k))
                        if len(links[i]) >= self.num_neighbors:
                            keys = None
                            break
                    else:
                        keys.append(k)
                if keys is not None:
                    for k in keys:
                        cnt[k].append(i)
            cnt = [(k, v) for k, v in cnt.items()]
            cnt.sort(key=lambda x: len(x[1]), reverse=True)
            # prioritize adding entities with high usage counts
            for k, v in cnt:
                for i in v:
                    if len(links[i]) < self.num_neighbors:
                        links[i].append((id2idx[k], k))
        # randomly add entities to the batch size
        if len(id2idx) < self.batch_size:
            offset = np.random.randint(self.num_entities)
            for i in range(self.num_entities):
                if id2idx[(i + offset) % self.num_entities] >= self.batch_size:
                    break
        # build batch mask
        forward_mask = torch.zeros(size, len(id2idx), dtype=torch.bool)
        backward_mask = torch.zeros(size, len(id2idx), dtype=torch.bool)
        forward_link_mask = torch.zeros(size, size, dtype=torch.bool)
        backward_link_mask = torch.zeros(size, size, dtype=torch.bool)
        batch = []
        for i, row in enumerate(indices):
            h, r, t = self.triples[row]
            heads = self.hr2t[(t, - r - 1)]
            tails = self.hr2t[(h, r)]
            for j, col in enumerate(id2idx.keys):
                if col != t and col in tails:
                    forward_mask[i, j] = True
                if col != h and col in heads:
                    backward_mask[i, j] = True

            if self.num_neighbors:
                n, rn = _decompose_list(links[i])
                batch.append((r, n, rn))
                for j, col in enumerate(indices):
                    if i == j:
                        continue
                    h_, _, t_ = self.triples[col]
                    if t_ in tails:
                        forward_link_mask[i, j] = True
                    if h_ in heads:
                        backward_link_mask[i, j] = True

        entities = [self._get_text(i) for i in id2idx.keys]

        return {
            "entities": entities,
            "relations": relations,
            "head_indices": head_indices,
            "tail_indices": tail_indices,
            "batch": batch,
            "forward_mask": forward_mask,
            "backward_mask": backward_mask,
            "forward_link_mask": forward_link_mask,
            "backward_link_mask": backward_link_mask
        }


def _decompose_list(tuple_list):
    a, b = [], []
    for i, j in tuple_list:
        a.append(i)
        b.append(j)
    return a, b
