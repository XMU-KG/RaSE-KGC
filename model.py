import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
from transformers import BertTokenizer

from bert import BertModel


class EncoderDecoder(nn.Module):
    def __init__(self, args, num_relation, num_entities):
        super().__init__()
        self.tokenizer = BertTokenizer.from_pretrained(args.plm_path)
        self.max_seq_len = args.max_seq_len
        self.encoder = BertModel.from_pretrained(args.plm_path)
        self.decoder = BertModel.from_pretrained(args.plm_path, is_decoder=True)
        self.forward_embeddings = self.decoder.get_input_embeddings()
        self.backward_embeddings = deepcopy(self.forward_embeddings)
        if args.num_neighbors:
            self.weight_model = WeightAggr(num_relation, num_entities)
            self.sigma_t = torch.nn.Parameter(torch.tensor(0.), requires_grad=True)
            self.sigma_n = torch.nn.Parameter(torch.tensor(0.), requires_grad=True)
        else:
            self.register_buffer('weight_model', None, persistent=False)
            self.register_buffer('sigma_t', None, persistent=False)
            self.register_buffer('sigma_n', None, persistent=False)

        self.criterion = nn.CrossEntropyLoss()
        self.log_t = torch.nn.Parameter(torch.tensor(1.0 / args.temper).log(), requires_grad=True)
        self.margin = args.margin

    @staticmethod
    def _mean_pooling(hidden_states, attention_mask):
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).to(hidden_states.dtype)
        sum_embeddings = torch.sum(hidden_states * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        output_vector = sum_embeddings / sum_mask
        return F.normalize(output_vector, dim=1)

    def encode(self, text_list):
        tokens = self.tokenizer(text_list, max_length=self.max_seq_len,
                                return_tensors="pt", truncation=True, padding=True)
        tokens = tokens.to(self.log_t.device)
        states = self.encoder(**tokens)
        mask = tokens["attention_mask"]
        features = self._mean_pooling(states, mask)
        return states, features, mask

    def get_norm_weights(self):
        return None if self.weight_model is None else self.weight_model.norm_weights()

    def _decode(self,
                hr_states,
                hr_attention_mask,
                tr_states,
                tr_attention_mask,
                relations):

        tokens = self.tokenizer(relations, max_length=self.max_seq_len, return_token_type_ids=False,
                                return_tensors="pt", truncation=True, padding=True)
        tokens = tokens.to(self.log_t.device)
        mask = tokens["attention_mask"]

        forward_embeddings = self.forward_embeddings(tokens["input_ids"])
        backward_embeddings = self.forward_embeddings(tokens["input_ids"])

        hr_states = self.decoder(
            inputs_embeds=forward_embeddings,
            attention_mask=mask,
            encoder_hidden_states=hr_states,
            encoder_attention_mask=hr_attention_mask
        )
        hr_feature = self._mean_pooling(hr_states, mask)

        tr_states = self.decoder(
            inputs_embeds=backward_embeddings,
            attention_mask=mask,
            encoder_hidden_states=tr_states,
            encoder_attention_mask=tr_attention_mask
        )
        tr_feature = self._mean_pooling(tr_states, mask)

        return hr_feature, tr_feature

    def predict(self,
                ent_states,
                ent_features,
                ent_mask,
                norm_weights,
                heads,
                rels,
                tails,
                relations,
                links,
                forward_mask,
                backward_mask):

        hr_feature, tr_feature = self._decode(ent_states[heads],
                                              ent_mask[heads],
                                              ent_states[tails],
                                              ent_mask[tails],
                                              relations)

        logits_hrt = hr_feature.mm(ent_features.t())
        logits_trh = tr_feature.mm(ent_features.t())
        if norm_weights is not None:
            logits_hrn, logits_trn = [], []
            for i, (h, r, t) in enumerate(zip(heads, rels, tails)):
                weights = norm_weights[r]
                head_features, tail_features = [], []
                for j in range(ent_features.shape[0]):
                    n = list(links[h].union(links[j]))
                    if len(n) > 0:
                        head_features.append(torch.sum(F.softmax(weights[n], dim=-1).unsqueeze(dim=-1) * ent_features[n], dim=0))
                    else:
                        head_features.append(torch.zeros(ent_features.shape[-1], dtype=ent_features.dtype).to(ent_features.device))
                    n = list(links[t].union(links[j]))
                    if len(n) > 0:
                        tail_features.append(torch.sum(F.softmax(weights[n], dim=-1).unsqueeze(dim=-1) * ent_features[n], dim=0))
                    else:
                        tail_features.append(torch.zeros(ent_features.shape[-1], dtype=ent_features.dtype).to(ent_features.device))
                head_features = torch.stack(head_features, dim=0)
                tail_features = torch.stack(tail_features, dim=0)

                logits_hrn.append(hr_feature[[i]].mm(head_features.t()))
                logits_trn.append(tr_feature[[i]].mm(tail_features.t()))
            logits_hrn = torch.cat(logits_hrn, dim=0)
            logits_trn = torch.cat(logits_trn, dim=0)
            logits_hrt = logits_hrt * torch.exp(-self.sigma_t) + logits_hrn * torch.exp(-self.sigma_n)
            logits_trh = logits_trh * torch.exp(-self.sigma_t) + logits_trn * torch.exp(-self.sigma_n)

        a = torch.arange(len(rels)).to(hr_feature.device)
        fr = self._rank(a, logits_hrt, tails, forward_mask)
        br = self._rank(a, logits_trh, heads, backward_mask)
        return fr, br

    def _rank(self, a, logits, labels, mask):
        labels = torch.LongTensor(labels).to(self.log_t.device)
        logits.masked_fill_(mask, -1e6)
        indices = torch.argsort(logits, dim=1, descending=True)
        return torch.argsort(indices, dim=1, descending=False)[a, labels] + 1

    def forward(self,
                entities: list,
                relations: list,
                head_indices: list,
                tail_indices: list,
                batch: list,
                forward_mask: torch.BoolTensor,
                backward_mask: torch.BoolTensor,
                forward_link_mask: torch.BoolTensor,
                backward_link_mask: torch.BoolTensor):

        ent_states, ent_features, ent_mask = self.encode(entities)

        hr_feature, tr_feature = self._decode(ent_states[head_indices],
                                              ent_mask[head_indices],
                                              ent_states[tail_indices],
                                              ent_mask[tail_indices],
                                              relations)

        # compute losses
        logits_hrt = hr_feature.mm(ent_features.t())
        logits_trh = tr_feature.mm(ent_features.t())

        a = torch.arange(hr_feature.shape[0]).to(self.log_t.device)
        head_indices = torch.LongTensor(head_indices).to(self.log_t.device)
        tail_indices = torch.LongTensor(tail_indices).to(self.log_t.device)
        f_loss = self._calc_loss(a, logits_hrt, tail_indices, forward_mask)
        b_loss = self._calc_loss(a, logits_trh, head_indices, backward_mask)
        t_loss = (f_loss + b_loss) / 2

        if self.weight_model is None:
            return t_loss

        n_feature = self.weight_model(ent_features, batch)
        logits_hrn = hr_feature.mm(n_feature.t())
        logits_trn = tr_feature.mm(n_feature.t())
        fn_loss = self._calc_loss(a, logits_hrn, a, forward_link_mask, True)
        bn_loss = self._calc_loss(a, logits_trn, a, backward_link_mask, True)
        n_loss = (fn_loss + bn_loss) / 2

        loss = t_loss * torch.exp(-self.sigma_t) + n_loss * torch.exp(-self.sigma_n) + self.sigma_t + self.sigma_n
        return loss

    def _calc_loss(self, a, logits, labels, mask, bidirectional=False):
        logits[a, labels] -= self.margin
        logits *= self.log_t.exp()
        logits.masked_fill_(mask, -1e4)
        loss = self.criterion(logits, labels)
        if bidirectional:
            loss += self.criterion(logits.t(), labels)
        return loss


class WeightAggr(nn.Module):
    def __init__(self, num_relation, num_entities):
        super().__init__()
        self.aggr_weights = nn.Parameter(torch.ones(num_relation, num_entities), requires_grad=True)
        self.weight_count = nn.Parameter(torch.zeros(num_relation, num_entities),requires_grad=False)

    def norm_weights(self):
        norm_weights = (self.aggr_weights - 1) / torch.clamp(self.weight_count, 1e-6)
        negative_weights = torch.ones_like(norm_weights).to(norm_weights.device) * -1e9
        norm_weights = torch.where(norm_weights > 0, norm_weights, negative_weights)
        return norm_weights + 1

    def forward(self, ent_features, batch):
        aggr_features = []
        for raw_relation, neighbor_indices, raw_neighbors in batch:
            weight = self.aggr_weights[raw_relation, raw_neighbors]
            self.weight_count[raw_relation, raw_neighbors] += 1
            features = ent_features[neighbor_indices]
            aggr_emb = weight.softmax(dim=-1).unsqueeze(dim=-1) * features
            aggr_features.append(aggr_emb.sum(dim=0))
        return torch.stack(aggr_features)
