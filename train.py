import os
import os.path as osp
import json
import torch
from torch.optim import AdamW
from torch.amp import GradScaler, autocast
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup
from datetime import datetime
from loguru import logger

from data import get_loaders
from model import EncoderDecoder


class Trainer:
    def __init__(self, args):
        self.args = args
        self.hits = [1, 3, 10]
        x = get_loaders(args)
        self.entity_loader, self.test_loader, num_entities, num_relations = x[:4]
        self.save_path = None
        if not self.args.test:
            time = datetime.now().strftime('%Y%m%d-%H%M%S')
            self.save_path = osp.join(args.save_path, f'RaSE-KGC_{args.dataset}_{time}')
            os.makedirs(self.save_path, exist_ok=True)
            print(f'model will be saved to {self.save_path}')
            self.valid_loader, self.train_loader = x[4:]
            logger.add(osp.join(self.save_path, 'log.txt'))
            logger.info(json.dumps(args.__dict__))
        self.device = f'cuda:{args.device}'
        self.model = EncoderDecoder(args, num_relations, num_entities).to(self.device)
        if args.checkpoint is not None:
            self._load_model_checkpoint(args.checkpoint)

    def start(self):
        if self.args.test:
            self._evaluate(True)
        else:
            self._train()

    def _load_model_checkpoint(self, checkpoint_path):
        if osp.exists(checkpoint_path):
            self.model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
            logger.info(f'load checkpoint from {checkpoint_path}')

    def _train(self):
        scaler = GradScaler()
        optimizer = AdamW(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        total_steps = len(self.train_loader) * self.args.train_epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer=optimizer,
                                                    num_warmup_steps=int(total_steps * 0.15),
                                                    num_training_steps=total_steps)
        ckt_path = osp.join(self.save_path, 'model.bin')
        best_mrr = 0
        for epoch in range(1, self.args.train_epochs + 1):
            self.model.train()
            for data in tqdm(self.train_loader, desc=f'Epoch {epoch}/{self.args.train_epochs}'):
                data = self._batch_to_device(data)
                with autocast('cuda'):
                    loss = self.model(**data)
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

            mrr = self._evaluate()
            if mrr > best_mrr:
                best_mrr = mrr
                torch.save(self.model.state_dict(), ckt_path)

        self._load_model_checkpoint(ckt_path)
        self._evaluate(True)

    def _evaluate(self, test=False):
        data_loader = self.test_loader if test else self.valid_loader
        suffix = 'test' if test else 'valid'
        self.model.eval()
        with torch.no_grad():
            with tqdm(total=len(data_loader) + len(self.entity_loader), desc='Evaluating') as pbar:
                ent_states, ent_features, attention_mask = [], [], []
                for data in self.entity_loader:
                    states, feature, mask = self.model.encode(data)
                    ent_states.append(states)
                    ent_features.append(feature)
                    attention_mask.append(mask)
                    pbar.update()
                ent_states = torch.concat(ent_states)
                ent_features = torch.concat(ent_features)
                attention_mask = torch.concat(attention_mask)
                norm_weights = self.model.get_norm_weights()

                forward_ranks, backward_ranks = [], []
                for data in data_loader:
                    data = self._batch_to_device(data)
                    fr, br = self.model.predict(ent_states, ent_features, attention_mask, norm_weights, **data)
                    forward_ranks.append(fr)
                    backward_ranks.append(br)
                    pbar.update()

            forward_mrr = self._report(forward_ranks, f'Forward {suffix}', test)
            backward_mrr = self._report(backward_ranks, f'Backward {suffix}', test)
            return (forward_mrr + backward_mrr) / 2

    def _batch_to_device(self, data):
        clone = {}
        for k, v in data.items():
            clone[k] = v.to(self.device) if isinstance(v, torch.Tensor) else v
        return clone

    def _report(self, ranks, prefix, save):
        ranks = torch.concat(ranks).float()
        count = ranks.size(0)
        mr = ranks.mean().item()
        mrr = (1 / ranks).mean().item()
        hits = [(ranks <= k).sum().item() / count for k in self.hits]
        msg = f'{prefix}: MR = {mr:.4f}, MRR = {mrr:.4f}'
        for k, v in zip(self.hits, hits):
            msg += f', hit@{k} = {v:.4f}'
        logger.info(msg)
        if save:
            if self.save_path is not None:
                save_dir = self.save_path
            elif self.args.checkpoint is not None:
                save_dir = osp.dirname(self.args.checkpoint)
            else:
                return mrr
            torch.save(ranks, osp.join(save_dir, f'{prefix}.pt'))
        return mrr
