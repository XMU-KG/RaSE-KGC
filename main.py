import os
import argparse
import torch.backends.cudnn as cudnn
from transformers import set_seed
from train import Trainer


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # data
    parser.add_argument('--data-path', default='./data', type=str)
    parser.add_argument('--dataset', type=str, default='FB15k-237', choices=['FB15k-237', 'WN18RR', 'wikidata5m'])
    parser.add_argument('--max-seq-len', default=50, type=int)
    parser.add_argument('--num-workers', default=10, type=int)
    parser.add_argument('--num-neighbors', default=0, type=int)
    parser.add_argument('--batch-size', default=1024, type=int)
    # model
    parser.add_argument('--plm-path', default='bert-base-uncased', type=str)
    parser.add_argument('--margin', default=0.02, type=float)
    parser.add_argument('--temper', default=0.05, type=float)
    parser.add_argument('--device', default=0, type=int)
    # train
    parser.add_argument('--save-path', default='./save', type=str)
    parser.add_argument('--train-epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--grad-clip', type=float, default=10.0)
    # test
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--checkpoint', default=None, type=str)

    args = parser.parse_args()

    args.append_neighbors = False if args.num_neighbors else True

    set_seed(args.seed)
    cudnn.deterministic = True
    cudnn.benchmark = True
    os.makedirs(args.save_path, exist_ok=True)

    trainer = Trainer(args)
    trainer.start()
