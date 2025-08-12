import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import MyDataset
from model import BaselineModel


def get_args():
    parser = argparse.ArgumentParser()

    # Train params
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--lr', default=0.001, type=float)
    parser.add_argument('--maxlen', default=101, type=int)

    # Baseline Model construction
    parser.add_argument('--hidden_units', default=32, type=int)
    parser.add_argument('--num_blocks', default=1, type=int)
    parser.add_argument('--num_epochs', default=3, type=int)
    parser.add_argument('--num_heads', default=1, type=int)
    parser.add_argument('--dropout_rate', default=0.2, type=float)
    parser.add_argument('--l2_emb', default=0.0, type=float)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--inference_only', action='store_true')
    parser.add_argument('--state_dict_path', default=None, type=str)
    parser.add_argument('--norm_first', action='store_true')

    # Triplet loss
    parser.add_argument('--triplet_margin', default=0.2, type=float)
    parser.add_argument('--triplet_p', default=2, type=int)  # L2 距离

    # MMemb Feature ID
    parser.add_argument('--mm_emb_id', nargs='+', default=['81'], type=str, choices=[str(s) for s in range(81, 87)])

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    Path(os.environ.get('TRAIN_LOG_PATH')).mkdir(parents=True, exist_ok=True)
    Path(os.environ.get('TRAIN_TF_EVENTS_PATH')).mkdir(parents=True, exist_ok=True)
    log_file = open(Path(os.environ.get('TRAIN_LOG_PATH'), 'train.log'), 'w')
    writer = SummaryWriter(os.environ.get('TRAIN_TF_EVENTS_PATH'))
    data_path = os.environ.get('TRAIN_DATA_PATH')

    args = get_args()
    dataset = MyDataset(data_path, args)
    train_dataset, valid_dataset = torch.utils.data.random_split(dataset, [0.9, 0.1])

    # num_workers=0 为了规避 JSON 行读取在多进程下的潜在问题
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=dataset.collate_fn
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn
    )

    usernum, itemnum = dataset.usernum, dataset.itemnum
    feat_statistics, feat_types = dataset.feat_statistics, dataset.feature_types

    model = BaselineModel(usernum, itemnum, feat_statistics, feat_types, args).to(args.device)

    # 参数初始化（能 init 的就 init，不能的就跳过）
    for name, param in model.named_parameters():
        try:
            torch.nn.init.xavier_normal_(param.data)
        except Exception:
            pass

    # padding idx 置零
    model.pos_emb.weight.data[0, :] = 0
    model.item_emb.weight.data[0, :] = 0
    model.user_emb.weight.data[0, :] = 0
    for k in model.sparse_emb:
        model.sparse_emb[k].weight.data[0, :] = 0

    epoch_start_idx = 1
    if args.state_dict_path is not None:
        try:
            model.load_state_dict(torch.load(args.state_dict_path, map_location=torch.device(args.device)))
            tail = args.state_dict_path[args.state_dict_path.find('epoch=') + 6 :]
            epoch_start_idx = int(tail[: tail.find('.')]) + 1
        except:
            print('failed loading state_dicts, pls check file path: ', end="")
            print(args.state_dict_path)
            raise RuntimeError('failed loading state_dicts, pls check file path!')

    # Triplet loss
    triplet_criterion = nn.TripletMarginLoss(margin=args.triplet_margin, p=args.triplet_p, reduction='mean')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))

    global_step = 0
    print("Start training")
    for epoch in range(epoch_start_idx, args.num_epochs + 1):
        model.train()
        if args.inference_only:
            break

        for step, batch in tqdm(enumerate(train_loader), total=len(train_loader)):
            seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat = batch
            # 把 id 张量移到 device；特征字典在 model 内部会被转到 device
            seq = seq.to(args.device)
            pos = pos.to(args.device)
            neg = neg.to(args.device)

            # 取三元组向量
            with torch.cuda.amp.autocast(enabled=False):
                pos_logits, neg_logits, anchor_emb, pos_emb, neg_emb = model(
                    seq, pos, neg, token_type, next_token_type, next_action_type,
                    seq_feat, pos_feat, neg_feat,
                    return_emb=True
                )

                # 有效位置：下一步预测的是 item
                valid_mask = (next_token_type.to(args.device) == 1)  # [B, L+1]
                if valid_mask.any():
                    # 压平到 [N, D]
                    A = anchor_emb[valid_mask]  # [N, D]
                    P = pos_emb[valid_mask]
                    N = neg_emb[valid_mask]

                    loss = triplet_criterion(A, P, N)
                else:
                    # 没有有效位置时跳过（极少见）
                    loss = anchor_emb.sum() * 0.0

                # L2 正则（仅对 item_emb，与原脚本保持一致）
                for param in model.item_emb.parameters():
                    if args.l2_emb != 0.0:
                        loss = loss + args.l2_emb * torch.norm(param)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 日志
            log_json = json.dumps(
                {'global_step': global_step, 'triplet_loss': float(loss.item()), 'epoch': epoch, 'time': time.time()}
            )
            log_file.write(log_json + '\n')
            log_file.flush()
            print(log_json)
            writer.add_scalar('Loss/train_triplet', loss.item(), global_step)
            global_step += 1

        # ===== 验证 =====
        model.eval()
        valid_loss_sum = 0.0
        valid_steps = 0
        with torch.no_grad():
            for step, batch in tqdm(enumerate(valid_loader), total=len(valid_loader)):
                seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat = batch
                seq = seq.to(args.device)
                pos = pos.to(args.device)
                neg = neg.to(args.device)

                pos_logits, neg_logits, anchor_emb, pos_emb, neg_emb = model(
                    seq, pos, neg, token_type, next_token_type, next_action_type,
                    seq_feat, pos_feat, neg_feat,
                    return_emb=True
                )

                valid_mask = (next_token_type.to(args.device) == 1)
                if valid_mask.any():
                    A = anchor_emb[valid_mask]
                    P = pos_emb[valid_mask]
                    N = neg_emb[valid_mask]
                    vloss = triplet_criterion(A, P, N)
                    valid_loss_sum += float(vloss.item())
                    valid_steps += 1

        if valid_steps > 0:
            valid_loss_avg = valid_loss_sum / valid_steps
        else:
            valid_loss_avg = 0.0

        writer.add_scalar('Loss/valid_triplet', valid_loss_avg, global_step)

        save_dir = Path(os.environ.get('TRAIN_CKPT_PATH'), f"global_step{global_step}.valid_triplet={valid_loss_avg:.4f}")
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / "model.pt")

    print("Done")
    writer.close()
    log_file.close()
