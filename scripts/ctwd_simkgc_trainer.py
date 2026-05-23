"""
C-TWD-SimKGC Trainer: SimKGC + Community-Aware Auxiliary Loss + TWD
L_total = L_InfoNCE + λ * L_community + η * L_TWD
L_community: same-community negatives should not score higher than cross-community negatives
L_TWD: Three-Way Decision loss with learnable alpha/beta thresholds
"""
import glob
import json
import torch
import shutil

import torch.nn as nn
import torch.utils.data

from typing import Dict
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from torch.optim import AdamW

from doc import Dataset, collate
from utils import AverageMeter, ProgressMeter
from utils import save_checkpoint, delete_old_ckt, report_num_trainable_parameters, move_to_cuda, get_model_obj
from metric import accuracy
from models import build_model, ModelOutput
from dict_hub import build_tokenizer
from logger_config import logger


class CommunityAwareTrainer:

    def __init__(self, args, ngpus_per_node):
        self.args = args
        self.ngpus_per_node = ngpus_per_node
        build_tokenizer(args)

        # Load community mapping
        self.community_map = {}
        comm_map_path = args.train_path.replace('train.txt.json', 'community_map.json')
        try:
            with open(comm_map_path, 'r') as f:
                self.community_map = json.load(f)
            logger.info(f'Loaded community map: {len(self.community_map)} entities')
        except FileNotFoundError:
            logger.warning(f'Community map not found at {comm_map_path}, community loss disabled')

        self.community_lambda = getattr(args, 'community_lambda', 0.1)
        self.community_margin = getattr(args, 'community_margin', 0.1)
        self.twd_weight = getattr(args, 'twd_weight', 0.1)
        self.accum_steps = getattr(args, 'accum_steps', 1)

        # create model
        logger.info("=> creating model")
        self.model = build_model(self.args)
        logger.info(self.model)
        self._setup_training()

        # TWD: learnable thresholds (alpha > beta, both in (0, 1))
        # alpha = sigmoid(alpha_logit) * 0.5 + 0.5  -> (0.5, 1.0), negative region threshold
        # beta  = sigmoid(beta_logit) * 0.4 + 0.1    -> (0.1, 0.5), positive region threshold
        self.alpha_logit = nn.Parameter(torch.tensor(0.0))   # alpha ≈ 0.75
        self.beta_logit = nn.Parameter(torch.tensor(-2.0))   # beta ≈ 0.20
        self.twd_param_reg_weight = 0.01  # regularization to keep thresholds reasonable

        # Register hook to capture entity embeddings from the entity encoder
        self._entity_embeddings = None
        self._register_entity_hook()

        self.criterion = nn.CrossEntropyLoss().cuda()

        # Include TWD parameters in optimizer
        twd_params = [self.alpha_logit, self.beta_logit]
        base_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = AdamW(base_params + twd_params,
                               lr=args.lr,
                               weight_decay=args.weight_decay)
        report_num_trainable_parameters(self.model)

        train_dataset = Dataset(path=args.train_path, task=args.task)
        valid_dataset = Dataset(path=args.valid_path, task=args.task) if args.valid_path else None
        num_training_steps = args.epochs * len(train_dataset) // max(args.batch_size * self.accum_steps, 1)
        args.warmup = min(args.warmup, num_training_steps // 10)
        logger.info('Total training steps: {}, warmup steps: {}, accum_steps: {}'.format(
            num_training_steps, args.warmup, self.accum_steps))
        self.scheduler = self._create_lr_scheduler(num_training_steps)
        self.best_metric = None

        self.train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate,
            num_workers=args.workers,
            pin_memory=True,
            drop_last=True)

        self.valid_loader = None
        if valid_dataset:
            self.valid_loader = torch.utils.data.DataLoader(
                valid_dataset,
                batch_size=args.batch_size * 2,
                shuffle=True,
                collate_fn=collate,
                num_workers=args.workers,
                pin_memory=True)

    def compute_community_loss(self, logits, batch_data):
        """
        Community-aware auxiliary loss.
        Ensures same-community negative scores <= cross-community negative scores + margin.
        Only uses the first B columns of logits (in-batch tails), excluding self-negatives.
        """
        if not self.community_map or self.community_lambda < 1e-8:
            return torch.tensor(0.0, device=logits.device)

        batch_size = len(batch_data)
        device = logits.device

        # Only use in-batch logits (first B columns), exclude self-negatives
        logits_inbatch = logits[:, :batch_size]  # [B, B]

        # Get tail community IDs
        tail_communities = []
        for ex in batch_data:
            tail_id = ex.tail_id
            cid = self.community_map.get(tail_id, -1)
            tail_communities.append(cid)
        tail_communities = torch.tensor(tail_communities, device=device)

        # Build community mask: [B, B] where True = same community
        comm_mask = (tail_communities.unsqueeze(0) == tail_communities.unsqueeze(1))  # [B, B]
        # Exclude diagonal (positive pairs)
        diag_mask = torch.eye(batch_size, dtype=torch.bool, device=device)
        comm_mask = comm_mask & ~diag_mask

        # Get cross-community mask
        cross_mask = ~comm_mask & ~diag_mask

        loss_community = torch.tensor(0.0, device=device)
        count = 0

        for i in range(batch_size):
            same_comm_neg_scores = logits_inbatch[i][comm_mask[i]]
            cross_comm_neg_scores = logits_inbatch[i][cross_mask[i]]

            if len(same_comm_neg_scores) > 0 and len(cross_comm_neg_scores) > 0:
                same_mean = same_comm_neg_scores.mean()
                cross_mean = cross_comm_neg_scores.mean()
                violation = torch.relu(same_mean - cross_mean + self.community_margin)
                loss_community += violation
                count += 1

        if count > 0:
            loss_community = loss_community / count

        return loss_community

    def _register_entity_hook(self):
        """Register forward hook to capture entity embeddings from the entity encoder."""
        try:
            model = get_model_obj(self.model)
            # Try to find the entity encoder's BERT model
            if hasattr(model, 'entity_encoder'):
                entity_enc = model.entity_encoder
                if hasattr(entity_enc, 'bert'):
                    entity_enc.bert.register_forward_hook(self._entity_hook_fn)
                    logger.info('Registered TWD hook on entity_encoder.bert')
                elif hasattr(entity_enc, 'encoder'):
                    entity_enc.encoder.register_forward_hook(self._entity_hook_fn)
                    logger.info('Registered TWD hook on entity_encoder.encoder')
                else:
                    logger.warning('Could not find entity encoder sub-module for TWD hook')
            else:
                logger.warning('Model has no entity_encoder attribute, TWD will use logits fallback')
        except Exception as e:
            logger.warning(f'Failed to register TWD hook: {e}')

    def _entity_hook_fn(self, module, input, output):
        """Hook function to capture entity embeddings."""
        if isinstance(output, tuple) and len(output) > 0:
            self._entity_embeddings = output[0]  # last_hidden_state or pooled_output
        elif hasattr(output, 'last_hidden_state'):
            self._entity_embeddings = output.last_hidden_state
        else:
            self._entity_embeddings = output

    def _get_twd_thresholds(self):
        """Compute TWD thresholds with sigmoid gating."""
        alpha = torch.sigmoid(self.alpha_logit) * 0.5 + 0.5  # (0.5, 1.0)
        beta = torch.sigmoid(self.beta_logit) * 0.4 + 0.1    # (0.1, 0.5)
        return alpha, beta

    def compute_twd_loss(self, logits, batch_data):
        """
        Three-Way Decision loss.
        Partitions entity pairs into positive/boundary/negative regions based on
        learnable distance thresholds, and applies region-specific loss.

        Uses entity embeddings if available (via hook), otherwise falls back to
        computing distances from logits.
        """
        if self.twd_weight < 1e-8:
            return torch.tensor(0.0, device=logits.device)

        batch_size = len(batch_data)
        device = logits.device
        alpha, beta = self._get_twd_thresholds()

        # Try to get entity embeddings from hook
        if self._entity_embeddings is not None and self._entity_embeddings.dim() >= 2:
            embeddings = self._entity_embeddings
            # Pool if needed: [B, seq_len, hidden] -> [B, hidden]
            if embeddings.dim() == 3:
                embeddings = embeddings.mean(dim=1)
            # Use at most B tail entities
            if embeddings.size(0) >= batch_size:
                tail_emb = embeddings[:batch_size]
            else:
                tail_emb = embeddings
            # Clear for next iteration
            self._entity_embeddings = None
        else:
            # Fallback: compute approximate tail embeddings from logits
            # logits[:, :batch_size] is [B, B] similarity matrix
            # Use logits as proxy for entity similarity
            logits_inbatch = logits[:, :batch_size]  # [B, B]
            # Normalize logits to get "embeddings"
            tail_emb = logits_inbatch.t()  # [B, B] - each row is a tail's similarity profile

        # Compute pairwise distances between tail entities
        # ||e_i - e_j||_2 for all pairs
        if tail_emb.size(0) < 2:
            return torch.tensor(0.0, device=device)

        # Normalize embeddings for stable distance computation
        tail_emb_norm = torch.nn.functional.normalize(tail_emb.float(), p=2, dim=1)
        # Cosine distance: 1 - cosine_similarity
        sim_matrix = torch.mm(tail_emb_norm, tail_emb_norm.t())  # [B, B]
        dist_matrix = 1.0 - sim_matrix  # [B, B], range [0, 2]

        # Get upper triangle (exclude diagonal)
        mask = torch.triu(torch.ones(batch_size, batch_size, device=device, dtype=torch.bool), diagonal=1)
        distances = dist_matrix[mask]  # [N_pairs]

        if distances.numel() == 0:
            return torch.tensor(0.0, device=device)

        # Normalize distances to [0, 1] for threshold comparison
        dist_min = distances.min()
        dist_max = distances.max()
        if dist_max - dist_min > 1e-8:
            dist_norm = (distances - dist_min) / (dist_max - dist_min)
        else:
            dist_norm = distances

        # Three-way partition
        positive_mask = dist_norm < beta       # close entities -> pull closer
        boundary_mask = (dist_norm >= beta) & (dist_norm <= alpha)  # uncertain
        negative_mask = dist_norm > alpha      # far entities -> push apart

        loss = torch.tensor(0.0, device=device)
        count = 0

        # Positive region: pull closer (minimize distance)
        if positive_mask.any():
            pos_loss = dist_norm[positive_mask].mean()
            loss += pos_loss
            count += 1

        # Negative region: push apart (maximize distance, capped at 1.0)
        if negative_mask.any():
            neg_loss = (1.0 - dist_norm[negative_mask]).mean()
            loss += neg_loss
            count += 1

        # Boundary region: small penalty to encourage decision
        if boundary_mask.any():
            # Distance to nearest threshold boundary
            boundary_dists = dist_norm[boundary_mask]
            dist_to_beta = (boundary_dists - beta).abs()
            dist_to_alpha = (alpha - boundary_dists).abs()
            boundary_loss = torch.min(dist_to_beta, dist_to_alpha).mean()
            loss += 0.1 * boundary_loss
            count += 1

        if count > 0:
            loss = loss / count

        # Parameter regularization: keep thresholds reasonable
        param_reg = (alpha - 0.75) ** 2 + (beta - 0.25) ** 2
        loss = loss + self.twd_param_reg_weight * param_reg

        return loss

    def train_loop(self):
        if self.args.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.epochs):
            self.train_epoch(epoch)
            self._run_eval(epoch=epoch)

    @torch.no_grad()
    def _run_eval(self, epoch, step=0):
        metric_dict = self.eval_epoch(epoch)
        is_best = self.valid_loader and (self.best_metric is None or metric_dict['Acc@1'] > self.best_metric['Acc@1'])
        if is_best:
            self.best_metric = metric_dict

        filename = '{}/checkpoint_{}_{}.mdl'.format(self.args.model_dir, epoch, step)
        if step == 0:
            filename = '{}/checkpoint_epoch{}.mdl'.format(self.args.model_dir, epoch)
        save_checkpoint({
            'epoch': epoch,
            'args': self.args.__dict__,
            'state_dict': self.model.state_dict(),
            'alpha_logit': self.alpha_logit.data,
            'beta_logit': self.beta_logit.data,
        }, is_best=is_best, filename=filename)
        delete_old_ckt(path_pattern='{}/checkpoint_*.mdl'.format(self.args.model_dir),
                       keep=self.args.max_to_keep)

    @torch.no_grad()
    def eval_epoch(self, epoch) -> Dict:
        if not self.valid_loader:
            return {}

        losses = AverageMeter('Loss', ':.4')
        top1 = AverageMeter('Acc@1', ':6.2f')
        top3 = AverageMeter('Acc@3', ':6.2f')

        for i, batch_dict in enumerate(self.valid_loader):
            self.model.eval()

            if torch.cuda.is_available():
                batch_dict = move_to_cuda(batch_dict)
            batch_size = len(batch_dict['batch_data'])

            outputs = self.model(**batch_dict)
            outputs = get_model_obj(self.model).compute_logits(output_dict=outputs, batch_dict=batch_dict)
            outputs = ModelOutput(**outputs)
            logits, labels = outputs.logits, outputs.labels
            loss = self.criterion(logits, labels)
            losses.update(loss.item(), batch_size)

            acc1, acc3 = accuracy(logits, labels, topk=(1, 3))
            top1.update(acc1.item(), batch_size)
            top3.update(acc3.item(), batch_size)

        metric_dict = {'Acc@1': round(top1.avg, 3),
                       'Acc@3': round(top3.avg, 3),
                       'loss': round(losses.avg, 3)}
        logger.info('Epoch {}, valid metric: {}'.format(epoch, json.dumps(metric_dict)))
        return metric_dict

    def train_epoch(self, epoch):
        losses = AverageMeter('Loss', ':.4')
        comm_losses = AverageMeter('CommLoss', ':.4')
        twd_losses = AverageMeter('TWDLoss', ':.4')
        top1 = AverageMeter('Acc@1', ':6.2f')
        top3 = AverageMeter('Acc@3', ':6.2f')
        inv_t = AverageMeter('InvT', ':6.2f')
        progress = ProgressMeter(
            len(self.train_loader),
            [losses, comm_losses, twd_losses, inv_t, top1, top3],
            prefix="Epoch: [{}]".format(epoch))

        self.optimizer.zero_grad()
        for i, batch_dict in enumerate(self.train_loader):
            self.model.train()

            if torch.cuda.is_available():
                batch_dict = move_to_cuda(batch_dict)
            batch_size = len(batch_dict['batch_data'])

            # compute output
            if self.args.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(**batch_dict)
            else:
                outputs = self.model(**batch_dict)
            outputs = get_model_obj(self.model).compute_logits(output_dict=outputs, batch_dict=batch_dict)
            outputs = ModelOutput(**outputs)
            logits, labels = outputs.logits, outputs.labels
            assert logits.size(0) == batch_size

            # Standard InfoNCE loss
            loss_nce = self.criterion(logits, labels)
            loss_nce += self.criterion(logits[:, :batch_size].t(), labels)

            # Community-aware auxiliary loss
            loss_comm = self.compute_community_loss(logits, batch_dict['batch_data'])

            # TWD: Three-Way Decision loss
            loss_twd = self.compute_twd_loss(logits, batch_dict['batch_data'])

            # Total loss
            loss = loss_nce + self.community_lambda * loss_comm + self.twd_weight * loss_twd

            acc1, acc3 = accuracy(logits, labels, topk=(1, 3))
            top1.update(acc1.item(), batch_size)
            top3.update(acc3.item(), batch_size)
            inv_t.update(outputs.inv_t, 1)
            losses.update(loss.item(), batch_size)
            comm_losses.update(loss_comm.item(), batch_size)
            twd_losses.update(loss_twd.item(), batch_size)

            # Gradient accumulation: scale loss and accumulate gradients
            scaled_loss = loss / self.accum_steps
            if self.args.use_amp:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            # Step optimizer at accumulation boundaries
            if (i + 1) % self.accum_steps == 0:
                if self.args.use_amp:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                    self.optimizer.step()
                self.optimizer.zero_grad()
                self.scheduler.step()

            if i % self.args.print_freq == 0:
                progress.display(i)
            if (i + 1) % self.args.eval_every_n_step == 0:
                self._run_eval(epoch=epoch, step=i + 1)

        # Handle remaining gradients from incomplete accumulation window
        if (i + 1) % self.accum_steps != 0:
            if self.args.use_amp:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                self.optimizer.step()
            self.optimizer.zero_grad()

        alpha, beta = self._get_twd_thresholds()
        logger.info('Learning rate: {}, TWD alpha={:.4f}, beta={:.4f}'.format(
            self.scheduler.get_last_lr()[0], alpha.item(), beta.item()))

    def _setup_training(self):
        if torch.cuda.device_count() > 1:
            self.model = torch.nn.DataParallel(self.model).cuda()
        elif torch.cuda.is_available():
            self.model.cuda()
        else:
            logger.info('No gpu will be used')

    def _create_lr_scheduler(self, num_training_steps):
        if self.args.lr_scheduler == 'linear':
            return get_linear_schedule_with_warmup(optimizer=self.optimizer,
                                                   num_warmup_steps=self.args.warmup,
                                                   num_training_steps=num_training_steps)
        elif self.args.lr_scheduler == 'cosine':
            return get_cosine_schedule_with_warmup(optimizer=self.optimizer,
                                                   num_warmup_steps=self.args.warmup,
                                                   num_training_steps=num_training_steps)
        else:
            assert False, 'Unknown lr scheduler: {}'.format(self.args.scheduler)
