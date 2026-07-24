import os
import random
import time

import numpy as np
import scipy.io as scio
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

from model.hash_model import PSCH
from .base import TrainBase
from model.optimization import BertAdam
from utils import get_args
from utils.calc_utils import mean_average_precision as mean_average
from main.dataloader import dataloader
from utils.utils import MultiViewSemanticRankingLoss



class Trainer(TrainBase):

    def __init__(self):
        self.args = get_args()
        if not torch.cuda.is_available():
            raise RuntimeError("PSCH requires a CUDA-capable GPU")
        torch.cuda.set_device(self.args.device)
        self.device = torch.device(f"cuda:{self.args.device}")
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
        torch.cuda.manual_seed_all(self.args.seed)
        super().__init__(self.args, self.device)
        self.logger.info("dataset len: {}".format(len(self.train_loader.dataset)))
        self.run()

    def _init_model(self):
        self.logger.info("init model.")
        self.model = PSCH(
            args=self.args,
            outputDim=self.args.output_dim,
            clipPath=self.args.clip_path,
            writer=self.writer,
            logger=self.logger,
            is_train=self.args.is_train,
        ).to(self.device)
        if self.args.pretrained and not os.path.isfile(self.args.pretrained):
            raise FileNotFoundError(
                f"Pretrained checkpoint not found: {self.args.pretrained}"
            )
        if self.args.pretrained:
            self.logger.info("load pretrained model.")
            self.model.load_state_dict(
                torch.load(self.args.pretrained, map_location=self.device)
            )
        self.model.float()
        self.optimizer = BertAdam([
                    {'params': self.model.clip.parameters(), 'lr': self.args.clip_lr},
                    {'params': self.model.image_hash.parameters(), 'lr': self.args.lr},
                    {'params': self.model.text_hash.parameters(), 'lr': self.args.lr},
                    {'params': list(self.model.HLSC_i.parameters()) +
                               list(self.model.HLSC_t.parameters()) +
                               list(self.model.cross.parameters()),
                     'lr': self.args.lr}
                    ], lr=self.args.lr, warmup=self.args.warmup_proportion, schedule='warmup_cosine',
                    b1=0.9, b2=0.98, e=1e-6, t_total=len(self.train_loader) * self.args.epochs,
                    weight_decay=self.args.weight_decay, max_grad_norm=1.0)
        self.criterion = MultiViewSemanticRankingLoss(
            margin=self.args.margin,
            temperature=self.args.tau,
            scale=self.args.semantic_weight,
            w_i2i=self.args.w_i2i,
            w_t2t=self.args.w_t2t,
            w_i2t=self.args.w_i2t,
            w_t2i=self.args.w_t2i,
        )
        
        self.total_time = 0
#加载数据集
    def _init_dataset(self):
        self.logger.info("init dataset.")
        self.logger.info(f"Using {self.args.dataset} dataset.")
        dataset_dir = os.path.join(self.args.data_root, self.args.dataset)
        self.args.index_file = os.path.join(dataset_dir, self.args.index_file)
        self.args.caption_file = os.path.join(dataset_dir, self.args.caption_file)
        self.args.label_file = os.path.join(dataset_dir, self.args.label_file)
        dataset_name = self.args.dataset.lower()

        prompt_dirs = {"flickr25k": "25k", "nuswide": "nuswide", "coco": "coco"}
        if not self.args.prompt_file:
            self.args.prompt_file = os.path.join(
                self.args.prompt_root,
                prompt_dirs[dataset_name],
                "prompt_texts.npy",
            )
        required_files = (
            self.args.index_file,
            self.args.caption_file,
            self.args.label_file,
            self.args.prompt_file,
        )
        missing = [path for path in required_files if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError(
                "Missing required data files:\n  " + "\n  ".join(missing)
            )
        train_data, query_data, retrieval_data = dataloader(
            captionFile=self.args.caption_file,
            indexFile=self.args.index_file,
            labelFile=self.args.label_file,
            promptFile=self.args.prompt_file,
            maxWords=self.args.max_words,
            imageResolution=self.args.resolution,
            query_num=self.args.query_num,
            train_num=self.args.train_num,
            seed=self.args.seed
        )
        self.train_labels = train_data.get_all_label().to(self.device)
        self.query_labels = query_data.get_all_label()
        self.retrieval_labels = retrieval_data.get_all_label()
        self.args.retrieval_num = len(self.retrieval_labels)
        self.logger.info(f"query shape: {self.query_labels.shape}")
        self.logger.info(f"retrieval shape: {self.retrieval_labels.shape}")
        self.train_loader = DataLoader(
            dataset=train_data,
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
            pin_memory=True,
            shuffle=True
        )
        self.query_loader = DataLoader(
            dataset=query_data,
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
            pin_memory=True,
            shuffle=False
        )
        self.retrieval_loader = DataLoader(
            dataset=retrieval_data,
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
            pin_memory=True,
            shuffle=False
        )


    def train_epoch(self, epoch):
        self.change_state(mode="train")
        self.logger.info(">>>>>> epochs: %d/%d"%(epoch, self.args.epochs))
        all_loss = 0.0
        all_main_loss = 0.0

        for image, text, label, prompt_text, _ in self.train_loader:
            start_time = time.time()
            self.global_step += 1
            image = image.float()
            image = image.to(self.device, non_blocking=True)
            text = text.to(self.device, non_blocking=True)
            label = label.to(self.device, non_blocking=True)
            if torch.is_tensor(prompt_text):
                prompt_text = prompt_text.to(self.device, non_blocking=True)

            hash_img, hash_text, _ = self.model(image, text, prompt_text)
            main_loss = self.criterion(hash_img, hash_text, label)
            
            loss = main_loss
            all_loss += loss.detach().item()
            all_main_loss += main_loss.detach().item()
            
            self.optimizer.zero_grad()
            #self.optimizer_loss.zero_grad()
            loss.backward()
            self.optimizer.step()
            #self.optimizer_loss.step()
            self.total_time += time.time() - start_time

        num_batches = max(1, len(self.train_loader))
        self.logger.info(
            f">>>>>> [{epoch}/{self.args.epochs}] "
            f"loss: {all_loss / num_batches:.6f}, "
            f"main_loss: {all_main_loss / num_batches:.6f}, "
            f"lr: {'-'.join([str('%.9f'%itm) for itm in sorted(list(set(self.optimizer.get_lr())))])}, "
            f"time: {self.total_time}"
        )

    def train(self):
        self.logger.info("Start train.")
        for epoch in range(self.args.epochs):
            self.train_epoch(epoch)
            self.valid(epoch)
            #self.save_model(epoch)

        self.logger.info(f">>>>>>> FINISHED >>>>>> Best epoch, I-T: {self.best_epoch_i}, mAP: {self.max_mapi2t}, T-I: {self.best_epoch_t}, mAP: {self.max_mapt2i}")


#`get_code`方法用于生成哈希码，将数据通过模型编码后生成二进制哈希码，并存储到缓冲区。
    @torch.no_grad()
    def get_code(self, data_loader, length: int):
        img_buffer = None
        text_buffer = None
        encoder_time = 0.0
        for image, text, _, prompt_text, index in tqdm(data_loader):
            start_encoder_time = time.time()
            image = image.to(self.device, non_blocking=True)
            text = text.to(self.device, non_blocking=True)
            if torch.is_tensor(prompt_text):
                prompt_text = prompt_text.to(self.device, non_blocking=True)
            index = index.numpy()

            image_hash, text_hash, _ = self.model(image, text, prompt_text)
            image_hash = torch.sign(image_hash)
            text_hash = torch.sign(text_hash)
            encoder_time += time.time() - start_encoder_time
            if img_buffer is None:
                img_buffer = torch.empty(
                    (length, *image_hash.shape[1:]),
                    dtype=image_hash.dtype,
                    device=self.device,
                )
                text_buffer = torch.empty(
                    (length, *text_hash.shape[1:]),
                    dtype=text_hash.dtype,
                    device=self.device,
                )
            img_buffer[index] = image_hash
            text_buffer[index] = text_hash
        if img_buffer is None:
            raise RuntimeError("Cannot encode an empty data loader")
        return img_buffer, text_buffer, encoder_time

# `test`方法用于模型验证和测试，计算mAP等指标，并保存结果。
    def test(self, mode_name="i2t"):
        if self.args.pretrained == "":
            raise RuntimeError("test step must load a model! please set the --pretrained argument.")
        self.change_state(mode="valid")
        query_img, query_txt, q_encoder_time = self.get_code(self.query_loader, self.args.query_num)
        retrieval_img, retrieval_txt, r_encoder_time = self.get_code(self.retrieval_loader, self.args.retrieval_num)
        mAPi2t = mean_average(query_img, retrieval_txt, self.query_labels, self.retrieval_labels, None, self.rank)
        mAPt2i = mean_average(query_txt, retrieval_img, self.query_labels, self.retrieval_labels, None, self.rank)
        mAPi2i = mean_average(query_img, retrieval_img, self.query_labels, self.retrieval_labels, None, self.rank)
        mAPt2t = mean_average(query_txt, retrieval_txt, self.query_labels, self.retrieval_labels, None, self.rank)
        self.max_mapt2i = max(self.max_mapt2i, mAPt2i)
        self.logger.info(f">>>>>> MAP(i->t): {mAPi2t}, MAP(t->i): {mAPt2i}, MAP(t->t): {mAPt2t}, MAP(i->i): {mAPi2i}")

        if self.args.save_embeddings:
            self.save_mat(
                query_img,
                query_txt,
                retrieval_img,
                retrieval_txt,
                mode_name,
            )

#valid`方法用于模型验证和测试，计算mAP等指标，并保存结果
    def valid(self, epoch):
        self.logger.info("Valid.")
        self.change_state(mode="valid")
        query_img, query_txt, q_encoder_time = self.get_code(self.query_loader, self.args.query_num)
        retrieval_img, retrieval_txt, r_encoder_time = self.get_code(self.retrieval_loader, self.args.retrieval_num)
        torch.cuda.synchronize(self.device)
        gpu_map_start = time.perf_counter()
        mAPi2t = mean_average(
            query_img,
            retrieval_txt,
            self.query_labels,
            self.retrieval_labels,
            topk=None,
            rank=self.rank,
            query_chunk=self.args.map_query_chunk,
        )
        mAPt2i = mean_average(
            query_txt,
            retrieval_img,
            self.query_labels,
            self.retrieval_labels,
            topk=None,
            rank=self.rank,
            query_chunk=self.args.map_query_chunk,
        )
        torch.cuda.synchronize(self.device)
        gpu_map_time = time.perf_counter() - gpu_map_start
        if self.max_mapi2t < mAPi2t:
            self.best_epoch_i = epoch
            self.save_model("best-i2t")
            if self.args.save_embeddings:
                self.save_mat(query_img, query_txt, retrieval_img, retrieval_txt, mode_name="i2t")
        self.max_mapi2t = max(self.max_mapi2t, mAPi2t)
        if self.max_mapt2i < mAPt2i:
            self.best_epoch_t = epoch
            self.save_model("best-t2i")
            if self.args.save_embeddings:
                self.save_mat(query_img, query_txt, retrieval_img, retrieval_txt, mode_name="t2i")
        self.max_mapt2i = max(self.max_mapt2i, mAPt2i)
        self.logger.info(f">>>>>> [{epoch}/{self.args.epochs}], MAP(i->t): {mAPi2t}, MAP(t->i): {mAPt2i}, \
                    MAX MAP(i->t): {self.max_mapi2t}, MAX MAP(t->i): {self.max_mapt2i}, query_encoder_time: {q_encoder_time}, retrieval_encoder_time: {r_encoder_time}")
        self.logger.info(
            f">>>>>> GPU mAP time: {gpu_map_time:.3f}s, "
            f"query_chunk: {self.args.map_query_chunk}"
        )

#在`save_mat`方法中，将结果保存为.mat文件，可能是为了后续的可视化或分析
    def save_mat(self, query_img, query_txt, retrieval_img, retrieval_txt, mode_name="i2t"):

        save_dir = os.path.join(self.args.save_dir, "PR_curve")
        os.makedirs(save_dir, exist_ok=True)

        query_img = query_img.cpu().detach().numpy()
        query_txt = query_txt.cpu().detach().numpy()
        retrieval_img = retrieval_img.cpu().detach().numpy()
        retrieval_txt = retrieval_txt.cpu().detach().numpy()
        query_labels = self.query_labels.numpy()
        retrieval_labels = self.retrieval_labels.numpy()

        result_dict = {
            'q_img': query_img,
            'q_txt': query_txt,
            'r_img': retrieval_img,
            'r_txt': retrieval_txt,
            'q_l': query_labels,
            'r_l': retrieval_labels
        }
        scio.savemat(os.path.join(save_dir, str(self.args.output_dim) + "-ours-" + self.args.dataset + "-" + mode_name + ".mat"), result_dict)
        self.logger.info(f">>>>>> save best {mode_name} data!")
