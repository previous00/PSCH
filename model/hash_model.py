import os
import re
import torch
import logging
import torch.nn as nn
from model.model import build_model
from utils import get_logger, get_summary_writer
import torch.nn.functional as F
from model import simple_tokenizer


class VLPromptLearner(nn.Module):
    def __init__(self, maxWords, device):
        super().__init__()

        self.device = device
        self.maxWords = maxWords
        self.tokenizer = simple_tokenizer.SimpleTokenizer()

        # 正常标签 prompt 模板
        self.ctx_init = "This is an image containing"

        # 没有预测出任何标签时的默认 prompt
        self.default_ctx = "This is an image"

        self.SPECIAL_TOKEN = {
            "CLS_TOKEN": "<|startoftext|>",
            "SEP_TOKEN": "<|endoftext|>"
        }

        # 预计算特殊 token id
        special_tokens = [
            self.SPECIAL_TOKEN["CLS_TOKEN"],
            self.SPECIAL_TOKEN["SEP_TOKEN"]
        ]

        self.special_token_ids = torch.tensor(
            self.tokenizer.convert_tokens_to_ids(special_tokens),
            device=device,
            dtype=torch.long
        )

        # padding buffer
        self.register_buffer(
            "padding_zeros",
            torch.zeros(self.maxWords, dtype=torch.long, device=device)
        )

        self.batch_buffer = None

        # prompt 缓存，避免重复 tokenize
        self._prompt_cache = {}

        # 默认 prompt
        self._default_prompt = self._create_default_prompt()

    def _tokenize_to_ids(self, text):
        """
        把一句英文 prompt 转成 CLIP token id。
        输出 shape: [maxWords]
        """
        text = str(text).strip()

        tokens = self.tokenizer.tokenize(text)

        # 预留 CLS 和 SEP 的位置
        tokens = tokens[: self.maxWords - 2]

        token_ids = torch.tensor(
            self.tokenizer.convert_tokens_to_ids(tokens),
            device=self.device,
            dtype=torch.long
        )

        prompt_ids = self.padding_zeros.clone()

        # CLS
        prompt_ids[0] = self.special_token_ids[0]

        length = token_ids.size(0)

        if length > 0:
            prompt_ids[1: length + 1].copy_(token_ids)

        # SEP
        sep_pos = min(length + 1, self.maxWords - 1)
        prompt_ids[sep_pos] = self.special_token_ids[1]

        return prompt_ids

    def _create_default_prompt(self):
        """
        空标签时使用默认 prompt。
        """
        return self._tokenize_to_ids(f"{self.default_ctx}.")

    def _split_label_string(self, text):
        """
        专门处理你的 prompt_texts.npy 里的标签格式。

        支持：
        1. "people male structures female"
        2. "people, male, structures, female"
        3. "people; male; structures; female"
        4. "plant_life night sky tree"
        """
        text = str(text).strip()

        if not text:
            return []

        # 去掉外层可能出现的中括号、引号
        text = text.strip("[](){}")
        text = text.replace("'", " ").replace('"', " ")

        # 如果有逗号、分号、中文逗号、竖线，就优先按这些分隔
        if re.search(r"[,;，；|]", text):
            parts = re.split(r"[,;，；|]+", text)
        else:
            # 你的情况：people male structures female
            # 没有逗号，直接按空格切
            parts = text.split()

        labels = []
        for item in parts:
            item = str(item).strip()
            if item:
                labels.append(item)

        return labels

    def _normalize_name_list(self, name_list):
        """
        把各种输入统一成标签 list。

        输入可能是：
        - "people male structures female"
        - "people, male, structures, female"
        - ["people male structures female"]
        - ["people", "male", "structures", "female"]
        - numpy array
        - None
        """
        if name_list is None:
            return []

        # numpy array / tensor 转 list
        if hasattr(name_list, "tolist"):
            name_list = name_list.tolist()

        # 单个字符串
        if isinstance(name_list, str):
            return self._split_label_string(name_list)

        # bytes 类型
        if isinstance(name_list, bytes):
            return self._split_label_string(name_list.decode("utf-8"))

        # list / tuple
        if isinstance(name_list, (list, tuple)):
            labels = []

            for item in name_list:
                labels.extend(self._normalize_name_list(item))

            return labels

        # 其他类型，强制转字符串
        return self._split_label_string(str(name_list))

    def _build_prompt_sentence(self, name_list):
        """
        把标签 list 变成自然语言 prompt。
        """
        name_list = self._normalize_name_list(name_list)

        if not name_list:
            return f"{self.default_ctx}."

        # 去掉重复标签，保持原顺序
        seen = set()
        clean_names = []

        for name in name_list:
            name = str(name).strip()

            if not name:
                continue

            # plant_life -> plant life
            name = name.replace("_", " ")

            if name not in seen:
                clean_names.append(name)
                seen.add(name)

        if not clean_names:
            return f"{self.default_ctx}."

        if len(clean_names) == 1:
            joined_names = clean_names[0]
        elif len(clean_names) == 2:
            joined_names = f"{clean_names[0]} and {clean_names[1]}"
        else:
            joined_names = ", ".join(clean_names[:-1])
            joined_names += f" and {clean_names[-1]}"

        prompt_text = f"{self.ctx_init} {joined_names}."

        return prompt_text

    def replace_underscore(self, name_list):
        """
        输入标签，输出 CLIP token ids。
        """
        normalized_names = self._normalize_name_list(name_list)

        if not normalized_names:
            return self._default_prompt.clone()

        cache_key = tuple(normalized_names)

        if cache_key in self._prompt_cache:
            return self._prompt_cache[cache_key].clone()

        prompt_text = self._build_prompt_sentence(normalized_names)

        prompt_ids = self._tokenize_to_ids(prompt_text)

        if len(self._prompt_cache) < 1000:
            self._prompt_cache[cache_key] = prompt_ids.detach().clone()

        return prompt_ids

    def forward(self, classnames):
        """
        classnames 示例：

        [
            'people male structures female',
            'night sky structures',
            'dog food animals indoor'
        ]

        输出：
        prompts: [B, maxWords] 的 token id tensor
        """
        batch_size = len(classnames)

        if self.batch_buffer is None or self.batch_buffer.size(0) != batch_size:
            self.batch_buffer = torch.empty(
                (batch_size, self.maxWords),
                dtype=torch.long,
                device=self.device
            )

        for i, name_list in enumerate(classnames):
            self.batch_buffer[i] = self.replace_underscore(name_list)

        prompts = self.batch_buffer[:batch_size]

        return prompts

    def debug_prompt_text(self, classnames):
        """
        调试用：查看每个样本最终构造出来的英文 prompt。
        不参与训练。
        """
        prompt_texts = []

        for name_list in classnames:
            prompt_texts.append(self._build_prompt_sentence(name_list))

        return prompt_texts

    def clear_cache(self):
        self._prompt_cache.clear()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def update_default_context(self, new_default_ctx):
        """
        动态更新默认 prompt。
        """
        self.default_ctx = str(new_default_ctx).strip()
        self._default_prompt = self._create_default_prompt()
        self.clear_cache()
 

class CrossAttention(nn.Module):
    def __init__(self, dim_out, num_heads=8):
        super(CrossAttention, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(embed_dim=dim_out, num_heads=num_heads, batch_first=True)
        self.output_linear = nn.Linear(dim_out, dim_out)
        self.ffn = nn.Sequential(
            nn.Linear(dim_out, dim_out * 4),
            nn.GELU(),
            nn.Linear(dim_out * 4, dim_out),
            nn.Dropout(0.1)
        )
        self.layer_norm1 = nn.LayerNorm(dim_out)
        self.layer_norm2 = nn.LayerNorm(dim_out)
        self.dropout = nn.Dropout(0.1)

    def forward(self, query, key, value):
        # 为序列长度添加额外维度（在本例中为1）
        query = query.unsqueeze(1)  # [B, 1, dim_out]
        key = key.unsqueeze(1)      # [B, 1, dim_out]
        value = value.unsqueeze(1)  # [B, 1, dim_out]

        # 多头注意力
        attn_output, attn_weights = self.multihead_attn(query, key, value)  # attn_output: [B, 1, dim_out]

        # 输出线性变换并添加dropout
        attn_output = self.dropout(self.output_linear(attn_output))

        # 与query的残差连接（标准实践）并进行第一层层归一化
        attn_output = self.layer_norm1(attn_output + query)

        # 前馈网络及其残差连接和第二层层归一化
        ffn_output = self.ffn(attn_output)
        output = self.layer_norm2(ffn_output + attn_output)

        # 挤压序列维度
        output = output.squeeze(1)  # [B, dim_out]

        return output

#将高维特征（如CLIP输出的2048维）映射到低维哈希码（如64维），通过线性层 + Dropout + Tanh激活实现。
class LinearHash(nn.Module):

    def __init__(self, inputDim=2048, outputDim=64):
        super(LinearHash, self).__init__()
        self.fc = nn.Linear(inputDim, outputDim)
        self.drop_out = nn.Dropout(p=0.2)
    
    def forward(self, data):
        result = self.fc(data)
        return torch.tanh(self.drop_out(result))



def l2norm(x, eps=1e-8):
    norm = x.pow(2).sum(dim=-1, keepdim=True).clamp(min=eps).sqrt()
    return x / norm

import torch
import torch.nn as nn
import torch.nn.functional as F


class HashConditionedSemanticRetriever(nn.Module):
    """
    Hash-conditioned latent semantic retrieval.

    1. The base hash feature generates view-specific latent queries.
    2. Each latent query retrieves potentially missing evidence
       from pre-hash local tokens.
    3. Different views are conditioned independently.
    """

    def __init__(
        self,
        n_views,
        d_token,
        d_hash,
        d_latent
    ):
        super().__init__()

        self.n_views = n_views
        self.d_latent = d_latent

        # Shared semantic anchors for different latent views.
        self.prototype_bank = nn.Parameter(
            torch.empty(n_views, d_latent)
        )

        # Encode what has already survived hash compression.
        self.hash_encoder = nn.Sequential(
            nn.LayerNorm(d_hash),
            nn.Linear(d_hash, d_latent),
            nn.GELU()
        )

        # Generate view-specific query displacement.
        # Unlike the previous shared FiLM parameters, every latent
        # view receives its own hash-conditioned modulation.
        self.query_router = nn.Linear(
            d_latent,
            n_views * 2 * d_latent
        )

        self.prototype_norm = nn.LayerNorm(d_latent)
        self.token_norm = nn.LayerNorm(d_token)

        self.query_proj = nn.Linear(
            d_latent,
            d_latent,
            bias=False
        )
        self.key_proj = nn.Linear(
            d_token,
            d_latent,
            bias=False
        )
        self.value_proj = nn.Linear(
            d_token,
            d_token,
            bias=False
        )

        self.scale = d_latent ** -0.5

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.prototype_bank)

        nn.init.xavier_uniform_(self.query_proj.weight)
        nn.init.xavier_uniform_(self.key_proj.weight)
        nn.init.xavier_uniform_(self.value_proj.weight)

        # Start from stable shared semantic prototypes.
        nn.init.zeros_(self.query_router.weight)
        nn.init.zeros_(self.query_router.bias)

    def build_queries(self, hash_feat):
        """
        hash_feat: (B, d_hash)
        return:    (B, H, d_latent)
        """

        B = hash_feat.size(0)

        hash_context = self.hash_encoder(hash_feat)

        modulation = self.query_router(hash_context)
        modulation = modulation.view(
            B,
            self.n_views,
            2,
            self.d_latent
        )

        gamma = modulation[:, :, 0, :]
        beta = modulation[:, :, 1, :]

        prototypes = self.prototype_norm(
            self.prototype_bank
        ).unsqueeze(0)

        # Bounded scale modulation prevents unstable query expansion.
        gamma = 0.5 * torch.tanh(gamma)

        queries = prototypes * (1.0 + gamma) + beta

        return queries

    def forward(self, hash_feat, tokens, token_mask=None):
        """
        hash_feat:  (B, d_hash)
        tokens:     (B, N, d_token)
        token_mask: (B, N), True means padding
        """

        B, N, _ = tokens.shape

        queries = self.build_queries(hash_feat)
        tokens = self.token_norm(tokens)

        Q = self.query_proj(queries)
        K = self.key_proj(tokens)
        V = self.value_proj(tokens)

        # (B, H, N)
        scores = torch.einsum(
            "bhd,bnd->bhn",
            Q,
            K
        ) * self.scale

        if token_mask is not None:
            if token_mask.shape != (B, N):
                raise ValueError(
                    f"token_mask must have shape {(B, N)}, "
                    f"got {tuple(token_mask.shape)}"
                )

            token_mask = token_mask.to(
                device=scores.device,
                dtype=torch.bool
            )

            if token_mask.all(dim=1).any():
                raise ValueError(
                    "Each sample must contain at least one valid token."
                )

            scores = scores.masked_fill(
                token_mask.unsqueeze(1),
                torch.finfo(scores.dtype).min
            )

        attention = F.softmax(scores, dim=-1)

        # Retrieve view-specific local semantic evidence.
        evidence = torch.einsum(
            "bhn,bnd->bhd",
            attention,
            V
        )

        return evidence, attention.transpose(1, 2)


class AdaptiveSemanticCompensation(nn.Module):
    """
    Convert retrieved evidence into signed bounded compensation,
    and estimate a sample-specific compensation strength for
    every latent semantic view.
    """

    def __init__(
        self,
        n_views,
        d_token,
        d_hash,
        dropout=0.0
    ):
        super().__init__()

        self.n_views = n_views

        self.residual_adapter = nn.Sequential(
            nn.Linear(d_token, d_hash),
            nn.LayerNorm(d_hash),
            nn.Tanh(),
            nn.Dropout(dropout)
        )

        # The amount of compensation is jointly determined by
        # the current sample and its latent semantic view.
        self.gate_predictor = nn.Sequential(
            nn.LayerNorm(d_hash),
            nn.Linear(d_hash, n_views)
        )

        self.reset_parameters()

    def reset_parameters(self):
        adapter = self.residual_adapter[0]

        nn.init.xavier_uniform_(adapter.weight)
        nn.init.zeros_(adapter.bias)

        gate_layer = self.gate_predictor[-1]

        # Initially preserve the base hash representation.
        nn.init.zeros_(gate_layer.weight)
        nn.init.constant_(gate_layer.bias, -2.0)

    def forward(self, hash_feat, evidence):
        """
        hash_feat: (B, d_hash)
        evidence:  (B, H, d_token)
        """

        residual = self.residual_adapter(evidence)

        # (B, H, 1)
        gate = torch.sigmoid(
            self.gate_predictor(hash_feat)
        ).unsqueeze(-1)

        base_views = hash_feat.unsqueeze(1).expand(
            -1,
            self.n_views,
            -1
        )

        compensated_views = base_views + gate * residual

        return compensated_views, residual, gate


class HLSC(nn.Module):
    """
    Hash-Guided Latent Semantic Compensation.

    Drop-in replacement:
        input and output interfaces remain compatible with
        the previous HLSC implementation.
    """

    def __init__(
        self,
        n_embeds,
        d_token,
        d_out,
        d_hidden,
        dropout=0.0
    ):
        super().__init__()

        self.num_embeds = n_embeds

        self.semantic_retriever = (
            HashConditionedSemanticRetriever(
                n_views=n_embeds,
                d_token=d_token,
                d_hash=d_out,
                d_latent=d_hidden
            )
        )

        self.compensation_fusion = (
            AdaptiveSemanticCompensation(
                n_views=n_embeds,
                d_token=d_token,
                d_hash=d_out,
                dropout=dropout
            )
        )

    def forward(self, out, tokens, token_mask=None):
        """
        out:        (B, d_out)
        tokens:     (B, N, d_token)
        token_mask: (B, N)
        """

        if out.dim() != 2:
            raise ValueError(
                "hash feature must have shape [B, D], "
                f"got {tuple(out.shape)}"
            )

        if tokens.dim() != 3:
            raise ValueError(
                "tokens must have shape [B, N, D], "
                f"got {tuple(tokens.shape)}"
            )

        evidence, attention = self.semantic_retriever(
            out,
            tokens,
            token_mask=token_mask
        )

        views, residual, _ = self.compensation_fusion(
            out,
            evidence
        )

        # Preserve the original three-output interface.
        return views, attention, residual

#PSCH: Prompt Semantic Compensation Hashing for Cross-Modal Retrieval
#基于CLIP预训练模型，构建图像和文本哈希编码器
class PSCH(nn.Module):
    def __init__(self,
                args,
                outputDim=64,
                clipPath=None,
                writer=None,
                saveDir="./result/log",
                logger: logging.Logger=None,
                is_train=True):

        super(PSCH, self).__init__()

        self.args = args
        if not clipPath:
            raise ValueError("clipPath must point to a CLIP ViT-B/32 checkpoint")

        os.makedirs(saveDir, exist_ok=True)

        self.logger = logger if logger is not None else get_logger(
            os.path.join(saveDir, "train.log" if is_train else "test.log")
        )

        self.writer = writer if writer is not None and is_train else get_summary_writer(
            os.path.join(saveDir, "tensorboard")
        )

        # ======================
        # CLIP
        # ======================
        embedDim, self.clip = self.load_clip(clipPath)
        self.freeze_clip()
        self.dataset_name = self.args.dataset
        prompt_device = torch.device(f"cuda:{self.args.device}")
        self.prompt_learner = VLPromptLearner(
            maxWords=self.args.max_words,
            device=prompt_device,
        )
        
        # ======================
        # Hash branch
        # ======================
        self.image_hash = LinearHash(inputDim=embedDim, outputDim=outputDim)
        self.text_hash = LinearHash(inputDim=embedDim, outputDim=outputDim)

        # ======================
        # LSC modules (关键改动)
        # ======================
        self.HLSC_i = HLSC(
            n_embeds=self.args.num_views,
            d_token=768,
            d_out=outputDim,
            d_hidden=768 // 2,
            dropout=0.0
        )

        self.HLSC_t = HLSC(
            n_embeds=self.args.num_views,
            d_token=512,
            d_out=outputDim,
            d_hidden=512 // 2,
            dropout=0.0
        )
        self.cross = CrossAttention(embedDim)
    def freeze_clip(self):
        for name, param in self.clip.named_parameters():
            param.requires_grad = True
            if name.startswith("visual"):
                param.requires_grad = False   # 冻结图像分支
            else:
                param.requires_grad = True    # 训练文本分支
            

    def load_clip(self, clipPath: str) -> tuple:
        try:
            model = torch.jit.load(clipPath, map_location="cpu").eval()
            state_dict = model.state_dict()
        except RuntimeError:
            state_dict = torch.load(clipPath, map_location="cpu")
        
        return state_dict["text_projection"].shape[1], build_model(state_dict)

    
    
    def train(self, mode=True):
        # Keep every registered child (CLIP, HLSC and cross attention included)
        # in the same mode. The previous override silently left HLSC in train
        # mode during validation and did not follow nn.Module.train's API.
        return super().train(mode)
    def encode_image(self, image):

        image_fea, image_re = self.clip.encode_image(image)

        # hash feature (global compressed)
        embed_i = self.image_hash(image_fea)

        # LSC compensation (global + tokens)
        embed_i, _, _ = self.HLSC_i(
            embed_i,
            image_re
        )

        embed_i = l2norm(embed_i)

        return embed_i
    def encode_text(self, text, prompt=None):
        if prompt is not None and not torch.is_tensor(prompt):
            prompt = self.prompt_learner(prompt)

        if prompt is None:
            text_fea, text_re = self.clip.encode_text(text)
            prompt_fea = None
        else:
            text_fea, text_re, prompt_fea = self.clip.encode_text(text, prompt)

        embed_t = self.text_hash(text_fea)

        embed_t, _, _ = self.HLSC_t(
            embed_t,
            text_re,
            token_mask=text.eq(0)
        )

        embed_t = l2norm(embed_t)

        if prompt_fea is None:
            return embed_t
        return embed_t, prompt_fea

    

    def forward(self, image, text,prompt):

        B, _, _, _ = image.shape
        if not torch.is_tensor(prompt):
            prompt = self.prompt_learner(prompt)
        # ======================
        # CLIP forward
        # ======================
        image_fea, image_re = self.clip.encode_image(image)
        text_fea, text_re, prompt_fea = self.clip.encode_text(text, prompt)
        text_fea = self.cross(prompt_fea,text_fea,text_fea) #Prompt-Conditioned Textual Refinement
        # ======================
        # hash branch
        # ======================
        embed_i_1 = self.image_hash(image_fea)
        embed_t_1 = self.text_hash(text_fea)
        # embed_i = embed_i_1.unsqueeze(1).expand(-1, 4, -1)
        # embed_t = embed_t_1.unsqueeze(1).expand(-1, 4, -1)
        
        # ======================
        # LSC compensation
        # ======================
        embed_i, attn_i, _ = self.HLSC_i(
            embed_i_1,
            image_re
        )

        embed_t, attn_t, _ = self.HLSC_t(
            embed_t_1,
            text_re,
            token_mask=text.eq(0)
        )
        aux = {
            "base_i": embed_i_1,
            "base_t": embed_t_1
            
        }        
        return embed_i, embed_t,aux
