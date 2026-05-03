from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import os
import math
import torch
import cv2
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet50
from einops import rearrange, repeat
from timm.layers.weight_init import trunc_normal_
from ViT_model import VisionTransformer
from utils import compute_rotation_matrix_from_ortho6d
import matplotlib.pyplot as plt
from PIL import Image
import io
import seaborn as sns
import numpy as np

import mamba_vision

MIN_NUM_PATCHES = 16
BN_MOMENTUM = 0.1


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class PreNorm(nn.Module):
    def __init__(self, dim, fn, fusion_factor=1):
        super().__init__()
        self.norm = nn.LayerNorm(dim * fusion_factor)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dropout=0., num_ori_tokens=None, scale_with_head=False, show_heatmap=False,n_dep=0, image=None):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5 if scale_with_head else dim ** -0.5
        self.image=image
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(dropout)
        )
        self.show_heatmap = show_heatmap
        self.num_ori_tokens = num_ori_tokens
        self.n_dep = n_dep
        self.img_size=224
        self.attn_weights = None 

    def plot_attention(self, attn, type="single head", head_index=5):
        if not os.path.exists('final/vis'):
            os.makedirs('final/vis')
        if type == "single head":
            values = attn[0,head_index,0:self.num_ori_tokens,0:self.num_ori_tokens].detach().cpu()
        else: # all heads
            values = torch.sum(attn,dim=1)
            values = values[0, 0:self.num_ori_tokens, 0:self.num_ori_tokens].detach().cpu()

        fig = plt.figure()
        sns.heatmap(values, cmap='plasma')
        fig.savefig(f"./final/vis/attention interaction in layer {self.n_dep+1}.png", bbox_inches='tight')
        #plt.show()
    
    def overlay_attention(self, attn, orig_img):
        os.makedirs("final/vis", exist_ok=True)
        attn_b0 =attn[0].max(dim=0)[0]# attn[0].mean(dim=0)  # [N, N]

        N = attn_b0.shape[0]
        num_ori_tokens = 9
        num_patches = N - num_ori_tokens
        side = int(math.sqrt(num_patches))  # 14 for 196 patches

        # ---- 準備輸入圖片 ----
        if isinstance(orig_img, torch.Tensor):
            _img = (orig_img.clamp(0,1).permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
            orig = _img[:, :, ::-1]  # RGB→BGR
        elif isinstance(orig_img, Image.Image):
            orig = cv2.cvtColor(np.array(orig_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        else:
            raise TypeError("orig_img 必須是 torch.Tensor 或 PIL.Image")

        orig = cv2.resize(orig, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        # ---- 保存單獨的 9 個 heatmap ----
        heatmaps = []
        for ori_idx in range(num_patches, N):  # 取 orientation tokens
            attn_to_patches = attn_b0[ori_idx ,:num_patches]  # (196,)

            # reshape → patch grid
            heatmap_2d = attn_to_patches.reshape(side, side)

            # upscale 到輸入大小
            heatmap_2d = heatmap_2d.unsqueeze(0).unsqueeze(0)
            heatmap_2d = F.interpolate(
                heatmap_2d, size=(self.img_size, self.img_size),
                mode='bilinear', align_corners=False
            ).squeeze().detach().cpu().numpy()

            # normalize
            hmin, hmax = float(heatmap_2d.min()), float(heatmap_2d.max())
            if hmax - hmin < 1e-12:
                heatmap_2d = np.zeros_like(heatmap_2d, dtype=np.float32)
            else:
                heatmap_2d = (heatmap_2d - hmin) / (hmax - hmin)

            heatmaps.append(heatmap_2d)

            # 顏色化 + 疊加
            heatmap_color = cv2.applyColorMap((heatmap_2d * 255).astype(np.uint8), cv2.COLORMAP_JET)
            overlay_bgr = cv2.addWeighted(orig, 0.6, heatmap_color, 0.4, 0)

            overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
            Image.fromarray(overlay_rgb).save(f"final/vis/attn_layer{self.n_dep+1}_ori_{ori_idx - num_patches + 1}.png")
        
        # stacked = np.stack(heatmaps, axis=0)   # (9, H, W)
        # # 全域正規化到 [0,1]
        # gmin, gmax = stacked.min(), stacked.max()
        # stacked = (stacked - gmin) / (gmax - gmin + 1e-8)
        # ---- 聚合 9 個 heatmap (平均) ----
        agg_heatmap = np.max(np.stack(heatmaps, axis=0), axis=0)#mean
        agg_color = cv2.applyColorMap((agg_heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay_bgr = cv2.addWeighted(orig, 0.6, agg_color, 0.4, 0)
        overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

        Image.fromarray(overlay_rgb).save(f"final/vis/attn_layer{self.n_dep+1}_ori_aggregate.png")

    def forward(self, x, mask=None):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)
        # qkv = rearrange(qkv, 'b n (three h d) -> three b n h d', three=3, h=h)
        # q, k, v = qkv[0].contiguous(), qkv[1].contiguous(), qkv[2].contiguous()
        
        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale
        mask_value = -torch.finfo(dots.dtype).max

        if mask is not None:
            mask = F.pad(mask.flatten(1), (1, 0), value=True)
            assert mask.shape[-1] == dots.shape[-1], 'mask has incorrect dimensions'
            mask = mask[:, None, :] * mask[:, :, None]
            dots.masked_fill_(~mask, mask_value)
            del mask

        attn = dots.softmax(dim=-1)
        self.attn_weights = attn
        if self.show_heatmap == True:
            self.overlay_attention(attn,self.image)
            self.plot_attention(attn)

        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        #out = flash_attn_func(q.to(torch.float16), k.to(torch.float16), v.to(torch.float16), dropout_p=0.0, causal=False)
        out = rearrange(out, 'b h n d -> b n (h d)')
        #out = rearrange(out, 'b h n d -> b h (n d)').to(torch.float32)
        out = self.to_out(out)
        return out
    
class Mambalayer(nn.Module):
    def __init__(self, dim, depth=1, **kwargs):
        super().__init__()
        self.depth = depth
        self.layers = nn.Sequential(
            mamba_vision.MambaVisionMixer(d_model=dim,d_state=8,d_conv=3, expand=1, **kwargs)
        )

    def forward(self, x, **kwargs):
        for i in range(self.depth):
            x = self.layers(x, **kwargs)
        return x

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, mlp_dim, dropout, num_ori_tokens=None,
                 all_attn=False, scale_with_head=False, show_heatmap=False, image=None):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.all_attn = all_attn
        self.num_ori_tokens = num_ori_tokens
        self.outputs = {}
        for n_dep in range(depth):
            if n_dep > 0:
                self.layers.append(Residual(PreNorm(dim, mamba_vision.MambaVisionMixer
                                        (d_model=dim, 
                                          d_state=8,  
                                          d_conv=3,    
                                          expand=1,
                                          heatmap=show_heatmap,
                                          image=image
                                          ))))
            else:
                self.layers.append(Residual(PreNorm(dim, Attention
                                            (dim, heads=heads, dropout=dropout, 
                                            num_ori_tokens=num_ori_tokens, 
                                            scale_with_head=scale_with_head, 
                                            show_heatmap=show_heatmap, n_dep=n_dep, image=image))))
            self.layers.append(Residual(PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))))

    def forward(self, x, pos=None):
        for idx, layer in enumerate(self.layers):
            if idx > 0 and self.all_attn:
                x[:, self.num_ori_tokens:] += pos
            x = layer(x)
            torch.cuda.empty_cache()
        return x


class Orientation_Blocks(nn.Module):
    """
    feature extractor (ViT) -> Orientation_Blocks -> outputs in all regions
    """
    def __init__(self, *, num_ori_tokens, dim, depth, heads, mlp_dim,
                 dropout=0., emb_dropout=0., pos_embedding_type="learnable",
                 ViT_feature_dim, ViT_feature_num, w, h, heatmap_view=False ,similarly_view=False, image=None):
        """
        inference_view: In inference stage, for a single image input, show the ori_tokens similarity matrix
        and the attention interactions of the learned ori_tokens in each Transformer layer.
        """
        super().__init__()
        patch_dim = ViT_feature_dim
        self.inplanes = 64
        self.num_ori_tokens = num_ori_tokens
        self.num_patches = ViT_feature_num
        self.pos_embedding_type = pos_embedding_type
        self.all_attn = (self.pos_embedding_type == "sine-full")

        self.ori_tokens = nn.Parameter(torch.zeros(1, self.num_ori_tokens, dim))

        self._make_position_embedding(w, h, dim, pos_embedding_type)

        self.patch_to_embedding = nn.Linear(patch_dim, dim)
        self.dropout = nn.Dropout(emb_dropout)
        self.heatmap_view = heatmap_view
        self.similarly_view = similarly_view

        self.transformer = Transformer(dim, depth, heads, mlp_dim, dropout, num_ori_tokens=num_ori_tokens,
                                       all_attn=self.all_attn, show_heatmap=self.heatmap_view, image=image)

        self.to_ori_token = nn.Identity()

        self.to_dir_6_d = nn.Sequential(
            nn.Linear(dim, 6)
        )

    def _make_position_embedding(self, w, h, d_model, pe_type='sine'):
        '''
        d_model: embedding size in transformer encoder
        '''
        assert pe_type in ['none', 'learnable', 'sine', 'sine-full']
        if pe_type == 'none':
            self.pos_embedding = None
            print("==> Without any PositionEmbedding~")
        else:
            if pe_type == 'learnable':
                self.pos_embedding = nn.Parameter(torch.zeros(1, self.num_patches + self.num_ori_tokens, d_model))
                trunc_normal_(self.pos_embedding, std=.02)
                print("==> Add Learnable PositionEmbedding~")
            else:
                self.pos_embedding = nn.Parameter(
                    self._make_sine_position_embedding(d_model),
                    requires_grad=False)
                print("==> Add Sine PositionEmbedding~")

    def _make_sine_position_embedding(self, d_model, temperature=10000,
                                      scale=2 * math.pi):
        h, w = self.pe_h, self.pe_w
        area = torch.ones(1, h, w)  # [b, h, w]
        y_embed = area.cumsum(1, dtype=torch.float32)
        x_embed = area.cumsum(2, dtype=torch.float32)

        one_direction_feats = d_model // 2

        eps = 1e-6
        y_embed = y_embed / (y_embed[:, -1:, :] + eps) * scale
        x_embed = x_embed / (x_embed[:, :, -1:] + eps) * scale

        dim_t = torch.arange(one_direction_feats, dtype=torch.float32)
        dim_t = temperature ** (2 *torch.div(dim_t, 2, rounding_mode='floor') / one_direction_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack(
            (pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack(
            (pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        pos = pos.flatten(2).permute(0, 2, 1)
        return pos

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=BN_MOMENTUM),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def _init_weights(self, m):
        print("Initialization...")
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def plot_sim_matrix(self, A, type="cos-similarity"):
        """
        visualize the similarity matrix of orientation tokens
        type: "softmax/cos-similarity"
        """
        assert type == "softmax" or type == "cos-similarity", "please use correct type. (softmax/cos-similarity)"

        if not os.path.exists('final/vis'):
            os.makedirs('final/vis')

        if type=="softmax":
            in_pro = A.mm(A.T) / math.sqrt(A.shape[1])
            prob = F.softmax(in_pro, dim=0)
            fig = plt.figure()
            sns.heatmap(prob, cmap='plasma')
            fig.savefig("./final/vis/softmax_similarity_matrix_of_ori_tokens.png", bbox_inches='tight')
            #plt.show()
        elif type=="cos-similarity":
            a = (A / torch.norm(A, dim=-1, keepdim=True) )[0,...]
            similarity = torch.mm(a, a.T)
            fig = plt.figure()
            sns.heatmap(similarity, cmap='plasma') # options: YlGnBu plasma
            fig.savefig("./final/vis/cos_similarity_matrix_of_ori_tokens.png", bbox_inches='tight')
            #plt.show()

    def forward(self, features, mask=None):
        """
        feature extractor (ViT) -> add ori_tokens -> Orientation_Blocks -> outputs in all regions
        """
        # show ori_tokens similarity matrix
        if self.similarly_view == True:
            self.plot_sim_matrix(self.ori_tokens.cpu())
        # transformer features
        x = self.patch_to_embedding(features) # shape [batch_size, channel=197, dim=192]
        b, n, _ = x.shape

        # add learnable orientation tokens
        ori_tokens = repeat(self.ori_tokens, '() n d -> b n d', b=b)

        # add pos_embedding
        if self.pos_embedding_type in ["sine", "sine-full"]:
            x += self.pos_embedding[:, :n]
            x = torch.cat((ori_tokens, x), dim=1)
        elif self.pos_embedding_type == "learnable":
            x = torch.cat((ori_tokens, x), dim=1)
            x += self.pos_embedding[:, :(n + self.num_ori_tokens)]

        x = self.dropout(x)

        # feature extractor (ViT) -> Orientation_Blocks
        x = self.transformer(x, self.pos_embedding)

        # Orientation_Blocks -> outputs in all regions
        dir_tokens = self.to_ori_token(x[:, 0:self.num_ori_tokens])
        dir_6_d = self.to_dir_6_d(dir_tokens)

        # convert to rotation matrices
        batch_size, num_ori_tokens, d = dir_6_d.size()
        x_reshaped = dir_6_d.view(-1, d)
        ori_9_d = compute_rotation_matrix_from_ortho6d(x_reshaped)

        # reshape to [batch_size, num_ori_tokens, 3d, 3d]
        ori_9_d = ori_9_d.view(batch_size, num_ori_tokens, 3,3)

        return ori_9_d



class TokenHPE(nn.Module):

    def __init__(self, num_ori_tokens=9,
                 encoder_depth=12, decoder_depth=3, heads=12, embedding='sine-full', ViT_weights='',
                 dim=128, mlp_ratio=3, heatmap_view=False ,similarly_view=False , ffn_rest=1, image=None
                 ):
        super(TokenHPE, self).__init__()
        img_size=224
        # Feature extractor (ViT)
        # VisionTransformer implemented by rwightman:
        # https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
        # use vit_base_patch16_224_in21k
        self.feature_extractor = VisionTransformer(
                              img_size=img_size,
                              patch_size=16,  #patch_size,16
                              embed_dim=768,  #embdim,192
                              depth=encoder_depth,
                              num_heads=12,
                              representation_size=None,
                              mlp_head=False,
                              ffn_rest=ffn_rest
                              )
        # whether to use intermediate weights
        if ViT_weights != "":
            assert os.path.exists(ViT_weights), "weights file: '{}' not exist.".format(ViT_weights)
            weights_dict = torch.load(ViT_weights, map_location="cuda")
            weights_dict = weights_dict['model_state_dict']
            new_weights_dict={}
            for k in list(weights_dict.keys()):
                if "feature_extractor" in k :
                    new_weights_dict[k.split('.',1)[1]] = weights_dict.pop(k)
            print("use pretrained feature extractor (ViT) weights!")
            print(self.feature_extractor.load_state_dict(new_weights_dict, strict=False))

        # Transformer blocks with orientation tokens
        self.Ori_blocks = Orientation_Blocks(
                                         num_ori_tokens=num_ori_tokens,
                                         dim=dim,
                                         ViT_feature_dim=768,
                                         ViT_feature_num=197,
                                         w=14,
                                         h=14,
                                         depth=decoder_depth,
                                         heads=heads,
                                         mlp_dim=dim * mlp_ratio,
                                         pos_embedding_type=embedding,
                                         similarly_view=similarly_view,
                                         heatmap_view=heatmap_view,
                                         image=image
                                         )

        self.mlp_head = nn.Sequential(
            nn.Linear(num_ori_tokens*9, num_ori_tokens*27),
            nn.Tanh(),
            nn.Linear(num_ori_tokens*27, 6)
        )

    def forward(self, x):
        """
        TokenHPE pipeline
        feature extractor (ViT) -> Orientation_Blocks -> outputs in all regions
        -> MLP head -> prediction: [pred, ori_9_d]
        """
        # feature extractor (ViT)
        x = self.feature_extractor(x) # outputs: [batch_size, channel=197, dim = 768]
        s_feat = x 
        # Orientation_Blocks
        ori_9_d = self.Ori_blocks(x) # [batch_size, num_ori_tokens, 3d, 3d]

        # feed to mlp head
        x = rearrange(ori_9_d, 'batch oris d_1 d_2-> batch (oris d_1 d_2)')

        x = self.mlp_head(x)

        pred = compute_rotation_matrix_from_ortho6d(x)

        return pred, ori_9_d, s_feat
    

class Hopenet(nn.Module):
    def __init__(self, block, layers, num_regions=9):
        super(Hopenet, self).__init__()
        self.inplanes = 64
        self.num_regions = num_regions

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Global rotation 預測用 6D representation
        self.fc_6d = nn.Linear(512 * block.expansion, 6)

        # Region rotation 預測：每個區域 6D
        self.fc_region_rot = nn.Linear(512 * block.expansion, num_regions * 6)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def compute_rotation_matrix_from_6d(self, pose_6d):
        x_raw = pose_6d[:, 0:3]
        y_raw = pose_6d[:, 3:6]

        x = F.normalize(x_raw, dim=1)
        z = F.normalize(torch.cross(x, y_raw, dim=1), dim=1)
        y = torch.cross(z, x, dim=1)

        rot_mat = torch.stack([x, y, z], dim=-1)  # (B, 3, 3)
        return rot_mat

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        feat = x  # 中間特徵：供蒸餾或其他使用 [B, 2048, 7, 7]

        x = self.avgpool(x)  # [B, 2048, 1, 1]
        x = x.view(x.size(0), -1)  # [B, 2048]

        # === Global rotation ===
        pose_6d = self.fc_6d(x)               # [B, 6]
        pred = self.compute_rotation_matrix_from_6d(pose_6d)  # [B, 3, 3]

        # === Region-wise rotation ===
        region_6d = self.fc_region_rot(x).view(-1, self.num_regions, 6)  # [B, 9, 6]
        region_rotmats = []

        for i in range(self.num_regions):
            a1 = region_6d[:, i, 0:3]
            a2 = region_6d[:, i, 3:6]
            b1 = F.normalize(a1, dim=1)
            b2 = F.normalize(a2 - torch.sum(b1 * a2, dim=1, keepdim=True) * b1, dim=1)
            b3 = torch.cross(b1, b2, dim=1)
            region_rot = torch.stack([b1, b2, b3], dim=2)  # [B, 3, 3]
            region_rotmats.append(region_rot)

        ori_9_d = torch.stack(region_rotmats, dim=1)  # [B, 9, 3, 3]

        return pred, ori_9_d, feat

class hopeold(nn.Module):
    # Hopenet with 3 output layers for yaw, pitch and roll
    # Predicts Euler angles by binning and regression with the expected value
    def __init__(self, block, layers, num_bins):
        self.inplanes = 64
        super(hopeold, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AvgPool2d(7)
        self.fc_yaw = nn.Linear(512 * block.expansion, num_bins)
        self.fc_pitch = nn.Linear(512 * block.expansion, num_bins)
        self.fc_roll = nn.Linear(512 * block.expansion, num_bins)

        # Vestigial layer from previous experiments
        self.fc_finetune = nn.Linear(512 * block.expansion + 3, 3)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        pre_yaw = self.fc_yaw(x)
        pre_pitch = self.fc_pitch(x)
        pre_roll = self.fc_roll(x)

        return pre_yaw, pre_pitch, pre_roll

class L2Normalize(nn.Module):
    def forward(self, x):
        return F.normalize(x, p=2, dim=1)


def orthonormalize(x_axis, y_axis, z_axis=None):
    
    x_axis = F.normalize(x_axis, dim=1)
    y_axis = F.normalize(y_axis - torch.sum(x_axis * y_axis, dim=1, keepdim=True) * x_axis, dim=1)
    if z_axis is None:
        z_axis = torch.cross(x_axis, y_axis, dim=1)
    return torch.stack([x_axis, y_axis, z_axis], dim=2)  # (B, 3, 3)


class TriNet(nn.Module):
    def __init__(self, backbone='resnet50', pretrained=True, num_regions=9):
        super(TriNet, self).__init__()
        self.num_regions = num_regions

        # 特徵擷取 backbone
        resnet = resnet50(pretrained=pretrained)
        self.features = nn.Sequential(*list(resnet.children())[:-2])  # [B, 2048, 7, 7]
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))  # [B, 2048, 1, 1]
        self.flatten = nn.Flatten()  # [B, 2048]

        # Global rotation 預測三軸向量
        self.fc_x = nn.Linear(2048, 3)
        self.fc_y = nn.Linear(2048, 3)
        self.fc_z = nn.Linear(2048, 3)
        self.l2norm = L2Normalize()

        # 每個區域預測一個 rotation（每個 rotation 有 6 維 → 6D representation）
        self.fc_region_rot = nn.Linear(2048, self.num_regions * 6)

    def forward(self, x):
        x = self.features(x)            # [B, 2048, 7, 7]
        feat = x
        x = self.global_pool(x)        # [B, 2048, 1, 1]
        x = self.flatten(x)            # [B, 2048]
        
        # Global rotation
        x_axis = self.l2norm(self.fc_x(x))  # [B, 3]
        y_axis = self.l2norm(self.fc_y(x))  # [B, 3]
        z_axis = self.l2norm(self.fc_z(x))  # [B, 3]
        global_rotmat = orthonormalize(x_axis, y_axis, z_axis)  # [B, 3, 3]

        # Region rotations
        region_6d = self.fc_region_rot(x).view(-1, self.num_regions, 6)  # [B, R, 6]
        region_rotmats = []

        for i in range(self.num_regions):
            a1 = region_6d[:, i, 0:3]
            a2 = region_6d[:, i, 3:6]
            b1 = F.normalize(a1, dim=1)
            b2 = F.normalize(a2 - torch.sum(b1 * a2, dim=1, keepdim=True) * b1, dim=1)
            b3 = torch.cross(b1, b2, dim=1)
            region_rot = torch.stack([b1, b2, b3], dim=2)  # [B, 3, 3]
            region_rotmats.append(region_rot)

        region_rotmats = torch.stack(region_rotmats, dim=1)  # [B, R, 3, 3]

        return global_rotmat, region_rotmats, feat