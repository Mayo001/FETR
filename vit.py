import torch
from torch import nn

from einops import rearrange, repeat
from einops.layers.torch import Rearrange
# from zeta.nn.embeddings import SinePositionalEmbedding
# from zeta import SinusoidalEmbeddings

# helpers
def pair(t):
    return t if isinstance(t, tuple) else (t, t)

# classes

class SinPositionEncoding(nn.Module):
    def __init__(self, max_sequence_length, d_model, base=10000):
        super().__init__()
        self.max_sequence_length = max_sequence_length
        self.d_model = d_model
        self.base = base

        pe = torch.zeros(self.max_sequence_length, self.d_model, dtype=torch.float) # size(max_sequence_length, d_model)
        exp_1 = torch.arange(self.d_model // 2, dtype=torch.float)
        exp_value = exp_1 / (self.d_model / 2)
        alpha = 1 / (self.base ** exp_value) # size(dmodel/2)
        out = torch.arange(self.max_sequence_length, dtype=torch.float)[:, None] @ alpha[None, :] # size(max_sequence_length, d_model/2)
        
        embedding_sin = torch.sin(out)
        embedding_cos = torch.cos(out)
        
        pe[:, 0::2] = embedding_sin
        pe[:, 1::2] = embedding_cos
        self.pe = nn.Parameter(pe, requires_grad=False)
  
    def forward(self, x):
        return x + self.pe


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim = -1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(nn.Module):
    # https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/vit.py
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout),
                FeedForward(dim, mlp_dim, dropout = dropout)
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        return self.norm(x)

class ViT(nn.Module):
    def __init__(self, *, image_size, patch_size, dim, depth, heads, mlp_dim, pool = 'cls', channels = 3, dim_head = 64, dropout = 0., emb_dropout = 0.):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_height, p2 = patch_width),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        # self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.pe = SinPositionEncoding(int((image_size//patch_size) ** 2 + 1), dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        # self.encoderlayer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=mlp_dim, batch_first=True, dropout=dropout, norm_first=True)
        # self.encoder = nn.TransformerEncoder(num_layers=depth, encoder_layer=self.encoderlayer)

        # self.decoderlayer = nn.TransformerDecoderLayer(d_model=dim, nhead=heads, dim_feedforward=mlp_dim, batch_first=True, dropout=dropout, norm_first=True)
        # self.decoder = nn.TransformerDecoder(num_layers=depth, decoder_layer=self.decoderlayer)

        self.pool = pool


    def forward(self, img):
        x = self.to_patch_embedding(img)
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b = b)
        x = torch.cat((cls_tokens, x), dim=1)
        x = self.pe(x)
        x = self.dropout(x)

        x = self.transformer(x)
        # mem = self.encoder(x)
        # x = self.decoder(cls_tokens, mem)

        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]
        return x
    

class CNNBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None):

        super(CNNBlock, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(inplanes, planes, 3,stride,padding=1),
            nn.BatchNorm1d(planes, track_running_stats=True),
            nn.ReLU(inplace=True)
            # nn.PReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(planes, planes, 3, padding=1),
            nn.BatchNorm1d(planes, track_running_stats=True)
        )
        # self.relu = nn.PReLU()
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.dropout = nn.Dropout1d(p=0.2)
        
    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.dropout(out)
        out = self.conv2(out)
        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out



class ViTAir(nn.Module):
    def __init__(self, base_dim, vit_depth=4, heads_num=3):
        super(ViTAir,self).__init__()
        self.base_dim = base_dim
        self.heads = heads_num
        self.dim_head = self.base_dim // self.heads
        self.mlp_dim = int(base_dim * 4)
        self.vit_depth = vit_depth

        self.vit = ViT(image_size=112, patch_size=8, dim=self.base_dim, dim_head=self.dim_head, depth=self.vit_depth, heads=self.heads, mlp_dim=self.mlp_dim, dropout=0)
        self.layer1 = CNNBlock(self.base_dim, self.base_dim, stride=1,
                     downsample=None
                     )
        self.layer2 = CNNBlock(self.base_dim, self.base_dim * 2, stride=2,
                     downsample=nn.Sequential(
                            nn.Conv1d(self.base_dim, self.base_dim *2,
                                    kernel_size=1, stride=2, bias=False),
                            nn.BatchNorm1d(self.base_dim * 2, track_running_stats=True)
                        )
                     )
        self.layer3 = CNNBlock(self.base_dim * 2, self.base_dim * 2, stride=1,
                     downsample=None
                     )
        self.layer4 = CNNBlock(self.base_dim * 2, self.base_dim * 4,stride=2,
                     downsample=nn.Sequential(
                            nn.Conv1d(self.base_dim * 2, self.base_dim * 4,
                                    kernel_size=1, stride=2, bias=False),
                            nn.BatchNorm1d(self.base_dim * 4, track_running_stats=True)
                        )
                     )
        self.fc = nn.Linear(self.base_dim * 4, 256)
        self.fingertip_loc = nn.Linear(self.base_dim, 2)
        
        

    def forward(self, x):
        b, c, t, h, w = x.shape
        x = rearrange(x, 'b c t h w -> (b t) c h w')
        x = self.vit(x)
        finger_loc = self.fingertip_loc(rearrange(x, '(b t) d -> b t d', b=b))
        x = rearrange(x, '(b t) d -> b d t', b=b)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = rearrange(x, 'b d t -> b t d')
        x = self.fc(x)
        return x, finger_loc

if __name__=='__main__':
    # model = ViT(image_size=112,patch_size=8,num_classes=2,dim=64, depth=4, heads=2, mlp_dim=256).cuda()
    # print(model(torch.ones((2,3,112,112)).cuda()))
    net = ViTAir(144, vit_depth=4)
    num_params = sum(param.numel() for param in net.parameters())
    print(num_params)