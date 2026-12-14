# original: https://pytorch.org/docs/stable/_modules/torchvision/models/video/resnet.html
# modified by UHKIM 20.05.07

import torch
import torch.nn as nn
from options import AirTypingOptions
from einops import rearrange, einsum
from selfy import SELFYBlock

options = AirTypingOptions()
opts = options.parse()

__all__ = ['r2d', 'r3d', 'mc3', 'rmc3', 'r2plus1d']
TRACK_RUNNING = opts.track_running
NUM_LAYER = opts.num_res_layer
STEM_TEMPORAL_KERNEL = 1 if opts.data_type == 'korean' and NUM_LAYER == 2 else 3


class Conv3DSimple(nn.Conv3d):
    def __init__(self,
                 in_planes,
                 out_planes,
                 midplanes=None,
                 stride=1,
                 padding=1):
        super(Conv3DSimple, self).__init__(
            in_channels=in_planes,
            out_channels=out_planes,
            kernel_size=(3, 3, 3),
            stride=stride,
            padding=padding,
            bias=False)

    @staticmethod
    def get_downsample_stride(stride):
        return (stride, stride, stride)


class Conv2Plus1D(nn.Sequential):

    def __init__(self,
                 in_planes,
                 out_planes,
                 midplanes,
                 stride=1,
                 padding=1):
        super(Conv2Plus1D, self).__init__(
            nn.Conv3d(in_planes, midplanes, kernel_size=(1, 3, 3),
                      stride=(1, stride, stride), padding=(0, padding, padding),
                      bias=False),
            nn.BatchNorm3d(midplanes, track_running_stats=TRACK_RUNNING),
            nn.ReLU(inplace=True),
            nn.Conv3d(midplanes, out_planes, kernel_size=(3, 1, 1),
                      stride=(stride, 1, 1), padding=(padding, 0, 0),
                      bias=False))

    @staticmethod
    def get_downsample_stride(stride):
        return (stride, stride, stride)


class Conv3DNoTemporal(nn.Conv3d):

    def __init__(self,
                 in_planes,
                 out_planes,
                 midplanes=None,
                 stride=1,
                 padding=1):
        super(Conv3DNoTemporal, self).__init__(
            in_channels=in_planes,
            out_channels=out_planes,
            kernel_size=(1, 3, 3),
            stride=(1, stride, stride),
            padding=(0, padding, padding),
            bias=False)

    @staticmethod
    def get_downsample_stride(stride):
        return (1, stride, stride)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, conv_builder, stride=1, downsample=None):
        midplanes = (inplanes * planes * 3 * 3 * 3) // (inplanes * 3 * 3 + 3 * planes)

        super(BasicBlock, self).__init__()
        self.conv1 = nn.Sequential(
            conv_builder(inplanes, planes, midplanes, stride),
            nn.BatchNorm3d(planes, track_running_stats=TRACK_RUNNING),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            conv_builder(planes, planes, midplanes),
            nn.BatchNorm3d(planes, track_running_stats=TRACK_RUNNING)
        )
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.conv2(out)
        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, conv_builder, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        midplanes = (inplanes * planes * 3 * 3 * 3) // (inplanes * 3 * 3 + 3 * planes)

        # 1x1x1
        self.conv1 = nn.Sequential(
            nn.Conv3d(inplanes, planes, kernel_size=1, bias=False),
            nn.BatchNorm3d(planes, track_running_stats=TRACK_RUNNING),
            nn.ReLU(inplace=True)
        )
        # Second kernel
        self.conv2 = nn.Sequential(
            conv_builder(planes, planes, midplanes, stride),
            nn.BatchNorm3d(planes, track_running_stats=TRACK_RUNNING),
            nn.ReLU(inplace=True)
        )
        # 1x1x1
        self.conv3 = nn.Sequential(
            nn.Conv3d(planes, planes * self.expansion, kernel_size=1, bias=False),
            nn.BatchNorm3d(planes * self.expansion, track_running_stats=TRACK_RUNNING)
        )
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class BasicStem(nn.Sequential):
    """The default conv-batchnorm-relu stem
    """

    def __init__(self):
        super(BasicStem, self).__init__(
            nn.Conv3d(3, 64, kernel_size=(STEM_TEMPORAL_KERNEL, 7, 7), stride=(1, 2, 2),
                      padding=(1, 3, 3), bias=False),
            nn.BatchNorm3d(64, track_running_stats=TRACK_RUNNING),
            nn.ReLU(inplace=True))


class R2Plus1dStem(nn.Sequential):
    """R(2+1)D stem is different than the default one as it uses separated 3D convolution
    """

    def __init__(self):
        super(R2Plus1dStem, self).__init__(
            nn.Conv3d(3, 45, kernel_size=(1, 7, 7),
                      stride=(1, 2, 2), padding=(0, 3, 3),
                      bias=False),
            nn.BatchNorm3d(45, track_running_stats=TRACK_RUNNING),
            nn.ReLU(inplace=True),
            nn.Conv3d(45, 64, kernel_size=(3, 1, 1),
                      stride=(1, 1, 1), padding=(1, 0, 0),
                      bias=False),
            nn.BatchNorm3d(64, track_running_stats=TRACK_RUNNING),
            nn.ReLU(inplace=True))


class VideoResNet(nn.Module):

    def __init__(self, block, conv_makers, layers,
                 stem, num_classes=256, zero_init_residual=False):
        """Generic resnet video generator.

        Args:
            block (nn.Module): resnet building block
            conv_makers (list(functions)): generator function for each layer
            layers (List[int]): number of blocks per layer
            stem (nn.Module, optional): Resnet stem, if None, defaults to conv-bn-relu. Defaults to None.
            num_classes (int, optional): Dimension of the final FC layer. Defaults to 400.
            zero_init_residual (bool, optional): Zero init bottleneck residual BN. Defaults to False.
        """
        super(VideoResNet, self).__init__()
        self.inplanes = 64
        # self.reduce_dim = PCA(n_components=64)
        # self.reduce_dim = nn.Sequential(
        #     nn.Linear(in_features=384, out_features=64),
        #     nn.ReLU()
        # )
        
        # self.reduce_dim = nn.Sequential(
        #     nn.ConvTranspose2d(in_channels=384, out_channels=64, kernel_size=3, stride=2, padding=1, output_padding=1),
        # )
        self.stem = stem()

        self.layer1 = self._make_layer(block, conv_makers[0], 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, conv_makers[1], 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, conv_makers[2], 256, layers[2], stride=1)  # original stride: 2
        self.layer4 = self._make_layer(block, conv_makers[3], 512, layers[3], stride=2)
        self.maxpool = nn.MaxPool3d((2, 3, 3))  # else (3, 3, 3)
        self.avgpool = nn.AvgPool3d((2, 3, 3))
        self.adaptive_avgpool = nn.AdaptiveAvgPool3d((None, 1, 1))
        self.adaptive_maxpool = nn.AdaptiveMaxPool3d((None, 1, 1))
        # self.sar = ParallelSARDecoder()
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        self.selfy = SELFYBlock(128, 128, window=[7,3,3])
        # self.cam = CAM(in_channels=512, maxT=24, depth=4, num_channels=256)
        # self.embedding = nn.Embedding(29, 128) # pad / a-z / end(27) / start(28)
        # self.decoder = nn.LSTM(128, 128, bidirectional=False, batch_first=True, num_layers=2)
        # self.temporal_attn = TemporalAttn()
        # self.special_attn = SpecialAttn()
        # init weights
        self._initialize_weights()
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
        # self.dinov2_vits14 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        # for dino_param in self.dinov2_vits14.parameters():
        #     dino_param.requires_grad = False

    def forward(self, x, x_lens=None, label=None):
        b, c, l, h, w = x.shape
        # x = rearrange(x, 'b c l h w -> (b l) c h w')
        # x = self.dinov2_vits14.get_intermediate_layers(x,reshape=True)[0]
        # x = rearrange(x, 'bl c h w -> bl h w c')
        # x = torch.from_numpy(self.reduce_dim.fit_transform(x).astype(np.float32)).cuda()
        # x = self.reduce_dim(x)
        x = self.stem(x)  # input: [batch, 3-channels, seq_len, H=112, W=112]  output: [batch, 64, seq_len, H/2=56, W/2=56]
        # x = rearrange(x, '(b l) c h w -> b c l h w', b=b,l=l).contiguous()
        x = self.layer1(x) # input: [batch, 64, seq_len, H/2=56, W/2=56]  output: [batch, 64, seq_len, H/2=56, W/2=56]
        x = self.layer2(x) # input: [batch, 64, seq_len, H/2=56, W/2=56]  output: [batch, 128, seq_len/2, H/4=28, W/4=28]
        x = self.selfy(x)
        if opts.model_type == "r3d" or opts.model_type == "twoplusone":
            pass
        else:
            if opts.pooling_type == "max":
                x = self.maxpool(x)
            elif opts.pooling_type == "average":
                x = self.avgpool(x)
        x = self.layer3(x) # input: [batch, 128, seq_len/2, H/4=28, W/4=28]  output: [batch, 256, seq_len/2, H/4=28, W/4=28]
        x = self.layer4(x) # input: [batch, 256, seq_len/2, H/4=28, W/4=28]  output: [batch, 512, seq_len/4, H/8=14, W/8=14]
        if opts.pooling_type == "average":
            x = self.adaptive_avgpool(x).squeeze(-1).squeeze(-1) # input: [batch, 512, seq_len/4, H/8=14, W/8=14]  output: [batch, 512, seq/4, 1, 1]
        elif opts.pooling_type == "max":
            x = self.adaptive_maxpool(x).squeeze(-1).squeeze(-1)
        x = rearrange(x, 'b c l -> b l c')
        # Flatten the layer to fc
        # x = x.squeeze(-1).squeeze(-1).permute(0, 2, 1) # input: [batch, 512, seq/4, 1 ,1]  output: [batch, seq/4, 512]
        # x, _ = self.pre_lstm(features)
        """
        if self.training:
            decoder_input = self.embedding(label[:,:-1]) 
            query, _ = self.decoder(decoder_input)
            x = self.temporal_attn(x, x_lens, query)
            # special_weights = self.special_attn(x, query)
            # weights = temporal_weights * special_weights # b t l h w
            # x = einsum(weights, x, 'b t l h w, b c l h w -> b t c')

            # x = einsum(temporal_weights, x, 'b t l h w, b c l h w -> b t c') / 14 * 14
            # x = einsum(temporal_weights.unsqueeze(2) * x.unsqueeze(1), 'b t c l h w -> b t c')
            x = self.fc(x) # input: [batch, seq/4, 512]  output: [batch, seq/4, 256]
        else:
            B, L, C, H, W = x.shape
            decoder_output = []
            for i in range(24):
                if i == 0:
                    current_input = self.embedding(torch.ones((B, 1), dtype=torch.long).cuda() * 27)
                    current_query, (h, c) = self.decoder(current_input)
                else:
                    current_input = self.embedding(decoder_output[-1].max(dim=2).indices)
                    current_query, (h, c) = self.decoder(current_input, (h, c))
                current_feature = self.temporal_attn(x, x_lens, current_query)
                # special_weights = self.special_attn(x, current_query)
                # weights = temporal_weights * special_weights # b t l h w
                # current_feature = einsum(weights, x, 'b t l h w, b c l h w -> b t c')
                # current_feature = einsum(temporal_weights, x, 'b t l h w, b c l h w -> b t c') / 14 * 14
                # current_feature = einsum(temporal_weights.unsqueeze(2) * x.unsqueeze(1), 'b t c l h w -> b t c')
                current_output = self.fc(current_feature)
                decoder_output.append(current_output)
            x = torch.concat(decoder_output, dim=1)
        
        if self.training:
            x = self.sar(x, x_lens, label, None)
        else:
            x = self.sar(x, x_lens, label, None, is_test=True)
        """
        x = self.fc(x) # input: [batch, seq/4, 512]  output: [batch, seq/4, 256]
        return x  # shape: [batch, seq/4, 256]

    def _make_layer(self, block, conv_builder, planes, blocks, stride=1):
        downsample = None

        if stride != 1 or self.inplanes != planes * block.expansion:  # block.expansion = 1
            ds_stride = conv_builder.get_downsample_stride(stride)
            downsample = nn.Sequential(
                nn.Conv3d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=ds_stride, bias=False),
                nn.BatchNorm3d(planes * block.expansion, track_running_stats=TRACK_RUNNING)
            )
        layers = []
        layers.append(block(self.inplanes, planes, conv_builder, stride, downsample))

        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, conv_builder))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


def _video_resnet(arch, **kwargs):
    model = VideoResNet(**kwargs)
    return model


def r2d(**kwargs):
    """Construct 10 layer Resnet3D model as in
    https://arxiv.org/abs/1711.11248

    Args:
        None

    Returns:
        nn.Module: R3D-10 network
    """

    return _video_resnet('r2d',
                         block=BasicBlock,
                         conv_makers=[Conv3DNoTemporal] * 4,
                         layers=[NUM_LAYER, NUM_LAYER, NUM_LAYER, NUM_LAYER],
                         stem=BasicStem, **kwargs)


def r3d(**kwargs):
    """Construct 10 layer Resnet3D model as in
    https://arxiv.org/abs/1711.11248

    Args:
        None

    Returns:
        nn.Module: R3D-10 network
    """

    return _video_resnet('r3d',
                         block=BasicBlock,
                         conv_makers=[Conv3DSimple] * 4,
                         layers=[NUM_LAYER, NUM_LAYER, NUM_LAYER, NUM_LAYER],
                         stem=BasicStem, **kwargs)


def mc3(**kwargs):
    """Constructor for 10 layer Mixed Convolution network as in
    https://arxiv.org/abs/1711.11248

    Args:
        None

    Returns:
        nn.Module: MC3 Network definition
    """
    return _video_resnet('mc3',
                         block=BasicBlock,
                         conv_makers=[Conv3DSimple] * 2 + [Conv3DNoTemporal] * 2,
                         layers=[NUM_LAYER, NUM_LAYER, NUM_LAYER, NUM_LAYER],
                         stem=BasicStem, **kwargs)


def rmc3(**kwargs):
    """Constructor for 10 layer Mixed Convolution network as in
    https://arxiv.org/abs/1711.11248

    Args:
        None

    Returns:
        nn.Module: MC3 Network definition
    """
    return _video_resnet('rmc3',
                         block=BasicBlock,
                         conv_makers=[Conv3DNoTemporal] * 2 + [Conv3DSimple] * 2,
                         layers=[NUM_LAYER, NUM_LAYER, NUM_LAYER, NUM_LAYER],
                         stem=BasicStem, **kwargs)


def r2plus1d(**kwargs):
    """Constructor for the 10 layer deep R(2+1)D network as in
    https://arxiv.org/abs/1711.11248

    Args:
        None

    Returns:
        nn.Module: R(2+1)D-10 network
    """
    return _video_resnet('r2plus1d',
                         block=BasicBlock,
                         conv_makers=[Conv2Plus1D] * 4,
                         layers=[NUM_LAYER, NUM_LAYER, NUM_LAYER, NUM_LAYER],
                         stem=R2Plus1dStem, **kwargs)
