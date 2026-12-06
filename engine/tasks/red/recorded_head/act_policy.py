"""Compact ACT: ResNet18 + action CVAE + transformer action-chunk decoder.

This is a local implementation of ACT's architecture, adapted to a Cartesian
virtual gripper, rather than joint-angle commands. No hardware is controlled.
"""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.ops.misc import FrozenBatchNorm2d


def sinusoidal(length, dim):
    pos = torch.arange(length).float()[:, None]
    frequency = torch.exp(torch.arange(0, dim, 2).float()*(-math.log(10000)/dim))
    pe = torch.zeros(length,dim)
    pe[:,0::2], pe[:,1::2] = (pos*frequency).sin(), (pos*frequency).cos()
    return pe


def spatial_position(height, width, dim, device):
    y = sinusoidal(height,dim//2).to(device)[:,None].expand(height,width,-1)
    x = sinusoidal(width,dim//2).to(device)[None].expand(height,width,-1)
    return torch.cat([y,x],dim=-1).reshape(1,height*width,dim)


class ACTPolicy(nn.Module):
    def __init__(self, config, pretrained=False):
        super().__init__()
        self.config = config
        d, z, h = config['embed_dim'], config['latent_dim'], config['horizon']
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None,
                            norm_layer=FrozenBatchNorm2d)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        self.image_projection = nn.Conv2d(512,d,1)
        self.state_projection = nn.Linear(40,d)
        self.action_projection = nn.Linear(10,d)
        self.cls = nn.Parameter(torch.randn(1,1,d)*.02)
        self.register_buffer('posterior_position',sinusoidal(h+2,d)[None])
        def layer():
            return nn.TransformerEncoderLayer(d,config['heads'],d*4,.1,
                        activation='gelu',batch_first=True,norm_first=True)
        self.posterior = nn.TransformerEncoder(layer(),2,norm=nn.LayerNorm(d),enable_nested_tensor=False)
        self.to_distribution = nn.Linear(d,z*2)
        self.latent_projection = nn.Linear(z,d)
        self.context_position = nn.Parameter(torch.randn(1,2,d)*.02)
        self.encoder = nn.TransformerEncoder(layer(),config['encoder_layers'],
                                             norm=nn.LayerNorm(d),enable_nested_tensor=False)
        dec = nn.TransformerDecoderLayer(d,config['heads'],d*4,.1,
                    activation='gelu',batch_first=True,norm_first=True)
        self.decoder = nn.TransformerDecoder(dec,config['decoder_layers'],norm=nn.LayerNorm(d))
        self.queries = nn.Parameter(torch.randn(1,h,d)*.02)
        self.action_head = nn.Linear(d,10)
        self.done_head = nn.Linear(d,1)
        self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('rgb_std',torch.tensor([.229,.224,.225])[None,:,None,None])
        self.use_depth = config.get('use_depth',False)
        if self.use_depth:
            self.depth_encoder = nn.Sequential(nn.Conv2d(2,32,7,2,3),nn.ReLU(),
                nn.Conv2d(32,64,3,2,1),nn.ReLU(),nn.Conv2d(64,d,3,2,1),nn.ReLU())

    def forward(self, rgb, tokens, actions=None, real=None, depth=None):
        b = len(rgb)
        state = self.state_projection(tokens.flatten(1))
        kl = state.new_zeros(())
        if actions is not None:
            posterior = torch.cat([self.cls.expand(b,-1,-1),state[:,None],self.action_projection(actions)],1)
            padding = torch.cat([torch.zeros(b,2,dtype=torch.bool,device=rgb.device),~real],1)
            posterior = self.posterior(posterior+self.posterior_position,src_key_padding_mask=padding)
            mu, logvar = self.to_distribution(posterior[:,0]).chunk(2,-1)
            logvar = logvar.clamp(-10,10)
            latent = mu+torch.randn_like(mu)*(logvar*.5).exp()
            kl = (-.5*(1+logvar-mu.square()-logvar.exp())).sum(-1).mean()
        else:
            latent = state.new_zeros((b,self.config['latent_dim']))
        feature = self.image_projection(self.backbone((rgb-self.rgb_mean)/self.rgb_std))
        if self.use_depth:
            if depth is None:
                raise ValueError('RGB-D ACT requires synchronized depth in meters aligned to this RGB.')
            valid = torch.isfinite(depth)&(depth>.05)&(depth<5.)
            clean = torch.where(valid,depth,torch.zeros_like(depth)).clamp(0,5)/5
            depth_feature = self.depth_encoder(torch.cat([clean,valid.float()],1))
            feature = feature+F.interpolate(depth_feature,size=feature.shape[-2:],mode='bilinear',align_corners=False)
        elif depth is not None:
            raise ValueError('This checkpoint was trained with RGB only; depth requires an RGB-D checkpoint.')
        image = feature.flatten(2).transpose(1,2)+spatial_position(*feature.shape[-2:],feature.shape[1],rgb.device)
        context = torch.stack([self.latent_projection(latent),state],1)+self.context_position
        memory = self.encoder(torch.cat([context,image],1))
        decoded = self.decoder(self.queries.expand(b,-1,-1),memory)
        return dict(actions=self.action_head(decoded),done_logit=self.done_head(memory[:,1]),kl=kl)


class TemporalEnsembler:
    """Average overlapping predicted chunks; larger decay favors recent chunks.

    Input/output is normalized xyz + rotation-6D + grasp. Decode rotation only
    after averaging; never average Euler angles. Call reset between episodes.
    """
    def __init__(self, decay=.05):
        self.decay = decay
        self.reset()

    def reset(self):
        self.chunks = []

    def step(self, frame, chunk):
        self.chunks = [(f,a) for f,a in self.chunks if f+len(a)>frame]
        self.chunks.append((frame,np.asarray(chunk)))
        weights = np.exp(-self.decay*np.array([frame-f for f,_ in self.chunks]))
        return np.average(np.stack([a[frame-f] for f,a in self.chunks]),axis=0,weights=weights)
