import torch
import torch.nn as nn
import torch.nn.functional as F
from plugin.models.backbones.SSE_resnet import SSE_ResNet
from tracking_reid.libs.models.backbone_fusion.fpn import REID_FPN

class KITTI_REID_SSE(REID_FPN):

    def __init__(self,**kwargs):

        super().__init__()

        self.backbone = SSE_ResNet(depth = 50,
            save_dir = kwargs.get('basis_dir',None),
            filename = kwargs.get('basis',None),
            odd_indices = [1,3,4,5,7],
            even_indices = [0,2,6,8],
            base_channels = 64,
            out_indices=(1, 2, 3),
            norm_eval=False,
            permute= kwargs.get('permute',False),
            init_cfg = None)
        
        self.input_dims = kwargs['input_dims']
        self.output_dims = kwargs['output_dims']
        self.pretrained_backbone_ckpt_path = kwargs['pretrained_backbone_path']
        
        self.re_id_head = nn.Sequential(
            nn.Conv2d(self.input_dims, self.input_dims//2, kernel_size = 3, stride = 1, padding = 1, bias = False),
            nn.GroupNorm(num_groups=32, num_channels=self.input_dims // 2, affine=True),
            nn.ReLU(inplace=False),
            nn.Conv2d(self.input_dims//2, self.output_dims, kernel_size = 1, stride = 1, padding = 0, bias = True),
        )
        
        self._load_pretrained_backbone()

        self._freeze_backbone()

        self._init_weights()
    
    def _load_pretrained_backbone(self):

        backbone_weights = torch.load(self.pretrained_backbone_ckpt_path)
        self.backbone.load_state_dict(backbone_weights, strict=False)
    
    def _freeze_backbone(self):

        """
        Freeze all backbone parameters.
        """
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def _init_weights(self):
        """
        Initialize weights for fusion layers and re-id head.
        """
        backbone_modules = set(self.backbone.modules())
        
        for name, module in self.named_modules():
            # Skip backbone and its submodules
            if module in backbone_modules:
                continue
            
            if 're_id_head' in name:
                if isinstance(module, nn.Conv2d):
                    nn.init.normal_(module.weight, std=0.001)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
                elif isinstance(module, nn.GroupNorm):
                    nn.init.constant_(module.weight, 1)
                    nn.init.constant_(module.bias, 0)
            
            elif isinstance(module, (nn.Conv2d)):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

            elif isinstance(module, nn.GroupNorm):
                    nn.init.constant_(module.weight, 1)
                    nn.init.constant_(module.bias, 0)
    
    def train(self, mode=True):
        """
        Override train() to keep backbone in eval mode.
        """
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, input):
        """
        Forward pass with bottom-up and top-down feature fusion.
        """
        p2, p3, p4 = self.backbone(input)
        
        output = self._fuse_features(p2,p3,p4)
        reid_features = self.re_id_head(output)

        return reid_features
