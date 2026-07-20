import torch
import torch.nn as nn
from typing import Optional, Tuple, List, Union

from .decoder import DeepseekV2Model
from .vision_encoder import build_sam_vit_b, build_clip_l
from .projector import MlpProjector

class DeepseekOCRModel(DeepseekV2Model):
    def __init__(self, config):
        super().__init__(config.language_config)
        self.config = config

        self.sam_model = build_sam_vit_b()
        self.vision_model = build_clip_l()
        
        # 1280 is from config.language_config.hidden_size
        n_embed = getattr(config.language_config, "hidden_size", 1280)
        self.projector = MlpProjector(config.projector_config)
        
        embed_std = 1 / torch.sqrt(torch.tensor(n_embed, dtype=torch.float32))
        self.image_newline = nn.Parameter(torch.randn(n_embed) * embed_std)
        self.view_seperator = nn.Parameter(torch.randn(n_embed) * embed_std)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        images_seq_mask: Optional[torch.FloatTensor] = None,
        images_spatial_crop: Optional[torch.FloatTensor] = None,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        sam_model = getattr(self, 'sam_model', None)
        vision_model = getattr(self, 'vision_model', None)

        if sam_model is not None and images is not None and images_seq_mask is not None:
            # Need to process only if there's actually an image (check sum > 0)
            if torch.sum(images[0][1]).item() != 0:
                idx = 0
                for image, crop_shape in zip(images, images_spatial_crop):
                    images_in_this_batch = []
                    
                    # image[0] -> patches, image[1] -> original global image
                    patches = image[0]
                    image_ori = image[1]

                    with torch.no_grad():
                        if torch.sum(patches).item() != 0:
                            # 1. Process patches (local features)
                            local_features_1 = sam_model(patches)
                            local_features_2 = vision_model(patches, local_features_1)  
                            local_features = torch.cat((local_features_2[:, 1:], local_features_1.flatten(2).permute(0, 2, 1)), dim=-1) 
                            local_features = self.projector(local_features)

                            # 2. Process original image (global features)
                            global_features_1 = sam_model(image_ori)
                            global_features_2 = vision_model(image_ori, global_features_1) 
                            global_features = torch.cat((global_features_2[:, 1:], global_features_1.flatten(2).permute(0, 2, 1)), dim=-1) 
                            global_features = self.projector(global_features)

                            _, hw, n_dim = global_features.shape
                            h = w = int(hw ** 0.5)

                            _2, hw2, n_dim2 = local_features.shape
                            h2 = w2 = int(hw2 ** 0.5)

                            width_crop_num, height_crop_num = int(crop_shape[0].item()), int(crop_shape[1].item())

                            # Tile stitching for global
                            global_features = global_features.view(h, w, n_dim)
                            global_features = torch.cat(
                                [global_features, self.image_newline[None, None, :].expand(h, 1, n_dim)], dim=1
                            )
                            global_features = global_features.view(-1, n_dim)

                            # Tile stitching for local
                            local_features = local_features.view(height_crop_num, width_crop_num, h2, w2, n_dim2).permute(0, 2, 1, 3, 4).reshape(height_crop_num*h2, width_crop_num*w2, n_dim2)
                            local_features = torch.cat(
                                [local_features, self.image_newline[None, None, :].expand(height_crop_num * h2, 1, n_dim2)], dim=1
                            )
                            local_features = local_features.view(-1, n_dim2)

                            # Combine local and global with separator
                            global_local_features = torch.cat([local_features, global_features, self.view_seperator[None, :]], dim=0)

                        else:
                            # 2. Process original image only (global features)
                            global_features_1 = sam_model(image_ori)
                            global_features_2 = vision_model(image_ori, global_features_1) 
                            global_features = torch.cat((global_features_2[:, 1:], global_features_1.flatten(2).permute(0, 2, 1)), dim=-1) 
                            global_features = self.projector(global_features)
                            
                            _, hw, n_dim = global_features.shape
                            h = w = int(hw ** 0.5)

                            global_features = global_features.view(h, w, n_dim)
                            global_features = torch.cat(
                                [global_features, self.image_newline[None, None, :].expand(h, 1, n_dim)], dim=1
                            )
                            global_features = global_features.view(-1, n_dim)
                            global_local_features = torch.cat([global_features, self.view_seperator[None, :]], dim=0)

                        images_in_this_batch.append(global_local_features)

                    if images_in_this_batch:
                        images_in_this_batch = torch.cat(images_in_this_batch, dim=0)
                        device = inputs_embeds.device
                        mask = images_seq_mask[idx].to(device)
                        inputs_embeds[idx].masked_scatter_(mask.unsqueeze(-1), images_in_this_batch.to(device))
                    
                    idx += 1

        # Call the underlying LLM with updated embeddings
        return super().forward(
            input_ids=None,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            position_ids=position_ids
        )

class DeepseekOCRForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = DeepseekOCRModel(config)
        self.vocab_size = config.language_config.vocab_size
        self.lm_head = nn.Linear(config.language_config.hidden_size, self.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        images_seq_mask: Optional[torch.FloatTensor] = None,
        images_spatial_crop: Optional[torch.FloatTensor] = None,
    ):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            images=images,
            images_seq_mask=images_seq_mask,
            images_spatial_crop=images_spatial_crop
        )
        
        hidden_states = outputs["last_hidden_state"]
        logits = self.lm_head(hidden_states)
        
        return {"logits": logits, "past_key_values": outputs.get("past_key_values")}
