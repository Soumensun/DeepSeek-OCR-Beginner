import torch
import torch.nn as nn

from vision_encoder import VisionEncoder
from projector import VisionProjector
from decoder import DeepseekV2Model


class DeepSeekOCRModel(nn.Module):
    """
    DeepSeek-OCR

    Image
        ↓
    Vision Encoder
        ↓
    Vision Projector
        ↓
    Visual Embeddings

    Text
        ↓
    Token Embedding

    Visual + Text Embeddings
        ↓
    DeepSeek Decoder
        ↓
    Hidden States
    """

    def __init__(
        self,
        config,
    ):
        super().__init__()

        self.config = config

        # -------------------------------------------------
        # Vision Encoder
        # -------------------------------------------------

        self.vision_encoder = VisionEncoder()

        # -------------------------------------------------
        # Vision Projector
        # -------------------------------------------------

        self.vision_projector = VisionProjector(
            vision_dim=1024,
            hidden_size=config.hidden_size,
        )

        # -------------------------------------------------
        # Language Model
        # -------------------------------------------------

        self.language_model = DeepseekV2Model(config)

    def encode_image(
        self,
        images: torch.Tensor,
    ):
        """
        Image
            ↓
        Vision Encoder
            ↓
        Vision Projector
        """

        image_features = self.vision_encoder(images)

        visual_embeddings = self.vision_projector(image_features)

        return visual_embeddings

    def embed_text(
        self,
        input_ids: torch.Tensor,
    ):
        """
        Convert token ids into embeddings.
        """

        text_embeddings = self.language_model.embed_tokens(
            input_ids
        )

        return text_embeddings

    def forward(
        self,
        images=None,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
    ):
        """
        Returns hidden states.
        """

        # ---------------------------------------
        # Encode Image
        # ---------------------------------------

        visual_embeddings = None

        if images is not None:

            visual_embeddings = self.encode_image(
                images
            )

        # ---------------------------------------
        # Embed Text
        # ---------------------------------------

        if inputs_embeds is None:

            inputs_embeds = self.embed_text(
                input_ids
            )

        # ---------------------------------------
        # Multimodal Fusion
        # ---------------------------------------

        #
        # This will be implemented next.
        #
        # inputs_embeds = merge_image_text(
        #       visual_embeddings,
        #       inputs_embeds,
        # )
        #

        # ---------------------------------------
        # Decoder
        # ---------------------------------------

        hidden_states = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )

        return hidden_states