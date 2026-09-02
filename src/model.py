import torch
import torch.nn as nn
# getting the neural network 

class PatchEmbedding(nn.Module):
    """
    Converts an image into a sequence of patch embeddings.

    Example:
        Input  -> [B, 3, 128, 128]
        Output -> [B, 64, EMBED_DIM]
    """

    def __init__(
        self,
        image_size=128,
        patch_size=16,
        in_channels=3,
        embed_dim=128
    ):
        super().__init__()

        assert image_size % patch_size == 0, (
            "Image size must be divisible by patch size"
        )

        self.image_size = image_size
        self.patch_size = patch_size

        self.num_patches = (
            image_size // patch_size
        ) ** 2

        # This convolution performs the patch extraction
        # and converts each patch into an embedding.
        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        # x:
        # [batch_size, 3, 128, 128]

        x = self.projection(x)

        # Example:
        # [B, 128, 8, 8]

        # Move the spatial dimensions into sequence dimension
        x = x.flatten(2)

        # [B, 128, 64]

        x = x.transpose(1, 2)

        # [B, 64, 128]

        return x


class TransformerClassifier(nn.Module):

    def __init__(
        self,
        image_size=160,
        patch_size=16,
        in_channels=3,
        num_classes=2,
        embed_dim=256,
        num_heads=8,
        num_layers=10,
        dropout=0.1
    ):
        super().__init__()

        # --------------------------------------------------
        # 1. Convert image into patch embeddings
        # --------------------------------------------------

        self.patch_embedding = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim
        )

        num_patches = self.patch_embedding.num_patches

        # --------------------------------------------------
        # 2. Classification token
        # --------------------------------------------------

        self.cls_token = nn.Parameter(
            torch.randn(1, 1, embed_dim)
        )

        # --------------------------------------------------
        # 3. Positional embedding
        # --------------------------------------------------

        self.position_embedding = nn.Parameter(
            torch.randn(
                1,
                num_patches + 1,
                embed_dim
            )
        )

        # --------------------------------------------------
        # 4. Transformer encoder
        # --------------------------------------------------

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # --------------------------------------------------
        # 5. Final classification layer
        # --------------------------------------------------

        self.norm = nn.LayerNorm(embed_dim)

        self.classifier = nn.Linear(
            embed_dim,
            num_classes
        )

    def forward(self, x):

        # x:
        # [B, 3, 128, 128]

        x = self.patch_embedding(x)

        # [B, 64, 128]

        batch_size = x.size(0)

        # Create CLS token for every image in the batch
        cls_token = self.cls_token.expand(
            batch_size,
            -1,
            -1
        )

        # Add CLS token to beginning
        x = torch.cat(
            [cls_token, x],
            dim=1
        )

        # [B, 65, 128]

        # Add positional information
        x = x + self.position_embedding

        # Transformer
        x = self.transformer(x)

        # Take CLS token
        x = x[:, 0]

        # Normalize
        x = self.norm(x)

        # Classification
        x = self.classifier(x)

        # [B, 2]

        return x