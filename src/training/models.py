import torch 
import torch.nn as nn 
import torch.nn.functional as F 

class TowerMLP(nn.Module):
    """
    Single tower (User or Item) projecting features into a normalized space
    """

    def __init__(self, input_dim:int, hidden_dim:int, embedding_dim:int, dropout:float = 0.2):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim)
        )

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        embedding = self.net(x)

        return F.normalize(embedding, p=2, dim=-1)


class TwoTowerRecommender(nn.Module):
    """
    Two-tower recommender system with user and item towers
    """

    def __init__(self, features_dim:int, hidden_dim:int = 128, embedding_dim:int = 64):
        super().__init__()

        self.user_tower = TowerMLP(features_dim, hidden_dim, embedding_dim)
        self.item_tower = TowerMLP(features_dim, hidden_dim, embedding_dim)

        # Learnable temperature parameter for scaling the dot product
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1 / 0.07)))

    def forward(self, user_profile:torch.Tensor, item_features:torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        user_emb = self.user_tower(user_profile)
        item_emb = self.item_tower(item_features)

        return user_emb, item_emb

    def compute_in_batch_loss(self, user_emb:torch.Tensor, item_emb:torch.Tensor) -> torch.Tensor:
        """
        Symmetric (InfoNCE) loss for in-batch negatives.
        """

        scale = torch.clamp(self.logit_scale.exp(), max=100.0)

        logits = scale * (user_emb @ item_emb.T)
        labels = torch.arange(logits.size(0), device=logits.device)

        loss_u2i = F.cross_entropy(logits, labels)
        loss_i2u = F.cross_entropy(logits.T, labels)

        return 0.5 * (loss_u2i + loss_i2u) 