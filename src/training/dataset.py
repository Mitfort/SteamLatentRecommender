import numpy as np
import pandas as pd 
from typing import cast

import torch 
from torch.utils.data import Dataset

class TwoTowerDataset(Dataset):
    """
    Dataset building pairs (user_profile, positive_game) from the interaction history.
    During training, randomly samples the subset of user's history (1..K games)

    """

    def __init__(
        self,
        user_histories: dict[int, list[int]],
        item_features: np.ndarray,
        is_train: bool = True,
        seed:int = 42
    ):
        self.item_features = torch.tensor(item_features, dtype=torch.float32)
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)
        self.samples: list[tuple[list[int],int]] = []

        for _user_id, items in user_histories.items():
            if len(items) < 2:
                continue 

            # LEAVE ONE OUT STRATEGY ===

            if is_train:
                train_items = items[:-1]

                for idx in range(len(train_items)):
                    # We use all the samples except the last one
                    target = train_items[idx]
                    context = [x for i,x in enumerate(train_items) if i != idx]

                    if context:
                        self.samples.append((context,target))

            else:
                # The last one is used for validation
                context = items[:-1]
                target = items[-1]

                self.samples.append((context,target))

            # =========
    
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx:int) -> tuple[torch.Tensor, torch.Tensor, int]:
        context_items, target_item = self.samples[idx]

        if self.is_train and len(context_items) > 1:
            # COLD-START simualtion 
            
            k = int(self.rng.integers(1, len(context_items) + 1))
            chosen = self.rng.choice(context_items, size=k, replace=False)

        else:
            chosen = np.array(context_items)

        user_profile = self.item_features[chosen].mean(dim=0)
        target_features = self.item_features[target_item]

        return user_profile, target_features, target_item


def split_user_histories(interactions_df: pd.DataFrame) -> dict[int, list[int]]:
    """
    Merges interactions by user_id
    """
    return cast(dict[int, list[int]], interactions_df.groupby("user_id")["item_idx"].apply(list).to_dict())